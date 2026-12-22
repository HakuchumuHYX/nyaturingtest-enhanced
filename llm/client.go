// Package llm 封装模型调用：JSON 解析与修复、重试、熔断、Token 用量记录和 WebConsole 上报。
package llm

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/RealAlexandreAI/json-repair"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/storage"
	"autochat/plugins/nyaturingtest/webconsole"
)

// Client 绑定一个模型端点，记录最近错误并在限流时触发短时熔断。
type Client struct {
	last     atomic.Pointer[webconsole.CallError]
	Store    *webconsole.Store
	db       *sql.DB
	sdk      openai.Client
	endpoint config.Endpoint
	name     string
	resume   atomic.Int64
}

func (c *Client) failure(kind string, cause error) error {
	failure := &webconsole.CallError{Kind: kind, Err: cause}
	c.last.Store(failure)
	return failure
}

// Status 返回端点、最近失败信息和剩余熔断时间，供 WebConsole 展示。
func (c *Client) Status() map[string]any {
	var kind, msg string
	if failure := c.last.Load(); failure != nil {
		kind = failure.Kind
		text := []rune(failure.Err.Error())
		msg = string(text[:min(len(text), 300)])
	}
	return map[string]any{"name": c.name, "model": c.endpoint.Model, "last_error_message": msg,
		"last_error_type": kind, "circuit_remaining_seconds": max(0, c.resume.Load()-time.Now().UnixMilli()) / 1000}
}

// New 创建端点客户端；SDK 自动重试关闭，由调用层统一处理重试与失败分类。
func New(db *sql.DB, httpClient *http.Client, name string, e config.Endpoint) *Client {
	sdk := openai.NewClient(
		option.WithBaseURL(strings.TrimRight(e.URL, "/")+"/"),
		option.WithAPIKey(e.Key),
		option.WithHTTPClient(httpClient),
		option.WithMaxRetries(0),
	)
	return &Client{db: db, sdk: sdk, endpoint: e, name: name}
}

var thinkBlock = regexp.MustCompile(`(?s)<think>.*?</think>`)
var codeBlock = regexp.MustCompile("(?s)```(?:json)?\\s*(.*?)\\s*```")
var strictFence = regexp.MustCompile("(?si)^```(?:json)?\\s*(.*)\\s*```$")

// Python 修复库保留未加引号的 None 文本，Go 库会将其转成 null。跳过字符串内的同名词。
var repairTokens = regexp.MustCompile(`"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|(?i:\bnone\b)`)

func decodeObject(text string) (gjson.Result, error) {
	// json.loads 对重名字段取最后一项，gjson.Get 默认取第一项。
	var object map[string]any
	decoder := json.NewDecoder(strings.NewReader(text))
	decoder.UseNumber()
	if err := decoder.Decode(&object); err != nil {
		return gjson.Result{}, err
	}
	if object == nil {
		return gjson.Result{}, errors.New("未找到 JSON 对象")
	}
	normalized, err := json.Marshal(object)
	if err != nil {
		return gjson.Result{}, err
	}
	return gjson.ParseBytes(normalized), nil
}

func parseStrict(text string) (gjson.Result, error) {
	text = strings.TrimSpace(thinkBlock.ReplaceAllString(text, ""))
	if match := strictFence.FindStringSubmatch(text); match != nil {
		text = strings.TrimSpace(match[1])
	}
	if !gjson.Valid(text) || !gjson.Parse(text).IsObject() {
		return gjson.Result{}, errors.New("群层输出不是完整 JSON 对象")
	}
	return decodeObject(text)
}

func contentPreview(text string, limit int) string {
	runes := []rune(strings.TrimSpace(text))
	if len(runes) <= limit {
		return string(runes)
	}
	return string(runes[:limit]) + "..."
}

func parse(text string) (gjson.Result, error) {
	text = thinkBlock.ReplaceAllString(text, "")
	if match := codeBlock.FindStringSubmatch(text); match != nil {
		text = match[1]
	}
	start, end := strings.IndexByte(text, '{'), strings.LastIndexByte(text, '}')
	if start < 0 || end < start {
		return gjson.Result{}, errors.New("未找到 JSON 对象")
	}
	text = text[start : end+1]
	if !gjson.Valid(text) {
		text = repairTokens.ReplaceAllStringFunc(text, func(token string) string {
			if strings.EqualFold(token, "none") {
				return strconv.Quote(token)
			}
			return token
		})
		repaired, err := jsonrepair.RepairJSON(text)
		if err != nil {
			return gjson.Result{}, err
		}
		text = repaired
	}
	return decodeObject(text)
}

// Score 把模型输出的布尔值或数字解析为 0～1 分数，无效值返回 fallback。
func Score(raw gjson.Result, fallback float64) float64 {
	if raw.Type == gjson.True {
		return 1
	}
	if raw.Type == gjson.False {
		return 0
	}
	value, err := strconv.ParseFloat(strings.TrimSpace(raw.String()), 64)
	if err != nil || math.IsNaN(value) {
		return fallback
	}
	return max(0, min(1, value))
}

// Image 是随请求发送的一张图片及其占位标签。
type Image struct{ Label, URL string }

// Generate 发起一次对话请求，并在网络或内容错误时重试，允许修复模型输出的 JSON。
func (c *Client) Generate(ctx context.Context, session, system, prompt string, images ...Image) (gjson.Result, error) {
	return c.generate(ctx, session, system, prompt, false, images...)
}

// MaterialBytes 估算请求还能容纳的素材字节数。
// 对两个纯文本消息按 UTF-8 字节保守估算，另留消息模板开销。实际用量以上游 usage 为准。
func (c *Client) MaterialBytes(system, fixed string) int {
	const framing = 64
	return c.endpoint.ContextTokens - int(c.endpoint.MaxTokens) - framing - len(system) - len(fixed)
}

// Daily 发起每日长期整理类请求：先检查上下文容量，要求完整 JSON 对象且不做残缺修复。
func (c *Client) Daily(ctx context.Context, session, system, prompt string) (gjson.Result, error) {
	if c.MaterialBytes(system, prompt) < 0 {
		return gjson.Result{}, errors.New("群层请求超过上下文容量")
	}
	return c.generate(ctx, session, system, prompt, true)
}

func (c *Client) generate(ctx context.Context, session, system, prompt string, daily bool, images ...Image) (result gjson.Result, err error) {
	start := time.Now()
	defer func() {
		c.Store.Call(c.name, c.endpoint.Model, session, start, err)
	}()
	e := c.endpoint
	defer func() {
		log.Info().Str("endpoint", c.name).Str("model", e.Model).Int64("latency_ms", time.Since(start).Milliseconds()).Err(err).Msg("llm")
	}()
	var content any = prompt
	if len(images) > 0 {
		parts := []map[string]any{{"type": "text", "text": prompt}}
		for _, image := range images {
			parts = append(parts, map[string]any{"type": "text", "text": "[" + image.Label + "]"})
			parts = append(parts, map[string]any{"type": "image_url", "image_url": map[string]string{"url": image.URL}})
		}
		content = parts
	}
	req := map[string]any{
		"model":            e.Model,
		"max_tokens":       e.MaxTokens,
		"prompt_cache_key": "nyaturingtest-" + session,
		"response_format":  map[string]string{"type": "json_object"},
		"messages": []map[string]any{
			{"role": "system", "content": system},
			{"role": "user", "content": content},
		},
	}
	if e.Reasoning != "" {
		req["reasoning_effort"] = e.Reasoning
	}
	for attempt := 1; attempt <= 3; attempt++ {
		if ctx.Err() != nil {
			return result, ctx.Err()
		}
		if c.resume.Load() > time.Now().UnixMilli() {
			return result, c.failure("circuit_open", errors.New("provider circuit breaker is open"))
		}
		deadline, cancel := context.WithTimeout(ctx, e.Duration())
		var response openai.ChatCompletion
		err = c.sdk.Post(deadline, "chat/completions", req, &response)
		cancel()
		delay := time.Duration(attempt) * 2 * time.Second
		if err != nil {
			if ctx.Err() != nil {
				return result, ctx.Err()
			}
			var api *openai.Error
			if errors.As(err, &api) {
				failure := webconsole.HTTPError(api.StatusCode, cmp.Or(api.Message, api.RawJSON()))
				c.last.Store(failure)
				if api.StatusCode == 429 {
					c.resume.Store(time.Now().Add(30 * time.Second).UnixMilli())
				}
				if api.StatusCode < 500 {
					return result, failure
				}
				err = failure
			} else if webconsole.ErrorKind(err) == "network_error" {
				err = c.failure("network_error", err)
			} else {
				return result, c.failure("invalid_response", err)
			}
		} else if len(response.Choices) == 0 {
			return result, c.failure("invalid_response", errors.New("响应缺少 choices"))
		} else {
			choice := response.Choices[0]
			u := response.Usage
			usage := storage.Usage{
				Prompt:     u.PromptTokens,
				Completion: u.CompletionTokens,
				Hit:        min(u.PromptTokens, u.PromptTokensDetails.CachedTokens),
				Reasoning:  u.CompletionTokensDetails.ReasoningTokens,
				Finish:     choice.FinishReason,
			}
			if usage.Reasoning == 0 {
				usage.Reasoning = gjson.Get(u.RawJSON(), "reasoning_tokens").Int()
			}
			if saveErr := storage.RecordUsage(c.db, session, e.Model, usage); saveErr != nil {
				c.Store.Warningf("Token 写入失败: %v", saveErr)
			}
			if choice.FinishReason == "length" {
				return result, c.failure("length", errors.New("finish_reason=length"))
			}
			if daily {
				log.Info().Int64("prompt_tokens", usage.Prompt).Int64("completion_tokens", usage.Completion).Msg("daily_usage")
				if choice.FinishReason != "" && choice.FinishReason != "stop" {
					return result, c.failure("invalid_response", fmt.Errorf("群层请求未正常结束: %s", choice.FinishReason))
				}
			}
			if strings.TrimSpace(choice.Message.Content) == "" {
				err = c.failure("empty_content", errors.New("模型返回空内容"))
				delay = 200 * time.Millisecond
			} else if daily {
				// 残缺 JSON 可能被自动修复为看似有效的部分结果，不能据此推进日期。
				parsed, parseErr := parseStrict(choice.Message.Content)
				if parseErr != nil {
					log.Warn().Str("session", session).Int("chars", utf8.RuneCountInString(choice.Message.Content)).Str("preview", contentPreview(choice.Message.Content, 200)).Err(parseErr).Msg("daily_invalid_json")
					return result, c.failure("invalid_json", parseErr)
				}
				return parsed, nil
			} else {
				parsed, parseErr := parse(choice.Message.Content)
				if parseErr != nil {
					return result, c.failure("invalid_json", parseErr)
				}
				return parsed, nil
			}
		}
		if attempt < 3 {
			c.Store.Warningf("%s 第 %d 次请求失败: %v", c.name, attempt, err)
			select {
			case <-ctx.Done():
				return result, ctx.Err()
			case <-time.After(delay):
			}
		}
	}
	return result, err
}
