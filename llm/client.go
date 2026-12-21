package llm

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/RealAlexandreAI/json-repair"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/tidwall/gjson"

	"hakubot-autochat/plugins/nyaturingtest/config"
	"hakubot-autochat/plugins/nyaturingtest/storage"
	"hakubot-autochat/plugins/nyaturingtest/webconsole"
)

type Client struct {
	last     atomic.Value
	Store    *webconsole.Store
	db       *sql.DB
	sdk      openai.Client
	endpoint config.Endpoint
	name     string
	resume   atomic.Int64
}

func (c *Client) Status() map[string]any {
	msg, _ := c.last.Load().(string)
	kind, _, _ := strings.Cut(msg, ":")
	return map[string]any{"name": c.name, "model": c.endpoint.Model, "last_error_message": msg,
		"last_error_type": kind, "circuit_remaining_seconds": max(0, c.resume.Load()-time.Now().UnixMilli()) / 1000}
}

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

// Python 修复库保留未加引号的 None 文本，Go 库会将其转成 null。跳过字符串内的同名词。
var repairTokens = regexp.MustCompile(`"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|(?i:\bnone\b)`)

func parse(text string) (gjson.Result, error) {
	text = thinkBlock.ReplaceAllString(text, "")
	if match := codeBlock.FindStringSubmatch(text); match != nil {
		text = match[1]
	}
	start, end := strings.IndexByte(text, '{'), strings.LastIndexByte(text, '}')
	if start < 0 || end < start {
		return gjson.Result{}, errors.New("invalid_json")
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
			return gjson.Result{}, fmt.Errorf("invalid_json: %w", err)
		}
		text = repaired
	}
	// json.loads 对重名字段取最后一项，gjson.Get 默认取第一项。
	var object map[string]any
	decoder := json.NewDecoder(strings.NewReader(text))
	decoder.UseNumber()
	if err := decoder.Decode(&object); err != nil {
		return gjson.Result{}, fmt.Errorf("invalid_json: %w", err)
	}
	if object == nil {
		return gjson.Result{}, errors.New("invalid_json")
	}
	normalized, err := json.Marshal(object)
	if err != nil {
		return gjson.Result{}, err
	}
	return gjson.ParseBytes(normalized), nil
}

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

type Image struct{ Label, URL string }

func (c *Client) Generate(ctx context.Context, session, system, prompt string, images ...Image) (gjson.Result, error) {
	return c.generate(ctx, session, system, prompt, false, images...)
}

// 对两个纯文本消息按 UTF-8 字节保守估算，另留消息模板开销。实际用量以上游 usage 为准。
func (c *Client) MaterialBytes(system, fixed string) int {
	const framing = 64
	return c.endpoint.ContextTokens - int(c.endpoint.MaxTokens) - framing - len(system) - len(fixed)
}

func (c *Client) Daily(ctx context.Context, session, system, prompt string) (gjson.Result, error) {
	if c.MaterialBytes(system, prompt) < 0 {
		return gjson.Result{}, errors.New("群层请求超过上下文容量")
	}
	return c.generate(ctx, session, system, prompt, true)
}

func (c *Client) generate(ctx context.Context, session, system, prompt string, daily bool, images ...Image) (result gjson.Result, err error) {
	start := time.Now()
	defer func() {
		if err != nil {
			c.last.Store(err.Error())
		}
		c.Store.Call(c.name, c.endpoint.Model, session, start, err)
	}()
	e := c.endpoint
	defer func() {
		log.Printf("llm endpoint=%s model=%s latency_ms=%d error=%v", c.name, e.Model, time.Since(start).Milliseconds(), err)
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
		if c.resume.Load() > time.Now().UnixMilli() {
			return result, errors.New("circuit_open")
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
				if api.StatusCode == 429 {
					c.resume.Store(time.Now().Add(30 * time.Second).UnixMilli())
					return result, errors.New("rate_limit")
				}
				if api.StatusCode < 500 {
					return result, fmt.Errorf("api_error: HTTP %d", api.StatusCode)
				}
				err = fmt.Errorf("server_error: HTTP %d", api.StatusCode)
			} else {
				err = fmt.Errorf("network_error: %w", err)
			}
		} else if len(response.Choices) == 0 {
			return result, errors.New("empty_content")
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
				log.Print(saveErr)
			}
			if daily {
				log.Printf("daily_usage prompt_tokens=%d completion_tokens=%d", usage.Prompt, usage.Completion)
				if choice.FinishReason != "" && choice.FinishReason != "stop" {
					return result, fmt.Errorf("群层请求未正常结束: %s", choice.FinishReason)
				}
				// 残缺 JSON 可能被自动修复为看似有效的部分结果，不能据此推进日期。
				if !gjson.Valid(choice.Message.Content) || !gjson.Parse(choice.Message.Content).IsObject() {
					return result, errors.New("群层输出不是完整 JSON 对象")
				}
				return gjson.Parse(choice.Message.Content), nil
			}
			if choice.FinishReason == "length" {
				return result, errors.New("length")
			}
			if strings.TrimSpace(choice.Message.Content) != "" {
				return parse(choice.Message.Content)
			}
			err = errors.New("empty_content")
			delay = 200 * time.Millisecond
		}
		if attempt < 3 {
			log.Printf("%s 第 %d 次请求失败: %v", c.name, attempt, err)
			select {
			case <-ctx.Done():
				return result, ctx.Err()
			case <-time.After(delay):
			}
		}
	}
	return result, err
}
