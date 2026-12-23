// Package llm 封装模型调用：JSON 解析与修复、重试、熔断、Token 用量记录和 WebConsole 上报。
package llm

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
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
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
	"autochat/plugins/nyaturingtest/webconsole"
)

// Client 绑定一个模型端点，记录最近错误并在限流时触发短时熔断。
type Client struct {
	last     atomic.Pointer[webconsole.CallError]
	Store    *webconsole.Store
	db       *sql.DB
	http     *http.Client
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

// Status 描述模型端点的当前状态与最近错误，供 WebConsole 展示。
type Status struct {
	Name                    string `json:"name"`
	Model                   string `json:"model"`
	LastErrorMessage        string `json:"last_error_message"`
	LastErrorType           string `json:"last_error_type"`
	CircuitRemainingSeconds int64  `json:"circuit_remaining_seconds"`
}

// Status 返回端点、最近失败信息和剩余熔断时间，供 WebConsole 展示。
func (c *Client) Status() Status {
	var kind, msg string
	if failure := c.last.Load(); failure != nil {
		kind = failure.Kind
		msg = prompts.Prefix(failure.Err.Error(), 300)
	}
	return Status{
		Name:                    c.name,
		Model:                   c.endpoint.Model,
		LastErrorMessage:        msg,
		LastErrorType:           kind,
		CircuitRemainingSeconds: max(0, c.resume.Load()-time.Now().UnixMilli()) / 1000,
	}
}

// New 创建端点客户端；SDK 自动重试关闭，由调用层统一处理重试与失败分类。
func New(db *sql.DB, httpClient *http.Client, name string, e config.Endpoint) *Client {
	sdk := openai.NewClient(
		option.WithBaseURL(e.URL+"/"),
		option.WithAPIKey(e.Key),
		option.WithHTTPClient(httpClient),
		option.WithMaxRetries(0),
	)
	return &Client{db: db, http: httpClient, sdk: sdk, endpoint: e, name: name}
}

var thinkBlock = regexp.MustCompile(`(?s)<think>.*?</think>`)
var codeBlock = regexp.MustCompile("(?s)```(?:json)?\\s*(.*?)\\s*```")
var strictFence = regexp.MustCompile("(?si)^```(?:json)?\\s*(.*)\\s*```$")

func parseStrict(text string) (gjson.Result, error) {
	text = strings.TrimSpace(thinkBlock.ReplaceAllString(text, ""))
	if match := strictFence.FindStringSubmatch(text); match != nil {
		text = strings.TrimSpace(match[1])
	}
	if !gjson.Valid(text) {
		return gjson.Result{}, errors.New("群层输出不是完整 JSON 对象")
	}
	parsed := gjson.Parse(text)
	if !parsed.IsObject() {
		return gjson.Result{}, errors.New("群层输出不是完整 JSON 对象")
	}
	return parsed, nil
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
		repaired, err := jsonrepair.RepairJSON(text)
		if err != nil {
			return gjson.Result{}, err
		}
		text = repaired
		if !gjson.Valid(text) {
			return gjson.Result{}, errors.New("修复后仍不是合法 JSON")
		}
	}
	parsed := gjson.Parse(text)
	if !parsed.IsObject() {
		return gjson.Result{}, errors.New("未找到 JSON 对象")
	}
	return parsed, nil
}

// Score 把模型输出的数字解析为 0～1 分数，拒绝布尔值，无效值返回 fallback。
func Score(raw gjson.Result, fallback float64) float64 {
	if raw.Type == gjson.True || raw.Type == gjson.False {
		return fallback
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

type completionResult struct {
	content string
	finish  string
	usage   storage.Usage
}

type statusError struct {
	code int
	msg  string
}

func (e statusError) Error() string {
	return fmt.Sprintf("HTTP %d: %s", e.code, e.msg)
}

func (c *Client) postStream(ctx context.Context, req map[string]any) (completionResult, error) {
	e := c.endpoint
	payload := maps.Clone(req)
	payload["stream"] = true
	payload["stream_options"] = map[string]any{"include_usage": true}
	encoded, err := json.Marshal(payload)
	if err != nil {
		return completionResult{}, err
	}
	idleTimeout := e.Duration()
	totalTimeout := max(15*time.Minute, idleTimeout*4)
	streamCtx, cancel := context.WithTimeout(ctx, totalTimeout)
	defer cancel()
	var idleFired atomic.Bool
	idle := time.AfterFunc(idleTimeout, func() {
		idleFired.Store(true)
		cancel()
	})
	defer idle.Stop()

	httpReq, err := http.NewRequestWithContext(streamCtx, http.MethodPost, e.URL+"/chat/completions", bytes.NewReader(encoded))
	if err != nil {
		return completionResult{}, err
	}
	httpReq.Header.Set("Authorization", "Bearer "+e.Key)
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")

	resp, err := c.http.Do(httpReq)
	if err != nil {
		if ctx.Err() == nil && idleFired.Load() {
			return completionResult{}, fmt.Errorf("流式响应空闲超时 (%v): %w", idleTimeout, context.DeadlineExceeded)
		}
		return completionResult{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		return completionResult{}, statusError{code: resp.StatusCode, msg: strings.TrimSpace(string(body))}
	}

	reader := bufio.NewReaderSize(resp.Body, 64*1024)
	var content strings.Builder
	var out completionResult
	var sawDone bool
	for {
		line, readErr := reader.ReadString('\n')
		if len(line) > 0 {
			idle.Reset(idleTimeout)
			trimmed := strings.TrimSpace(line)
			if data, ok := strings.CutPrefix(trimmed, "data:"); ok {
				data = strings.TrimSpace(data)
				if data == "[DONE]" {
					sawDone = true
					break
				}
				if data != "" {
					chunk := gjson.Parse(data)
					if errNode := chunk.Get("error"); errNode.Exists() {
						msg := cmp.Or(errNode.Get("message").Str, errNode.Raw)
						return completionResult{}, fmt.Errorf("流式响应错误: %s", msg)
					}
					if choice := chunk.Get("choices.0"); choice.Exists() {
						if delta := choice.Get("delta.content").Str; delta != "" {
							content.WriteString(delta)
						}
						if finish := choice.Get("finish_reason").Str; finish != "" {
							out.finish = finish
						}
					}
					if u := chunk.Get("usage"); u.Exists() && u.IsObject() {
						prompt := u.Get("prompt_tokens").Int()
						cached := u.Get("prompt_tokens_details.cached_tokens").Int()
						reasoning := u.Get("completion_tokens_details.reasoning_tokens").Int()
						if reasoning == 0 {
							reasoning = u.Get("reasoning_tokens").Int()
						}
						out.usage = storage.Usage{
							Prompt:     prompt,
							Completion: u.Get("completion_tokens").Int(),
							Hit:        min(prompt, cached),
							Reasoning:  reasoning,
						}
					}
				}
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				break
			}
			if ctx.Err() == nil && idleFired.Load() {
				return completionResult{}, fmt.Errorf("流式响应空闲超时 (%v): %w", idleTimeout, context.DeadlineExceeded)
			}
			return completionResult{}, readErr
		}
	}
	if !sawDone && out.finish == "" {
		return completionResult{}, fmt.Errorf("流式响应提前结束: %w", io.ErrUnexpectedEOF)
	}
	out.content = content.String()
	out.usage.Finish = out.finish
	return out, nil
}

func (c *Client) postOnce(ctx context.Context, req map[string]any, daily bool) (completionResult, error) {
	if daily {
		return c.postStream(ctx, req)
	}
	deadline, cancel := context.WithTimeout(ctx, c.endpoint.Duration())
	defer cancel()
	var response openai.ChatCompletion
	if err := c.sdk.Post(deadline, "chat/completions", req, &response); err != nil {
		return completionResult{}, err
	}
	if len(response.Choices) == 0 {
		return completionResult{}, c.failure("invalid_response", errors.New("响应缺少 choices"))
	}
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
	return completionResult{content: choice.Message.Content, finish: choice.FinishReason, usage: usage}, nil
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
		var reply completionResult
		reply, err = c.postOnce(ctx, req, daily)
		delay := time.Duration(attempt) * 2 * time.Second
		if err != nil {
			if ctx.Err() != nil {
				return result, ctx.Err()
			}
			var api *openai.Error
			var status statusError
			var callErr *webconsole.CallError
			switch {
			case errors.As(err, &callErr):
				return result, callErr
			case errors.As(err, &api):
				failure := webconsole.HTTPError(api.StatusCode, cmp.Or(api.Message, api.RawJSON()))
				c.last.Store(failure)
				if api.StatusCode == 429 {
					c.resume.Store(time.Now().Add(30 * time.Second).UnixMilli())
				}
				if api.StatusCode < 500 {
					return result, failure
				}
				err = failure
			case errors.As(err, &status):
				failure := webconsole.HTTPError(status.code, status.msg)
				c.last.Store(failure)
				if status.code == 429 {
					c.resume.Store(time.Now().Add(30 * time.Second).UnixMilli())
				}
				if status.code < 500 {
					return result, failure
				}
				err = failure
			case webconsole.ErrorKind(err) == "network_error":
				err = c.failure("network_error", err)
			default:
				return result, c.failure("invalid_response", err)
			}
		} else {
			if saveErr := storage.RecordUsage(c.db, session, e.Model, reply.usage); saveErr != nil {
				c.Store.Warningf("Token 写入失败: %v", saveErr)
			}
			if reply.finish == "length" {
				return result, c.failure("length", errors.New("finish_reason=length"))
			}
			if daily {
				log.Info().Int64("prompt_tokens", reply.usage.Prompt).Int64("completion_tokens", reply.usage.Completion).Msg("daily_usage")
				if reply.finish != "" && reply.finish != "stop" {
					return result, c.failure("invalid_response", fmt.Errorf("群层请求未正常结束: %s", reply.finish))
				}
			}
			if strings.TrimSpace(reply.content) == "" {
				err = c.failure("empty_content", errors.New("模型返回空内容"))
				delay = 200 * time.Millisecond
			} else if daily {
				// 残缺 JSON 可能被自动修复为看似有效的部分结果，不能据此推进日期。
				parsed, parseErr := parseStrict(reply.content)
				if parseErr != nil {
					log.Warn().Str("session", session).Int("chars", utf8.RuneCountInString(reply.content)).Str("preview", prompts.Limit(strings.TrimSpace(reply.content), 200)).Err(parseErr).Msg("daily_invalid_json")
					return result, c.failure("invalid_json", parseErr)
				}
				return parsed, nil
			} else {
				parsed, parseErr := parse(reply.content)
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
