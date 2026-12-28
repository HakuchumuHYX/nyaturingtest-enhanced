package clients

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
	"unicode"

	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/webconsole"
)

// Post 向配置的端点发送 Bearer 鉴权的 JSON POST 请求，只接受 2xx 响应并解析为 JSON。
func Post(ctx context.Context, client *http.Client, endpoint config.Endpoint, body any) (gjson.Result, error) {
	data, err := json.Marshal(body)
	if err != nil {
		return gjson.Result{}, err
	}
	ctx, cancel := context.WithTimeout(ctx, endpoint.Duration())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint.URL, bytes.NewReader(data))
	if err != nil {
		return gjson.Result{}, err
	}
	req.Header.Set("Authorization", "Bearer "+endpoint.Key)
	req.Header.Set("Content-Type", "application/json")
	res, err := client.Do(req)
	if err != nil {
		return gjson.Result{}, err
	}
	defer res.Body.Close()
	if res.StatusCode/100 != 2 {
		raw, _ := io.ReadAll(io.LimitReader(res.Body, 4096))
		return gjson.Result{}, webconsole.HTTPError(res.StatusCode, string(raw))
	}
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		return gjson.Result{}, err
	}
	if !gjson.ValidBytes(raw) {
		return gjson.Result{}, fmt.Errorf("响应不是合法 JSON")
	}
	return gjson.ParseBytes(raw), nil
}

// Searcher 封装联网搜索端点的固定依赖，对外提供按群记账的检索接口。
type Searcher struct {
	HTTP     *http.Client
	Store    *webconsole.Store
	Endpoint config.Endpoint
}

// NewSearcher 创建联网搜索客户端。
func NewSearcher(httpClient *http.Client, store *webconsole.Store, endpoint config.Endpoint) *Searcher {
	return &Searcher{HTTP: httpClient, Store: store, Endpoint: endpoint}
}

// Enabled 判断联网搜索端点和 HTTP 客户端是否已就绪。
func (s *Searcher) Enabled() bool {
	return s != nil && s.HTTP != nil && s.Endpoint.Key != ""
}

// Search 调用联网搜索接口并整理成摘要行，同时把调用记录到 WebConsole。
func (s *Searcher) Search(ctx context.Context, group, query, question string) (results []string, err error) {
	start := time.Now()
	defer func() { s.Store.Call("web_search", "search", group, start, err) }()
	e := s.Endpoint
	e.URL += "/search"
	body := map[string]any{"query": prefix(query, 128), "count": 5}
	if question != "" {
		body["ori_question"] = prefix(question, 128)
	}
	response, err := Post(ctx, s.HTTP, e, body)
	if err != nil {
		return nil, err
	}
	lines := []string{}
	rows := response.Get("results")
	if !rows.IsArray() {
		return nil, fmt.Errorf("搜索响应缺少 results 数组")
	}
	for _, row := range rows.Array() {
		if !row.IsObject() {
			return nil, fmt.Errorf("搜索结果不是对象")
		}
		date := prefix(row.Get("date").Str, 10)
		if date == "" {
			date = "日期不明"
		}
		text := row.Get("summary").Str
		if text == "" {
			text = row.Get("snippet").Str
		}
		text = prefix(strings.Join(strings.Fields(text), " "), 400)
		lines = append(lines, fmt.Sprintf("%s（%s，%s）：%s", row.Get("title").Str, row.Get("site_name").Str, date, text))
	}
	return lines, nil
}

func prefix(s string, limit int) string {
	if limit <= 0 {
		return ""
	}
	count := 0
	for i := range s {
		if count == limit {
			return s[:i]
		}
		count++
	}
	return s
}

func limitText(s string, limit int) string {
	if limit <= 0 {
		return ""
	}
	count := 0
	cut := -1
	for i := range s {
		if count == limit-1 {
			cut = i
		}
		if count == limit {
			return strings.TrimRightFunc(s[:cut], unicode.IsSpace) + "…"
		}
		count++
	}
	return s
}
