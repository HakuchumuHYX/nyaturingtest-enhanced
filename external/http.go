// Package external 封装外部 HTTP 服务：通用 POST 调用、联网搜索和 Open-Meteo 天气查询。
package external

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/prompts"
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

// Search 调用联网搜索接口并整理成摘要行，同时把调用记录到 WebConsole。
func Search(ctx context.Context, store *webconsole.Store, group string, client *http.Client, e config.Endpoint, query, question string) (results []string, err error) {
	start := time.Now()
	defer func() { store.Call("web_search", "search", group, start, err) }()
	e.URL += "/search"
	body := map[string]any{"query": prompts.Prefix(query, 128), "count": 5}
	if question != "" {
		body["ori_question"] = prompts.Prefix(question, 128)
	}
	response, err := Post(ctx, client, e, body)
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
		date := prompts.Prefix(row.Get("date").Str, 10)
		if date == "" {
			date = "日期不明"
		}
		text := row.Get("summary").Str
		if text == "" {
			text = row.Get("snippet").Str
		}
		text = prompts.Prefix(strings.Join(strings.Fields(text), " "), 400)
		lines = append(lines, fmt.Sprintf("%s（%s，%s）：%s", row.Get("title").Str, row.Get("site_name").Str, date, text))
	}
	return lines, nil
}
