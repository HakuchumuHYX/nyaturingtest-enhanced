package external

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"

	"github.com/tidwall/gjson"

	"hakubot-autochat/plugins/nyaturingtest/config"
	"hakubot-autochat/plugins/nyaturingtest/prompts"
)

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
		return gjson.Result{}, fmt.Errorf("%s: HTTP %d", endpoint.Model, res.StatusCode)
	}
	var raw json.RawMessage
	if err := json.NewDecoder(res.Body).Decode(&raw); err != nil {
		return gjson.Result{}, err
	}
	return gjson.ParseBytes(raw), nil
}

func Search(ctx context.Context, client *http.Client, e config.Endpoint, query, question string) ([]string, error) {
	e.URL = strings.TrimRight(e.URL, "/") + "/search"
	body := map[string]any{"query": prompts.Prefix(query, 128), "count": 5}
	if question != "" {
		body["ori_question"] = prompts.Prefix(question, 128)
	}
	response, err := Post(ctx, client, e, body)
	if err != nil {
		return nil, err
	}
	lines := []string{}
	for _, row := range response.Get("results").Array() {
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
