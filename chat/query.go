package chat

import (
	"bytes"
	"cmp"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"

	"autochat/plugins/nyaturingtest/cards"
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

func relation(level int) int {
	switch {
	case level >= 80:
		return 0
	case level >= 50:
		return 1
	case level >= 20:
		return 2
	case level > -20:
		return 3
	case level > -50:
		return 4
	default:
		return 5
	}
}

// QuerySlot 为记忆查询分配冷却名额；返回剩余等待时间，0 表示本次可以执行。
func (s *Session) QuerySlot(user string) time.Duration {
	s.queryMu.Lock()
	defer s.queryMu.Unlock()
	now := time.Now()
	wait := max(s.queries[user].Add(30*time.Second).Sub(now), s.queries[""].Add(3*time.Second).Sub(now))
	if wait > 0 {
		return wait
	}
	s.queries[user], s.queries[""] = now, now
	return 0
}

// Impression 汇总用户档案、最近发言和记忆召回，生成印象卡片的内容；没有记录时返回 nil。
func (s *Session) Impression(user, name string) (*cards.Impression, error) {
	state := s.Snapshot()
	var summary string
	var level float64
	var interactions int
	var updated, first string
	err := s.DB.QueryRow(`SELECT summary, affinity, interaction_count,cast(affinity_updated_at as text),coalesce(first_interaction_at,'') FROM nyabot_user_profiles
		WHERE session_id=? AND user_id=?`, s.ID, user).Scan(&summary, &level, &interactions, &updated, &first)
	if err != nil && err != sql.ErrNoRows {
		return nil, err
	}
	rows, err := s.DB.Query(`SELECT content,substr(time,1,10) FROM nyabot_global_messages WHERE session_id=? AND user_id=?
		ORDER BY time DESC,id DESC LIMIT 10`, s.ID, user)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var recent []string
	for rows.Next() {
		var content, day string
		if err := rows.Scan(&content, &day); err != nil {
			return nil, err
		}
		recent = append(recent, "["+day+"] "+content)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if len(recent) == 0 {
		recent = []string{"(暂无最近发言记录)"}
	}
	slices.Reverse(recent)
	var data bytes.Buffer
	enc := json.NewEncoder(&data)
	enc.SetEscapeHTML(false)
	for i, text := range recent {
		if i > 0 {
			data.WriteString(", ")
		}
		if err := enc.Encode(text); err != nil {
			return nil, err
		}
		data.Truncate(data.Len() - 1)
	}
	personal, other, err := s.index.About(s.ctx, user, name)
	if err != nil {
		var recall memory.RecallError
		if !errors.As(err, &recall) || s.ctx.Err() != nil {
			return nil, err
		}
		s.Store.Warningf("印象召回失败，使用已有档案和发言: %v", err)
	}
	if interactions == 0 && summary == "" && personal == "" && other == "" {
		return nil, nil
	}
	if level < 0 {
		stamp, err := storage.ParseTime(updated)
		if err != nil {
			return nil, err
		}
		level = SettledAffinity(level, stamp, time.Now())
	}
	affinity := int(math.RoundToEven(level))
	args := map[string]string{
		"bot_name": s.Role.Name, "self_life": state.Life, "self_in_group": cmp.Or(state.Layer, "(无)"),
		"name": name, "target_name": name, "today": time.Now().Format(time.DateOnly),
		"affinity": strconv.Itoa(affinity), "relation": prompts.RelationForModel[relation(affinity)],
		"interactions": strconv.Itoa(interactions), "summary": cmp.Or(summary, "(无)"),
		"target_text": cmp.Or(personal, "(无)"), "unscoped_text": cmp.Or(other, "(无)"), "recent": "[" + data.String() + "]",
	}
	result, err := s.Chat.Generate(s.ctx, s.ID, prompts.JsonSystemPrompt, prompts.Render(prompts.Impression, args))
	if err != nil {
		return nil, err
	}
	firstAt, err := storage.ParseTime(first)
	if err != nil {
		return nil, err
	}
	page := &cards.Impression{
		Name:         name,
		Bot:          s.Role.Name,
		Headline:     strings.TrimSpace(result.Get("headline").Str),
		Text:         strings.TrimSpace(result.Get("impression").Str),
		Recent:       strings.TrimSpace(result.Get("recent").Str),
		Interactions: interactions,
		First:        firstAt,
		Affinity:     affinity,
		Relation:     prompts.RelationForPeople[relation(affinity)],
	}
	if page.Headline == "" || page.Text == "" {
		return nil, fmt.Errorf("印象缺少标题或正文")
	}
	items := func(key string, limit int) []string {
		var values []string
		for _, item := range result.Get(key).Array() {
			text := strings.TrimSpace(item.String())
			if key == "tags" {
				text = strings.TrimLeft(text, "#")
			}
			if text == "" {
				continue
			}
			values = append(values, text)
			if len(values) == limit {
				break
			}
		}
		return values
	}
	page.Memories = items("memories", 3)
	page.Tags = items("tags", 5)
	return page, nil
}
