package chat

import (
	"errors"
	"maps"
	"slices"
	"time"
	"unicode/utf8"

	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

func (s *Session) missedEpisodes(after time.Time) ([]string, error) {
	rows, err := s.DB.QueryContext(s.ctx, `SELECT content FROM nyabot_memories
		WHERE session_id=? AND category='episode' AND created_at>? ORDER BY created_at DESC,id DESC`, s.ID, storage.Stamp(after))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var kept []string
	remaining := 4000
	for remaining > 0 && rows.Next() {
		var text string
		if err := rows.Scan(&text); err != nil {
			return nil, err
		}
		text = prompts.Limit(text, remaining)
		kept = append(kept, text)
		remaining -= utf8.RuneCountInString(text)
	}
	slices.Reverse(kept)
	return kept, rows.Err()
}

func (s *Session) correct(feedback gjson.Result, batch []messages.Message, refs map[string]string) {
	if feedback.Get("corrections.#").Int() == 0 {
		return
	}
	// source 下标只指向本批，短期上下文仅用于补全名片。
	s.mu.Lock()
	context := slices.Concat(s.history, batch)
	s.mu.Unlock()
	known := map[string]string{}
	for _, m := range context {
		maps.Copy(known, m.Mentions)
	}
	delete(known, "")
	for _, m := range context {
		if m.User != "" {
			known[m.User] = m.Name
		}
	}
	sources := slices.Clone(batch)
	s.spawn(func() {
		if err := s.index.Correct(s.ctx, feedback, sources, s.Role.Name, refs, known); err != nil {
			s.Store.Warningf("记忆更正失败: %v", err)
		}
	})
}

// climb 分批回溯错过的消息，逐批走观察者更新心情和好感，直到追上本轮看群起点。
func (s *Session) climb(self int64, after, before, previousLook time.Time) error {
	var recent []messages.Message
	for {
		batch, err := storage.MessageBatch(s.ctx, s.DB, s.ID, storage.Stamp(after), storage.Stamp(before), 60, 6000)
		if err != nil || len(batch) == 0 {
			return err
		}
		state := s.Snapshot()
		fields := s.inputs(state, recent, batch, time.Now())
		result, _, refs, err := s.askFeedback(self, state, batch, fields, false, previousLook)
		if err != nil {
			return err
		}
		valid, err := s.apply(batch, result, true, false)
		if err != nil {
			return err
		}
		if !valid {
			return errors.New("爬楼反馈无效，保留本批进度")
		}
		s.correct(result, batch, refs)
		recent = batch[max(0, len(batch)-20):]
		after = batch[len(batch)-1].Time
	}
}
