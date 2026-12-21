package chat

import (
	"errors"
	"log"
	"slices"
	"time"
	"unicode/utf8"

	"hakubot-autochat/plugins/nyaturingtest/messages"
	"hakubot-autochat/plugins/nyaturingtest/persona"
	"hakubot-autochat/plugins/nyaturingtest/prompts"
	"hakubot-autochat/plugins/nyaturingtest/storage"
)

func (s *Session) missedEpisodes(after time.Time) ([]string, error) {
	rows, err := s.DB.QueryContext(s.ctx, `SELECT content FROM nyabot_memories
  WHERE session_id=? AND category='episode' AND created_at>? ORDER BY created_at DESC`, s.ID, storage.Stamp(after))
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

func (s *Session) climb(self int64, history []messages.Message, previousLook time.Time) error {
	var recent []messages.Message
	for start := 0; start < len(history); {
		end, chars := start, 0
		for end < len(history) && end-start < 60 {
			chars += utf8.RuneCountInString(history[end].Content)
			if chars > 6000 && end > start {
				break
			}
			end++
		}
		batch := history[start:end]
		state := s.Snapshot()
		status, err := persona.Load(s.DB, state.Preset)
		if err != nil {
			return err
		}
		current := status.Current()
		if current.Get("mode").Str == "away" {
			return errors.New("爬楼暂停：角色已离开")
		}
		fields := s.inputs(state, recent, batch, time.Now())
		fields["now"] = status.DescribeNow(previousLook)
		result, threads, refs, err := s.askFeedback(self, state, batch, fields, false)
		if err != nil {
			if threads.Items == nil {
				return err
			}
			log.Printf("climb 跳过失败批次: %v", err)
		}
		valid, err := s.apply(batch, result, true, false)
		if err != nil {
			return err
		}
		if valid {
			if err := s.index.Correct(s.ctx, result, batch, s.Role.Name, refs); err != nil {
				log.Print(err)
			}
		}
		recent = batch[max(0, len(batch)-20):]
		start = end
	}
	return nil
}
