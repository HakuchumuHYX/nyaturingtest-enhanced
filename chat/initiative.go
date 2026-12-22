package chat

import (
	"database/sql"
	"fmt"
	"math/rand/v2"
	"slices"
	"time"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/external"
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/persona"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

// initiate 在群聊静默足够久且处于允许时段时，尝试让角色主动开一个话题。
func (s *Session) initiate(now time.Time) (err error) {
	minute := now.Hour()*60 + now.Minute()
	rest, _ := prompts.RestDay(now)
	if minute < 600 || minute >= 1380 || !rest && (minute < 720 || minute >= 810 && minute < 1110) {
		return nil
	}
	if now.Format(time.DateOnly) != s.lastAttempt.Format(time.DateOnly) {
		s.attempts = 0
		s.lastAttempt = time.Time{}
	}
	if s.Role.Name == "" || s.attempts >= 2 || now.Sub(s.lastAttempt) < 4*time.Hour {
		return nil
	}
	s.mu.Lock()
	history, self, state := slices.Clone(s.history), s.self, s.state
	quiet := s.quietForInitiative(now)
	s.mu.Unlock()
	self = s.botSelf(self)
	if self == 0 || !quiet {
		return nil
	}
	last := history[len(history)-1]
	status, err := persona.Load(s.DB, state.Preset)
	if err != nil {
		return err
	}
	if status.Current().Get("mode").Str == "away" || rand.Float64() >= .3 {
		return nil
	}
	s.attempts++
	s.lastAttempt = now
	outcome := "skipped"
	defer func() {
		if err != nil {
			outcome = "failed"
		}
		log.Info().Str("group", s.ID).Str("outcome", outcome).Msg("initiative")
	}()
	recent := history[max(0, len(history)-20):]
	fields := s.inputs(state, recent, nil, now)
	fields["today"], _ = status.Lines()
	fields["mood"] = Mood(state, false)
	lastLook := s.lastLook
	if state.Read.After(lastLook) {
		lastLook = state.Read
	}
	fields["now"] = status.DescribeNow(lastLook)
	fields["plan"] = status.Plan
	fields["weather"] = external.Weather(s.ctx, s.Store, s.HTTP, status.Current())
	fields["feed"] = status.RecentFeed()
	fields["silence_minutes"] = int(now.Sub(last.Time).Minutes())
	threads, err := memory.OpenThreads(s.DB, s.ID, nil, false)
	if err != nil {
		return err
	}
	fields["threads"] = threads.Items
	fields["diary"] = status.ChatDiary(threads.Since)
	candidates := []messages.Message{}
	involved := map[string]bool{}
	for _, item := range threads.Items {
		if item.User != "" && !involved[item.User] {
			candidates = append(candidates, messages.Message{User: item.User, Name: item.Who})
			involved[item.User] = true
		}
	}
	// 悬着的事优先，其余成员按最近发言顺序。群名片取最新的一条。
	latest := map[string]string{}
	for i := len(recent) - 1; i >= 0; i-- {
		m := recent[i]
		if m.User != "" && latest[m.User] == "" {
			latest[m.User] = m.Name
			candidates = append(candidates, m)
		}
	}
	profiles := []profile{}
	for _, p := range s.profiles(candidates, now) {
		if !involved[p.User] && p.Summary == "" {
			continue
		}
		p.Relation = prompts.RelationForModel[relation(*p.Affinity)]
		p.User, p.Affinity = "", nil
		profiles = append(profiles, p)
		if len(profiles) >= max(8, len(involved)) {
			break
		}
	}
	fields["member_profiles"] = profiles
	rows, err := s.DB.QueryContext(s.ctx, `SELECT coalesce(nullif(subject_user_name,''),'无'),date,content FROM nyabot_memories WHERE session_id=?
		AND category!='impression' ORDER BY created_at DESC,id DESC LIMIT 40`, s.ID)
	if err != nil {
		return err
	}
	defer rows.Close()
	memories := []string{}
	for rows.Next() {
		var name, date, text string
		if err := rows.Scan(&name, &date, &text); err != nil {
			return err
		}
		memories = append(memories, fmt.Sprintf("【主体:%s|d:%s】%s", name, date, text))
	}
	if err := rows.Err(); err != nil {
		return err
	}
	slices.Reverse(memories)
	fields["recent_memories"] = memories
	keys := prompts.InitiativeFields
	args := map[string]string{"photo_rule": prompts.InitiativeSticker}
	if s.Settings.Image.Model != "" {
		keys = slices.Concat(keys, []string{"photos_last_hour", "photo_ready"})
		s.photoTimes = slices.DeleteFunc(s.photoTimes, func(t time.Time) bool { return now.Sub(t) >= time.Hour })
		fields["photos_last_hour"] = len(s.photoTimes)
		fields["photo_ready"] = now.After(s.photoReady)
		args["photo_output"] = ",\n  \"photo\": null"
		args["photo_rule"] = prompts.InitiativePhoto
	}
	prompt, err := prompts.Dynamic(prompts.Initiative, keys, fields, args)
	if err != nil {
		return err
	}
	result, err := s.Chat.Generate(s.ctx, s.ID, prompts.ChatSystemPrompt, prompt)
	if err != nil {
		return err
	}
	s.mu.Lock()
	quiet = s.quietForInitiative(time.Now())
	s.mu.Unlock()
	if !quiet {
		return nil
	}
	replies := parseReplies([]gjson.Result{result}, nil, s.Settings.Image.Model != "")
	s.dispatch(self, replies, history, nil, nil)
	if !s.Snapshot().Spoke.After(state.Spoke) {
		return nil
	}
	outcome = "sent"
	closed := result.Get("threads")
	s.partners = map[string]bool{}
	for _, m := range recent {
		if m.User != "" && m.Name != s.Role.Name {
			s.partners[m.User] = true
		}
	}
	if closed.IsArray() {
		for _, ref := range closed.Array() {
			for _, item := range threads.Items {
				if item.Ref == ref.Str && item.User != "" {
					s.partners[item.User] = true
				}
			}
		}
	}
	return storage.Write(s.DB, func(tx *sql.Tx) error { return threads.Close(tx, closed) })
}

// 调用方持有 s.mu。通知直接进入历史，检查 pending 无法发现这类活动。
func (s *Session) quietForInitiative(now time.Time) bool {
	if s.ctx.Err() != nil || len(s.pending) > 0 || s.mutedUntil.After(now) || len(s.history) == 0 {
		return false
	}
	last := s.history[len(s.history)-1]
	return last.Name != s.Role.Name && now.Sub(last.Time) >= 2*time.Hour
}
