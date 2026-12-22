package chat

import (
	"database/sql"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/storage"
)

func round2(v float64) float64 {
	r := math.RoundToEven(v*100) / 100
	if r == 0 {
		return 0
	}
	return r
}

func settle(state storage.State, now time.Time) [3]float64 {
	hours := max(0, now.Sub(state.Updated).Hours())
	return [3]float64{
		state.Mood[0] * math.Exp(-.3*hours),
		.3 + (state.Mood[1]-.3)*math.Exp(-.5*hours),
		state.Mood[2] * math.Exp(-.25*hours),
	}
}

// SettledAffinity 返回好感度随时间衰减后的值；负值按每 72 小时减半，非负值保持不变。
func SettledAffinity(level float64, updated, now time.Time) float64 {
	if level >= 0 {
		return level
	}
	return level * math.Exp2(-max(0, now.Sub(updated).Hours())/72)
}

func settleAffinity(level float64, updated string, now time.Time) (float64, error) {
	if level >= 0 {
		return level, nil
	}
	last, err := storage.ParseTime(updated)
	if err != nil {
		return level, err
	}
	return SettledAffinity(level, last, now), nil
}

func parseAffinityDelta(change gjson.Result) int64 {
	switch change.Type {
	case gjson.Null:
		return 0
	case gjson.Number:
		delta, err := strconv.ParseInt(strings.TrimSpace(change.Raw), 10, 64)
		if err != nil {
			log.Warn().Err(err).Str("raw", change.Raw).Msg("好感度变化无效")
			return 0
		}
		return delta
	case gjson.String:
		delta, err := strconv.ParseInt(strings.TrimSpace(change.Str), 10, 64)
		if err != nil {
			log.Warn().Err(err).Str("raw", change.Raw).Msg("好感度变化无效")
			return 0
		}
		return delta
	default:
		if change.Exists() {
			log.Warn().Str("raw", change.Raw).Msg("好感度变化无效")
		}
		return 0
	}
}

func emotion(current [3]float64, raw gjson.Result) ([3]float64, bool) {
	valid := false
	for i, key := range []string{"valence", "arousal", "dominance"} {
		v := raw.Get(key)
		if !v.Exists() {
			continue
		}
		if v.Type == gjson.True || v.Type == gjson.False {
			log.Warn().Str("key", key).Str("raw", v.Raw).Msg("无效心情字段")
			return current, false
		}
		target, err := strconv.ParseFloat(strings.TrimSpace(v.String()), 64)
		if err != nil || math.IsNaN(target) || math.IsInf(target, 0) {
			log.Warn().Err(err).Str("key", key).Msg("无效心情字段")
			return current, false
		}
		lower := -1.0
		if i == 1 {
			lower = 0
		}
		current[i] = max(lower, min(1, current[i]+max(-.3, min(.3, target-current[i]))))
		valid = true
	}
	return current, valid
}

// apply 把一轮观察结果写入会话状态：心情、摘要、已读进度和活跃成员的好感度。
// climbing 为真时只要求进度单调推进，不覆盖已读进度。
func (s *Session) apply(unread []messages.Message, feedback gjson.Result, climbing, glancing bool) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.ctx.Err(); err != nil {
		return false, err
	}
	now := time.Now()
	state := s.state
	mood, valid := emotion(settle(state, now), feedback.Get("new_emotion"))
	if !valid {
		return false, nil
	}
	state.Mood = mood
	state.Updated = now
	if summary := feedback.Get("summary"); summary.Exists() && summary.Type != gjson.Null {
		text := []rune(summary.String())
		state.Summary = string(text[:min(len(text), 1200)])
	}
	until := unread[len(unread)-1].Time
	for _, m := range unread {
		if m.Time.After(until) {
			until = m.Time
		}
	}
	if until.After(state.Read) {
		state.Read = until
	}
	if !glancing {
		state.Climbed = until
	}
	err := storage.Write(s.DB, func(tx *sql.Tx) error {
		var climbed any
		if !state.Climbed.IsZero() {
			climbed = storage.Stamp(state.Climbed)
		}
		_, err := tx.Exec(`UPDATE nyabot_sessions SET valence=?,arousal=?,dominance=?,emotion_updated_at=?,
			chat_summary=?,last_read_time=?,climbed_until=? WHERE id=?`, state.Mood[0], state.Mood[1], state.Mood[2],
			storage.Stamp(state.Updated), state.Summary, storage.Stamp(state.Read), climbed, s.ID)
		if err != nil || climbing {
			return err
		}
		counts := map[string]int{}
		for _, m := range unread {
			if m.User != "" && m.User != messages.GroupBot && m.Name != s.Role.Name {
				counts[m.User]++
			}
		}
		changes := feedback.Get("affinity_changes").Map()
		for user, count := range counts {
			var level float64
			var updated string
			err := tx.QueryRow(`SELECT affinity, cast(affinity_updated_at AS text) FROM nyabot_user_profiles
				WHERE session_id=? AND user_id=?`, s.ID, user).Scan(&level, &updated)
			if err != nil && err != sql.ErrNoRows {
				return err
			}
			level, err = settleAffinity(level, updated, now)
			if err != nil {
				return err
			}
			delta := parseAffinityDelta(changes[user])
			level = max(-100, min(100, level+float64(max(-5, min(5, delta)))))
			stamp := storage.Stamp(now)
			_, err = tx.Exec(`INSERT INTO nyabot_user_profiles(session_id,user_id,interaction_count,
				first_interaction_at,last_interaction_at,affinity,affinity_updated_at,summary)
				VALUES (?,?,?,?,?,?,?,'') ON CONFLICT(session_id,user_id) DO UPDATE SET
				interaction_count=interaction_count+excluded.interaction_count,
				first_interaction_at=coalesce(first_interaction_at,excluded.first_interaction_at),
				last_interaction_at=excluded.last_interaction_at,affinity=excluded.affinity,
				affinity_updated_at=excluded.affinity_updated_at`, s.ID, user, count, stamp, stamp, level, stamp)
			if err != nil {
				return err
			}
		}
		return nil
	})
	if err == nil {
		s.state = state
	}
	return valid, err
}

func messageIndex(raw gjson.Result, batch []messages.Message) int {
	if raw.Type != gjson.Number {
		return -1
	}
	index, err := strconv.Atoi(raw.Raw)
	if err != nil || index < 0 || index >= len(batch) {
		return -1
	}
	return index
}
