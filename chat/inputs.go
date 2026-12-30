package chat

import (
	"cmp"
	"database/sql"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

// Mood 把沉淀后的心情三维度转换为给模型或群友看的文字描述。
func Mood(state storage.State, human bool) string {
	m := settle(state, time.Now())
	tier := func(value, high, low float64) int {
		switch {
		case value > high:
			return 0
		case value > low:
			return 1
		case value >= -low:
			return 2
		case value >= -high:
			return 3
		default:
			return 4
		}
	}
	words, sep := prompts.MoodForModel, "；"
	if human {
		words, sep = prompts.MoodForPeople, "，"
	}
	levels := []int{tier(m[0], .6, .2), tier(m[1], .65, .4), tier(m[2], .5, .15)}
	var parts []string
	for i, index := range levels {
		if word := words[i][index]; word != "" {
			parts = append(parts, word)
		}
	}
	return strings.Join(parts, sep)
}

// InvalidateGroupInfo 清空群信息缓存，下次看群时重新拉取群名和人数。
func (s *Session) InvalidateGroupInfo() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.groupInfoAt = time.Time{}
}

func (s *Session) refreshGroupInfo() string {
	s.mu.Lock()
	self, info := s.self, s.groupInfo
	if time.Since(s.groupInfoAt) < time.Hour {
		s.mu.Unlock()
		return info
	}
	s.mu.Unlock()
	self = s.botSelf(self)
	if self == 0 {
		return info
	}
	gid, err := s.groupID()
	if err != nil {
		s.Store.Warningf("%v", err)
		return ""
	}
	data, err := s.Action(s.ctx, self, "get_group_info", map[string]any{"group_id": gid, "no_cache": true})
	if err != nil {
		s.Store.Warningf("%v", err)
		s.mu.Lock()
		s.groupInfo = ""
		s.mu.Unlock()
		return ""
	}
	count := func(key string) string {
		value := data.Get(key)
		if value.Value() == nil {
			return "未知"
		}
		return value.String()
	}
	info = fmt.Sprintf("群名 %s；现在 %s 人，上限 %s", data.Get("group_name").Str, count("member_count"), count("max_member_count"))
	s.mu.Lock()
	s.groupInfo = info
	s.groupInfoAt = time.Now()
	s.mu.Unlock()
	return info
}

func groupHeat(history []messages.Message, bot string, now time.Time) string {
	speakers := map[string]bool{}
	partners := map[string]int{}
	names := map[string]string{}
	var order []string
	last := ""
	own, others, turns, reacts := 0, 0, 0, 0
	speaking := false
	for _, m := range history {
		if !m.Time.After(now.Add(-15 * time.Minute)) {
			continue
		}
		if m.Name == bot && m.Kind == messages.KindReaction {
			reacts++
			continue
		}
		if m.Action() {
			continue
		}
		if m.Name != bot {
			last = cmp.Or(m.User, m.Name)
			speakers[last] = true
			names[last] = m.Name
			others++
			speaking = false
			continue
		}
		own++
		if speaking {
			continue
		}
		turns++
		speaking = true
		if last != "" {
			if partners[last] == 0 {
				order = append(order, last)
			}
			partners[last]++
		}
	}
	heat := fmt.Sprintf("近15分钟群友 %d 条、%d 人在说话", others, len(speakers))
	if own == 0 {
		heat += "；你一句没说"
	} else {
		heat += fmt.Sprintf("；你开口 %d 次、共 %d 条", turns, own)
		top := ""
		for _, id := range order {
			if partners[id] > partners[top] {
				top = id
			}
		}
		if partners[top] >= 2 {
			heat += fmt.Sprintf("，其中 %d 次是在接 %s 的话", partners[top], names[top])
		}
	}
	if reacts > 0 {
		heat += fmt.Sprintf("；贴了 %d 次表情", reacts)
	}
	return heat
}

func calendarDay(t time.Time) time.Time {
	y, m, d := t.Date()
	return time.Date(y, m, d, 0, 0, 0, 0, time.UTC)
}

type profile struct {
	User        string   `json:"user_id,omitempty"`
	Name        string   `json:"name"`
	Affinity    *int     `json:"affinity,omitempty"`
	Relation    string   `json:"relation,omitempty"`
	Summary     string   `json:"summary"`
	Days        *int     `json:"last_seen_days"`
	RecentNotes []string `json:"recent_notes,omitempty"`
}

func (s *Session) profiles(unread []messages.Message, now time.Time) []profile {
	seen := map[string]bool{}
	result := []profile{}
	names := map[string]string{}
	for _, m := range unread {
		names[m.User] = m.Name
	}
	for _, m := range unread {
		if m.User == "" || m.Name == s.Role.Name || m.User == messages.GroupBot || seen[m.User] {
			continue
		}
		seen[m.User] = true
		var summary, last, updated string
		var affinity float64
		err := s.DB.QueryRow(`SELECT summary,affinity,coalesce(last_interaction_at,''),cast(affinity_updated_at as text)
			FROM nyabot_user_profiles WHERE session_id=? AND user_id=?`, s.ID, m.User).Scan(&summary, &affinity, &last, &updated)
		if err != nil && err != sql.ErrNoRows {
			s.Store.Warningf("%v", err)
			continue
		}
		var days *int
		if last != "" {
			t, err := storage.ParseTime(last)
			if err != nil {
				s.Store.Warningf("%v", err)
			} else {
				days = new(int(calendarDay(now).Sub(calendarDay(t)).Hours() / 24))
			}
		}
		if settled, err := settleAffinity(affinity, updated, now); err != nil {
			s.Store.Warningf("%v", err)
		} else {
			affinity = settled
		}
		result = append(result, profile{User: m.User, Name: names[m.User], Summary: summary, Affinity: new(int(math.RoundToEven(affinity))), Days: days})
	}
	return result
}

type promptMessage struct {
	Index   *int   `json:"index,omitempty"`
	Time    string `json:"time,omitempty"`
	ID      string `json:"id,omitempty"`
	Name    string `json:"name"`
	Content string `json:"content"`
}

type speaker struct {
	Index    int               `json:"index"`
	User     string            `json:"user_id"`
	Name     string            `json:"user_name"`
	Mentions map[string]string `json:"mentioned,omitempty"`
}

func recentMessages(previous []messages.Message) []promptMessage {
	recent := []promptMessage{}
	remaining := 2400
	for i := len(previous) - 1; i >= 0 && remaining > 0 && len(recent) < 20; i-- {
		m := previous[i]
		content := prompts.Limit(m.Render(), remaining)
		recent = append(recent, promptMessage{Time: m.Time.Format("15:04"), Name: m.Name, Content: content})
		remaining -= utf8.RuneCountInString(content)
	}
	slices.Reverse(recent)
	return recent
}

func (s *Session) inputs(state storage.State, previous, unread []messages.Message, now time.Time) map[string]any {
	fields, _ := s.buildInputs(state, previous, unread, now)
	return fields
}

func (s *Session) buildInputs(state storage.State, previous, unread []messages.Message, now time.Time) (map[string]any, []profile) {
	knowledge := []string{}
	for _, line := range s.Role.Knowledges {
		if strings.TrimSpace(line) != "" {
			knowledge = append(knowledge, "【设定/knowledge】 "+line)
		}
	}
	slices.Sort(knowledge)
	recent := recentMessages(previous)
	newMsgs := []promptMessage{}
	speakers := []speaker{}
	for i, m := range unread {
		newMsgs = append(newMsgs, promptMessage{Index: new(i), Time: m.Time.Format("15:04"), ID: m.User, Name: m.Name, Content: m.Render()})
		speakers = append(speakers, speaker{i, m.User, m.Name, m.Mentions})
	}
	s.mu.Lock()
	history := slices.Clone(s.history)
	s.mu.Unlock()
	replies := []string{}
	for _, m := range history[max(0, len(history)-20):] {
		if m.Name == s.Role.Name && !m.Action() {
			replies = append(replies, m.Render())
		}
	}
	m := settle(state, now)
	emotion := Emotion{Valence: round2(m[0]), Arousal: round2(m[1]), Dominance: round2(m[2])}
	profiles := s.profiles(unread, now)
	jargons, err := s.index.MatchJargon(previous, unread)
	if err != nil {
		s.Store.Warningf("黑话匹配失败: %v", err)
		jargons = []string{}
	}
	return map[string]any{
		"bot_name": s.Role.Name, "appearance": s.Role.Appearance, "profile": s.Role.Profile,
		"bottom_lines": s.Role.BottomLines, "self_life": state.LifeText(), "self_in_group": state.Layer.Render(),
		"presets": knowledge, "group_notes": state.Notes.Render(), "group_info": s.refreshGroupInfo(),
		"related_profiles": profiles, "search_result": []string{}, "jargon": jargons,
		"summary": prompts.Limit(state.Summary, 1200), "missed": []string{}, "recent_msgs": recent,
		"new_msgs": newMsgs, "new_msg_speakers": speakers, "time_info": prompts.TimeInfo(now),
		"emotion":           emotion,
		"group_heat":        groupHeat(history, s.Role.Name, now),
		"my_recent_replies": replies[max(0, len(replies)-6):], "focus": nil, "recalled_history": "无",
		"diary": []string{}, "plan": "", "web_results": []string{}, "feed": []string{}, "today": []string{}, "now": "", "weather": "",
	}, profiles
}
