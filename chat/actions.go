package chat

import (
	"cmp"
	"database/sql"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

const reactMaxAge = 15 * time.Minute

func (s *Session) facesPrompt(self int64) string {
	s.faces.Lock()
	defer s.faces.Unlock()
	if s.faceNames != nil {
		return s.reactionPrompt
	}
	data, err := s.Action(s.ctx, self, "fetch_sys_faces", nil)
	if err != nil {
		s.Store.Warningf("%v", err)
		return ""
	}
	var small, big, emoji []string
	aliases := map[string]string{}
	s.faceIDs = map[string]string{}
	s.faceNames = map[string]string{}
	for _, pack := range data.Get("packs").Array() {
		for _, face := range pack.Get("emojis").Array() {
			id := face.Get("q_sid").String()
			name := strings.TrimLeft(face.Get("q_des").Str, "/")
			if id == "" || s.faceNames[id] != "" || s.faceIDs[id] != "" {
				continue
			}
			if id[0] < '0' || id[0] > '9' {
				r, _ := utf8.DecodeRuneInString(id)
				s.faceIDs[id] = strconv.Itoa(int(r))
				emoji = append(emoji, id)
				continue
			}
			s.faceNames[id] = name
			switch name {
			case "中龙舟", "大龙舟", "新年中龙", "新年大龙", "中火车", "大火车", "蛇身", "蛇尾":
				continue
			}
			if s.faceIDs[name] != "" {
				continue
			}
			s.faceIDs[name] = id
			for _, a := range face.Get("emoji_name_alias").Array() {
				if aliases[a.Str] == "" {
					aliases[a.Str] = id
				}
			}
			if face.Get("is_super").Bool() {
				big = append(big, name)
			} else {
				small = append(small, name)
			}
		}
	}
	for alias, id := range aliases {
		if s.faceIDs[alias] == "" {
			s.faceIDs[alias] = id
		}
	}
	if faces := slices.Concat(small, big); len(faces) > 0 {
		s.reactionPrompt = "- QQ 表情：" + strings.Join(faces, "、")
		if len(emoji) > 0 {
			s.reactionPrompt += "\n- emoji：" + strings.Join(emoji, "")
		}
	}
	return s.reactionPrompt
}

// MemberName 解析成员群名片，优先使用已存记录，缺失时向 OneBot 查询并做重名区分。
func (s *Session) MemberName(self int64, id string, known bool) string {
	if id == fmt.Sprint(self) {
		return s.Role.Name
	}
	if id == "all" || id == "" {
		return ""
	}
	if known {
		var name string
		err := s.DB.QueryRowContext(s.ctx, `SELECT user_name FROM nyabot_global_messages
   WHERE session_id=? AND user_id=? ORDER BY time DESC,id DESC LIMIT 1`, s.ID, id).Scan(&name)
		if err == nil && name != "" {
			return name
		}
		if err != nil && err != sql.ErrNoRows {
			s.Store.Warningf("%v", err)
		}
	}
	uid, err := strconv.ParseInt(id, 10, 64)
	if err != nil {
		s.Store.Warningf("%v", err)
		return ""
	}
	gid, err := s.groupID()
	if err != nil {
		s.Store.Warningf("%v", err)
		return ""
	}
	info, err := s.Action(s.ctx, self, "get_group_member_info", map[string]any{"group_id": gid, "user_id": uid})
	if err != nil {
		s.Store.Warningf("%v", err)
		return ""
	}
	return messages.DistinctName(cmp.Or(info.Get("card").Str, info.Get("nickname").Str, id), id, s.Role.Name)
}

func (s *Session) original(self int64, id string, faces map[string]string) messages.Message {
	s.mu.Lock()
	var stored messages.Message
	for _, batch := range s.messageBatches() {
		for _, item := range batch {
			if item.ID == id {
				stored = item
				stored.Parts = messages.CloneParts(item.Parts)
				stored.Pictures = nil
				break
			}
		}
	}
	s.mu.Unlock()
	if stored.ID == "" {
		var err error
		stored, _, err = storage.Original(s.DB, s.ID, id)
		if err != nil {
			s.Store.Warningf("%v", err)
		}
	}
	source, err := s.Action(s.ctx, self, "get_msg", map[string]any{"message_id": id})
	if err != nil {
		s.Store.Warningf("%v", err)
		return stored
	}
	if group := source.Get("group_id").String(); group != "" && group != s.ID {
		return messages.Message{}
	}
	sender := source.Get("sender")
	uid := sender.Get("user_id").String()
	if uid == "" {
		return stored
	}
	name := messages.DistinctName(cmp.Or(sender.Get("card").Str, sender.Get("nickname").Str, "未知"), uid, s.Role.Name)
	if uid == fmt.Sprint(self) {
		if s.Role.Name != "" && stored.Name == s.Role.Name {
			name = s.Role.Name
		} else {
			uid, name = messages.GroupBot, "群里的bot"
		}
	}
	result := messages.Message{User: uid, Name: name, Kind: messages.KindMessage}
	content := source.Get("message")
	if content.Type == gjson.String {
		if content.Str != "" {
			result.Parts = []messages.Part{{Type: messages.PartText, Text: content.Str}}
		}
		return result
	}
	for _, seg := range content.Array() {
		kind, data := seg.Get("type").Str, seg.Get("data")
		if kind == "forward" {
			copied := false
			for _, p := range stored.Parts {
				if p.Type == messages.PartForward && p.Text != "" {
					result.Parts = append(result.Parts, p)
					copied = true
					break
				}
			}
			if !copied {
				result.Parts = append(result.Parts, messages.Part{Type: messages.PartForward})
			}
			continue
		}
		if part, ok := messages.SegmentPart(kind, data, faces); ok {
			result.Parts = append(result.Parts, part)
			continue
		}
		if kind == "image" {
			result.AddPicture(data, true)
		}
	}
	return result
}

// ReadMessage 把 OneBot 事件转换为内部消息，解析 @、引用原消息并识别表情与图片。
func (s *Session) ReadMessage(self int64, event gjson.Result) messages.Message {
	s.facesPrompt(self)
	s.faces.Lock()
	faces := s.faceNames
	s.faces.Unlock()
	segments := messages.Segments(event)
	names := map[string]string{}
	var original messages.Message
	for _, seg := range segments {
		switch seg.Get("type").Str {
		case "at":
			id := seg.Get("data.qq").String()
			if _, ok := names[id]; !ok {
				names[id] = s.MemberName(self, id, false)
			}
		case "reply":
			if id := seg.Get("data.id").String(); id != "" {
				original = s.original(self, id, faces)
			}
		}
	}
	return messages.Read(event, s.Role.Name, segments, faces, names, original)
}

// RecordAction 把不进对话的群动作（贴表情、戳一戳等）直接写入历史，不放入待处理队列。
func (s *Session) RecordAction(m messages.Message) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ctx.Err() != nil {
		return nil
	}
	if err := s.remember(m); err != nil {
		return err
	}
	if m.Name != s.Role.Name && s.self != 0 {
		s.Wake()
	}
	return nil
}

// Reaction 记录群友给消息贴的表情；同一消息同一表情的多人回应合并为一条历史记录。
func (s *Session) Reaction(self int64, m messages.Message, emoji string, count int64) error {
	s.facesPrompt(self)
	m.ReactionEmoji = emoji
	s.faces.Lock()
	name := cmp.Or(messages.FaceName(emoji, s.faceNames), "未知")
	s.faces.Unlock()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ctx.Err() != nil {
		return nil
	}
	if self != 0 && s.self == 0 {
		s.self = self
	}
	selfID := strconv.FormatInt(self, 10)
	byBot := m.User == selfID
	if byBot && m.ReactionID != "" {
		s.markReactedLocked(m.ReactionID, time.Now())
	}
	recent := s.history[max(0, len(s.history)-20):]
	for _, target := range recent {
		if target.ID != m.ReactionID {
			continue
		}
		who := " " + target.Name + " 的"
		if s.Role.Name != "" && target.Name == s.Role.Name {
			who = "你的"
		}
		m.ReactionOwn = target.User == messages.GroupBot || target.User == selfID || (s.Role.Name != "" && target.Name == s.Role.Name)
		prefix := fmt.Sprintf("[给%s消息「%s」贴了表情:%s", who, prompts.Prefix(target.Render(), 20), name)
		if !byBot {
			for i, prev := range recent {
				if prev.ReactionID == m.ReactionID && prev.User != selfID && prev.ReactionEmoji == emoji {
					// 复用原记录 ID 原地更新库内行，保留最新时间挪到窗口末尾以重新进入未读。
					m.ID = prev.ID
					m.Reactors = slices.Clone(prev.Reactors)
					m.Mentions = map[string]string{prev.User: prev.Name}
					for user, n := range prev.Mentions {
						m.Mentions[user] = n
					}
					index := len(s.history) - len(recent) + i
					s.history = slices.Delete(s.history, index, index+1)
					break
				}
			}
			delete(m.Mentions, m.User)
			if !slices.Contains(m.Reactors, m.User) {
				m.Reactors = append(m.Reactors, m.User)
			}
			if count > 1 {
				names := make([]string, 0, len(m.Reactors))
				for _, id := range m.Reactors {
					if id == m.User {
						names = append(names, m.Name)
					} else {
						names = append(names, m.Mentions[id])
					}
				}
				prefix += fmt.Sprintf("，共 %d 人：%s", count, strings.Join(names, "、"))
			}
		}
		m.Kind = messages.KindReaction
		m.Parts = messages.ActionParts(prefix + "]")
		if err := s.remember(m); err != nil {
			return err
		}
		if !byBot && s.self != 0 {
			s.Wake()
		}
		break
	}
	return nil
}

type turnActions struct {
	messageID, pokeID    int64
	emojiID, react, poke string
}

func (s *Session) markReactedLocked(target string, now time.Time) {
	if target == "" {
		return
	}
	if s.reacted == nil {
		s.reacted = map[string]time.Time{}
	}
	cutoff := now.Add(-time.Hour)
	for id, at := range s.reacted {
		if at.Before(cutoff) {
			delete(s.reacted, id)
		}
	}
	s.reacted[target] = now
}

func (s *Session) markReacted(target string) {
	s.mu.Lock()
	s.markReactedLocked(target, time.Now())
	s.mu.Unlock()
}

// reactTargetID 检查消息是否可作为贴表情目标，满足条件时返回平台消息 ID。
func (s *Session) reactTargetID(m messages.Message, now time.Time) int64 {
	if m.User == messages.GroupBot || m.Name == s.Role.Name || m.ReactionOwn || m.OnlySticker() {
		return 0
	}
	if !m.Time.IsZero() && now.Sub(m.Time) > reactMaxAge {
		return 0
	}
	target := cmp.Or(m.ReactionID, m.PlatformID())
	id, err := strconv.ParseInt(target, 10, 64)
	if err != nil || id == 0 {
		return 0
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.recalled[m.ID] != "" || (m.ReactionID != "" && s.recalled[m.ReactionID] != "") {
		return 0
	}
	if at := s.reacted[target]; !at.IsZero() && now.Sub(at) < time.Hour {
		return 0
	}
	recent := s.history[max(0, len(s.history)-60):]
	for _, h := range recent {
		if h.Name == s.Role.Name && h.ReactionID == target {
			return 0
		}
	}
	return id
}

func (s *Session) hasReactCandidate(batch []messages.Message, now time.Time) bool {
	for _, m := range batch {
		if s.reactTargetID(m, now) != 0 {
			return true
		}
	}
	return false
}

// buildReactPrompt 构造独立贴表情例程的轻上下文提示词，不与 Feedback 共享可变字段。
func (s *Session) buildReactPrompt(self int64, state storage.State, fields map[string]any, profiles []profile) (string, error) {
	faces := s.facesPrompt(self)
	if faces == "" {
		return "", nil
	}
	members := make([]profile, len(profiles))
	for i, p := range profiles {
		members[i] = profile{
			Name:     p.Name,
			Relation: prompts.RelationForModel[relation(*p.Affinity)],
			Summary:  p.Summary,
			Days:     p.Days,
		}
	}
	reactFields := map[string]any{
		"bot_name":         fields["bot_name"],
		"self_life":        fields["self_life"],
		"self_in_group":    fields["self_in_group"],
		"jargon":           fields["jargon"],
		"related_profiles": members,
		"mood":             Mood(state, false),
		"group_heat":       fields["group_heat"],
		"recent_msgs":      fields["recent_msgs"],
		"new_msgs":         fields["new_msgs"],
		"time_info":        fields["time_info"],
	}
	return prompts.Dynamic(prompts.React, prompts.ReactFields, reactFields, map[string]string{"faces": faces})
}

// 决策时解析一次目标，发送时再检查会话和禁言。
func (s *Session) resolveActions(self int64, batch []messages.Message, feedback, react gjson.Result, now time.Time) turnActions {
	var actions turnActions
	if i := messageIndex(react.Get("react.index"), batch); i >= 0 {
		m := batch[i]
		if id := s.reactTargetID(m, now); id != 0 {
			name := strings.TrimPrefix(strings.Trim(react.Get("react.emoji").Str, "[]/ "), "表情:")
			// 去掉 emoji 变体选择符 U+FE0F，便于匹配 faceIDs。
			name = strings.ReplaceAll(strings.TrimSpace(strings.TrimPrefix(name, "表情：")), "\ufe0f", "")
			s.faces.Lock()
			emoji := s.faceIDs[name]
			if emoji == "" && m.ReactionID != "" && m.ReactionEmoji != "" && name == messages.FaceName(m.ReactionEmoji, s.faceNames) {
				emoji = m.ReactionEmoji
			}
			canonical := cmp.Or(messages.FaceName(emoji, s.faceNames), name)
			s.faces.Unlock()
			if emoji != "" {
				actions.messageID, actions.emojiID, actions.react = id, emoji, canonical
			}
		}
	}
	target := strings.TrimSpace(feedback.Get("poke").String())
	id, err := strconv.ParseInt(target, 10, 64)
	if err != nil || id <= 0 || id == self || target == messages.GroupBot {
		return actions
	}
	for _, m := range batch {
		if m.User == target {
			actions.pokeID, actions.poke = id, m.Name
			break
		}
		if name := m.Mentions[target]; name != "" {
			actions.pokeID, actions.poke = id, name
			break
		}
	}
	return actions
}

func (s *Session) sendReact(self int64, a turnActions) {
	if a.messageID != 0 && s.canSend() {
		target := strconv.FormatInt(a.messageID, 10)
		if _, err := s.Action(s.ctx, self, "set_msg_emoji_like", map[string]any{"message_id": a.messageID, "emoji_id": a.emojiID, "set": true}); err != nil {
			if strings.Contains(err.Error(), "65002") {
				s.markReacted(target)
			}
			s.Store.Warningf("贴表情失败: %v", err)
			return
		}
		s.markReacted(target)
	}
}

func (s *Session) sendPoke(self int64, a turnActions) {
	if a.pokeID != 0 && s.canSend() {
		gid, err := s.groupID()
		if err != nil {
			s.Store.Warningf("戳一戳失败: %v", err)
			return
		}
		if _, err := s.Action(s.ctx, self, "group_poke", map[string]any{"group_id": gid, "user_id": a.pokeID}); err != nil {
			s.Store.Warningf("戳一戳失败: %v", err)
		}
	}
}

// expand 读取合并转发内容（最多两层），附上图片让后台模型生成摘要并回写到原消息。
func (s *Session) expand(self int64, m messages.Message) error {
	var lines []string
	var pictures []clients.Image
	remaining, skipped, extra := 8000, 0, 0
	nodeCount := 0
	s.faces.Lock()
	faces := s.faceNames
	s.faces.Unlock()
	imageText := func(part gjson.Result) string {
		fallback := "[图片]"
		if part.Get("sub_type").Int() == 1 {
			fallback = "[表情包]"
		}
		if len(pictures) >= 20 {
			extra++
			return fallback
		}
		pic, reason, err := s.Images.ReadPicture(s.ctx, part.Get("url").Str, part.Get("file_unique").String())
		if err != nil {
			s.Store.Warningf("转发图片处理失败: %v", err)
			if reason != "" {
				return "[" + reason + "]"
			}
			return fallback
		}
		img := pic.Input
		img.Label = fmt.Sprintf("图%d", len(pictures)+1)
		pictures = append(pictures, img)
		return "[" + img.Label + "]"
	}
	var read func(string, int) error
	read = func(id string, depth int) error {
		data, err := s.Action(s.ctx, self, "get_forward_msg", map[string]any{"id": id})
		if err != nil {
			return err
		}
		nodes := data.Get("messages").Array()
		if depth == 1 {
			nodeCount = len(nodes)
		}
		indent := strings.Repeat("  ", depth-1)
		for _, row := range nodes {
			if remaining <= 0 {
				skipped++
				continue
			}
			sender := row.Get("sender")
			name := cmp.Or(sender.Get("card").Str, sender.Get("nickname").Str, sender.Get("user_id").String(), "未知")
			var text strings.Builder
			for _, seg := range row.Get("message").Array() {
				kind, part := seg.Get("type").Str, seg.Get("data")
				if kind == "forward" && depth < 2 {
					lines = append(lines, indent+name+"：转发了一份聊天记录：")
					if err := read(part.Get("id").Str, depth+1); err != nil {
						s.Store.Warningf("嵌套转发读取失败: %v", err)
						lines = append(lines, indent+"  [合并转发]")
					}
					continue
				}
				value := messages.SegmentText(kind, part, faces)
				if kind == "image" && value == "" {
					value = imageText(part)
				}
				text.WriteString(value)
			}
			body := strings.TrimSpace(text.String())
			if body == "" {
				continue
			}
			when := ""
			if t := row.Get("time").Int(); t > 0 {
				when = time.Unix(t, 0).Format("01-02 15:04 ")
			}
			line := indent + when + name + "：" + body
			lines = append(lines, line)
			remaining -= utf8.RuneCountInString(line)
		}
		return nil
	}
	if err := read(m.ForwardID, 1); err != nil {
		return err
	}
	fields := map[string]any{"bot_name": s.Role.Name, "sender_name": m.Name, "node_count": nodeCount, "lines": lines,
		"skipped_nodes": skipped, "skipped_images": extra}
	prompt, err := prompts.Dynamic(prompts.Forward, prompts.ForwardFields, fields, map[string]string{})
	if err != nil {
		return err
	}
	result, err := s.Background.Generate(s.ctx, s.ID, prompts.JsonSystemPrompt, prompt, pictures...)
	if err != nil {
		return err
	}
	summary := strings.TrimSpace(result.Get("summary").Str)
	if summary == "" {
		return fmt.Errorf("转发摘要为空")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ctx.Err() != nil {
		return s.ctx.Err()
	}
	for j, batch := range s.messageBatches() {
		for i := range batch {
			item := &batch[i]
			if item.ID != m.ID || !item.SetForward(nodeCount, summary) {
				continue
			}
			item.Substantive = true
			item.Time = time.Now()
			if j == 0 {
				saved := *item
				slices.SortStableFunc(s.history, func(a, b messages.Message) int { return a.Time.Compare(b.Time) })
				if err := storage.SaveMessage(s.DB, s.ID, saved); err != nil {
					return err
				}
			}
			s.Wake()
			return nil
		}
	}
	return nil
}
