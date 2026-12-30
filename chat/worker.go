package chat

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/images"
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/persona"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

var errAway = errors.New("角色已离开，暂停本轮看群")

type llmCallError struct{ err error }

func (e llmCallError) Error() string { return e.err.Error() }
func (e llmCallError) Unwrap() error { return e.err }

// decide 根据被叫、对话延续、戳一戳和节奏决定本轮是否看群，以及需要的发言意愿门槛。
func (s *Session) decide(unread []messages.Message, now time.Time, state storage.State) (string, float64, time.Duration) {
	conversation, poke := false, false
	for _, m := range unread {
		if m.Name == s.Role.Name {
			continue
		}
		if m.Addresses(s.Role.Name, s.Role.Aliases) {
			return "relevant", .3, 0
		}
		conversation = conversation || s.partners[m.User]
		poke = poke || m.Kind == messages.KindPoke && m.ToMe
	}
	count := unreadCount(unread, s.Role.Name)
	if count == 0 {
		return "", 0, 0
	}
	if conversation && now.Sub(state.Spoke) < 180*time.Second {
		return "conversation", .45, 0
	}
	if poke {
		return "poke", .45, 0
	}
	remaining := 180*time.Second - now.Sub(s.lastLook)
	if count >= 8 || remaining <= 0 {
		return "rhythm", .5, 0
	}
	return "", 0, remaining
}

func share(history []messages.Message, name string, now time.Time) float64 {
	turns, others := 0, 0
	own := false
	for i := len(history) - 1; i >= max(0, len(history)-20); i-- {
		m := history[i]
		if m.Action() {
			continue
		}
		if m.Name != name {
			others++
			own = false
			continue
		}
		if !own && now.Sub(m.Time) <= 15*time.Minute {
			turns++
		}
		own = true
	}
	return float64(turns) / float64(max(1, turns+others))
}

func (s *Session) statusFields(fields map[string]any, preset string, previousLook time.Time) (persona.Status, error) {
	status, err := persona.Load(s.DB, preset)
	if err != nil {
		return status, err
	}
	if status.Current().Get("mode").Str == "away" {
		return status, errAway
	}
	fields["today"], _ = status.Lines()
	fields["plan"] = status.Plan
	fields["now"] = status.DescribeNow(previousLook)
	return status, nil
}

func (s *Session) askFeedback(self int64, state storage.State, unread []messages.Message, fields map[string]any, relevant bool, previousLook time.Time) (gjson.Result, map[string]string, error) {
	lines, refs, err := s.index.Search(s.ctx, unread, state.Summary)
	if err != nil {
		s.Store.Warningf("记忆召回失败: %v", err)
	} else {
		fields["search_result"] = lines
	}
	fields["is_relevant"] = relevant
	args := map[string]string{}
	if s.Searcher.Enabled() {
		args["web_query_requirement"] = prompts.WebQueryRequirement
	}
	if _, err := s.statusFields(fields, state.Preset, previousLook); err != nil {
		return gjson.Result{}, nil, err
	}
	prompt, err := prompts.Dynamic(prompts.Feedback, prompts.FeedbackFields, fields, args)
	if err != nil {
		return gjson.Result{}, nil, err
	}
	feedback, err := s.Feedback.Generate(s.ctx, s.ID, prompts.FeedbackSystemPrompt, prompt)
	if err != nil {
		return feedback, refs, llmCallError{err: err}
	}
	return feedback, refs, nil
}

// 同一轮固定消息顺序与时间边界，只刷新异步修改过的内容，不把新收到的消息或延后时间戳带入本轮。
func (s *Session) refreshMessages(previous, unread []messages.Message, focus int) []clients.Image {
	s.mu.Lock()
	defer s.mu.Unlock()
	current := make(map[string]*messages.Message, len(s.history))
	for i := range s.history {
		current[s.history[i].ID] = &s.history[i]
	}
	for _, batch := range [][]messages.Message{previous, unread} {
		for i, m := range batch {
			if latest := current[m.ID]; m.ID != "" && latest != nil {
				originalTime := batch[i].Time
				batch[i] = *latest
				batch[i].Time = originalTime
			}
			if note, ok := s.recalled[m.ID]; ok {
				batch[i].Recall(note)
			}
		}
	}
	if focus < 0 {
		return nil
	}
	var inputs []clients.Image
	for _, img := range s.originals[unread[focus].ID] {
		if img.URL != "" {
			inputs = append(inputs, img)
		}
	}
	return inputs
}

func (s *Session) chatMessages(fields map[string]any, previous, unread []messages.Message, focus int) []clients.Image {
	inputs := s.refreshMessages(previous, unread, focus)
	fields["recent_msgs"] = recentMessages(previous)
	type chatMessage struct {
		ID      string `json:"id"`
		Name    string `json:"name"`
		Content string `json:"content"`
	}
	items := make([]chatMessage, len(unread))
	for i, m := range unread {
		id := m.PlatformID()
		items[i] = chatMessage{id, m.Name, m.Render()}
	}
	fields["new_msgs"] = items
	if focus < 0 {
		return nil
	}
	fields["focus"] = items[focus]
	return inputs
}

func unreadCount(batch []messages.Message, bot string) int {
	count := 0
	for _, m := range batch {
		if m.Name != bot {
			count++
		}
	}
	return count
}

func unreadStart(history []messages.Message, read time.Time) int {
	start := len(history)
	chars := 0
	for start > 0 && len(history)-start < 60 {
		m := history[start-1]
		chars += utf8.RuneCountInString(m.Render())
		if !m.Time.After(read) || chars > 6000 && start < len(history) {
			break
		}
		start--
	}
	// 以时间记录已读进度，不能把同一时刻的消息拆给爬楼和未读两侧。
	for start > 0 && start < len(history) && history[start-1].Time.UnixMicro() == history[start].Time.UnixMicro() {
		start--
	}
	return start
}

type turnContext struct {
	state        storage.State
	fields       map[string]any
	profiles     []profile
	feedback     gjson.Result
	actions      turnActions
	focus        int
	previousLook time.Time
	history      []messages.Message
	unread       []messages.Message
	start        int
}

// process 执行一次看群流程：判断离开或爬楼、请求观察者、更新状态、决定是否发言并分发回复。
func (s *Session) process(history, incoming []messages.Message, self int64) time.Duration {
	state := s.Snapshot()
	now := time.Now()
	start := unreadStart(history, state.Read)
	unread := history[start:]
	if len(unread) == 0 {
		return 0
	}
	status, err := persona.Load(s.DB, state.Preset)
	if err != nil {
		s.Store.Warningf("读取人设状态失败: %v", err)
		return 0
	}
	current := status.Current()
	if current.Get("mode").Str == "away" {
		var calls []string
		for _, m := range incoming {
			if m.Name != s.Role.Name && (m.Addresses(s.Role.Name, s.Role.Aliases) || m.Kind == messages.KindPoke && m.ToMe) {
				calls = append(calls, m.Time.Format("15:04 ")+m.Name+"："+prompts.Limit(m.Render(), 100))
			}
		}
		if len(calls) > 0 {
			s.Timeline.NoteCalls(state.Preset, s.Role, calls)
		}
		return 0
	}
	glancing := current.Get("source").Str == "called"
	after := state.Climbed
	if glancing {
		after = state.Read
	}
	var skipped int
	before := unread[0].Time
	if !after.IsZero() && after.Before(before) && (after.Before(state.Read) || start == 0 || history[start-1].Time.After(state.Read)) {
		var calls []messages.Message
		skipped, calls, err = storage.Missed(s.ctx, s.DB, s.ID, after, before, state.Read)
		if err != nil {
			s.Store.Warningf("读取未看消息失败: %v", err)
			return 0
		}
		unread = slices.Concat(calls, unread)
	}
	trigger, threshold, wait := s.decide(unread, now, state)
	if trigger == "" {
		return wait
	}
	s.mu.Lock()
	previousLook := s.lastLook
	if state.Read.After(previousLook) {
		previousLook = state.Read
	}
	s.mu.Unlock()
	var missed []string
	if skipped > 0 {
		missed, err = s.missedEpisodes(after)
		if err != nil {
			s.Store.Warningf("读取爬楼进度失败: %v", err)
			return 0
		}
	}
	if !glancing && skipped > 0 {
		if err := s.climb(self, after, before, previousLook); err != nil {
			if errors.Is(err, errAway) || s.ctx.Err() != nil {
				return 0
			}
			s.Store.Warningf("爬楼失败: %v", err)
			return 180 * time.Second
		}
		state = s.Snapshot()
	}
	if skipped > 0 {
		s.refreshMessages(history[:start], unread, -1)
	}
	now = time.Now()
	s.mu.Lock()
	s.lastLook = now
	s.mu.Unlock()
	turn, speak, wait := s.observeTurn(self, state, history, unread, start, trigger, threshold, previousLook, now, skipped, glancing, missed)
	if !speak {
		return wait
	}
	s.respondTurn(self, turn)
	return 0
}

func (s *Session) observeTurn(self int64, state storage.State, history, unread []messages.Message, start int, trigger string, threshold float64, previousLook, now time.Time, skipped int, glancing bool, missed []string) (turnContext, bool, time.Duration) {
	fields, initialProfiles := s.buildInputs(state, history[:start], unread, now)
	if skipped > 0 {
		line := fmt.Sprintf("这段一共 %d 条，你都翻过了", skipped)
		if glancing {
			line = fmt.Sprintf("中间还有 %d 条没细看", skipped)
		}
		fields["missed"] = append(missed, line)
	}
	var reactCh chan gjson.Result
	reactCtx, cancelReact := context.WithCancel(s.ctx)
	defer cancelReact()
	if s.hasReactCandidate(unread, now) {
		reactPrompt, err := s.buildReactPrompt(self, state, fields, initialProfiles)
		if err != nil {
			s.Store.Warningf("生成贴表情提示失败: %v", err)
		} else if reactPrompt != "" {
			reactCh = make(chan gjson.Result, 1)
			go func() {
				res, err := s.Chat.Generate(reactCtx, s.ID, prompts.ReactSystemPrompt, reactPrompt)
				if err != nil {
					if reactCtx.Err() == nil {
						log.Warn().Err(err).Msg("请求贴表情失败")
					}
					reactCh <- gjson.Result{}
					return
				}
				reactCh <- res
			}()
		}
	}
	feedback, refs, err := s.askFeedback(self, state, unread, fields, trigger == "relevant", previousLook)
	if err != nil {
		if errors.Is(err, errAway) || s.ctx.Err() != nil {
			return turnContext{}, false, 0
		}
		log.Error().Err(err).Msg("请求反馈失败")
		var callErr llmCallError
		if !errors.As(err, &callErr) {
			return turnContext{}, false, 180 * time.Second
		}
	}
	var reactResult gjson.Result
	if reactCh != nil {
		reactResult = <-reactCh
	}
	s.refreshMessages(nil, unread, -1)
	valid, err := s.apply(unread, feedback, false, glancing)
	if err != nil {
		if s.ctx.Err() != nil {
			return turnContext{}, false, 0
		}
		s.Store.Warningf("保存看群状态失败: %v", err)
		return turnContext{}, false, 180 * time.Second
	}
	selfShare := share(history, s.Role.Name, now)
	speak := trigger == "relevant"
	var willing any
	focus := -1
	if valid {
		s.correct(feedback, unread, refs)
		score := clients.Score(feedback.Get("willing"), 0)
		willing = score
		speak = score >= threshold
		focus = messageIndex(feedback.Get("focus"), unread)
		if focus >= 0 && unread[focus].Name == s.Role.Name {
			focus = -1
		}
		if trigger == "rhythm" && selfShare >= .1 {
			speak = false
		}
	} else {
		feedback = gjson.Result{}
	}
	s.mu.Lock()
	muted := time.Now().Before(s.mutedUntil)
	speak = speak && !muted
	s.mu.Unlock()
	actions := s.resolveActions(self, unread, feedback, reactResult, time.Now())
	var focusText string
	if focus >= 0 {
		focusText = unread[focus].Name + ": " + prompts.Prefix(unread[focus].Render(), 100)
	}
	count := unreadCount(unread, s.Role.Name)
	s.Store.Record(`INSERT INTO autochat_looks(created_at_ms,group_id,trigger,unread,willing,threshold,self_share,
		muted,speak,focus,react,poke) VALUES(?,?,?,?,?,?,?,?,?,NULLIF(?,''),NULLIF(?,''),NULLIF(?,''))`,
		time.Now().UnixMilli(), s.ID, trigger, count, willing, threshold, selfShare, muted, speak, focusText, actions.react, actions.poke)
	log.Info().Str("group", s.ID).Str("trigger", trigger).Int("unread", count).Interface("willing", willing).Float64("threshold", threshold).Float64("self_share", selfShare).Bool("muted", muted).Bool("speak", speak).Msg("speak_decision")
	s.sendReact(self, actions)
	if !speak {
		s.sendPoke(self, actions)
		if !valid {
			return turnContext{}, false, 180 * time.Second
		}
		return turnContext{}, false, 0
	}
	return turnContext{
		state:        s.Snapshot(),
		fields:       fields,
		profiles:     initialProfiles,
		feedback:     feedback,
		actions:      actions,
		focus:        focus,
		previousLook: previousLook,
		history:      history,
		unread:       unread,
		start:        start,
	}, true, 0
}

func (s *Session) respondTurn(self int64, turn turnContext) {
	state, fields, feedback := turn.state, turn.fields, turn.feedback
	history, unread, start, focus := turn.history, turn.unread, turn.start, turn.focus
	fields["summary"] = prompts.Limit(state.Summary, 1200)
	fields["mood"] = Mood(state, false)

	queries := memory.Queries(unread)
	if summary := strings.TrimSpace(state.Summary); summary != "" {
		queries = append(queries, summary)
	}
	var targetBatch []messages.Message
	if focus >= 0 {
		targetBatch = unread[focus : focus+1]
	} else {
		for i := len(unread) - 1; i >= 0; i-- {
			if unread[i].User != "" && unread[i].Name != s.Role.Name && unread[i].User != messages.GroupBot {
				targetBatch = unread[i : i+1]
				break
			}
		}
	}
	threads, err := memory.OpenThreads(s.DB, s.ID, targetBatch, true, false)
	if err != nil {
		s.Store.Warningf("读取近期事项失败: %v", err)
	}
	userNotes := map[string][]string{}
	var groupNotes []string
	for _, item := range threads.Items {
		line := fmt.Sprintf("[%s|%s] %s", item.Said, item.Kind, item.Content)
		if item.Due != "" {
			line += "（日期 " + item.Due + "）"
		}
		if item.User != "" {
			userNotes[item.User] = append(userNotes[item.User], line)
		} else {
			groupNotes = append(groupNotes, line)
		}
	}
	if len(groupNotes) > 0 {
		base, _ := fields["group_notes"].(string)
		extra := "[近期群内约定]\n" + strings.Join(groupNotes, "\n")
		if strings.TrimSpace(base) != "" {
			fields["group_notes"] = base + "\n\n" + extra
		} else {
			fields["group_notes"] = extra
		}
	}
	// 关系用沉淀后的好感度，上次见面天数保留看群开始时的值。
	previousDays := map[string]*int{}
	for _, p := range turn.profiles {
		previousDays[p.User] = p.Days
	}
	profiles := s.profiles(unread, time.Now())
	for i := range profiles {
		p := &profiles[i]
		p.Days = previousDays[p.User]
		p.Relation = prompts.RelationForModel[relation(*p.Affinity)]
		p.RecentNotes = userNotes[p.User]
		p.User, p.Affinity = "", nil
	}
	fields["related_profiles"] = profiles
	if feedback.Get("need_history").Bool() {
		older, err := storage.History(s.DB, s.ID, history[max(0, start-20)].Time, 20)
		if err != nil {
			s.Store.Warningf("读取聊天历史失败: %v", err)
			return
		}
		var lines []string
		for _, m := range older {
			lines = append(lines, fmt.Sprintf("[%s] %s: %s", m.Time.Format("15:04"), m.Name, m.Render()))
		}
		if len(lines) > 0 {
			fields["recalled_history"] = prompts.Limit(strings.Join(lines, "\n"), 1200)
		}
	}
	if query := strings.TrimSpace(feedback.Get("web_query").Str); query != "" && s.Searcher.Enabled() {
		question := ""
		if focus >= 0 {
			question = strings.TrimSpace(unread[focus].PlainText(messages.ReplyDrop))
		}
		lines, err := s.Searcher.Search(s.ctx, s.ID, query, question)
		if err != nil {
			log.Warn().Err(err).Msg("网页搜索失败")
		} else {
			fields["web_results"] = lines
		}
	}
	args := map[string]string{}
	keys := prompts.ChatFields
	var album map[string]images.Media
	if s.Settings.Image.Model != "" {
		args["photo_guideline"] = prompts.PhotoGuideline
		args["photo_output"] = prompts.PhotoOutput
		args["photo_note"] = "，要发照片时 photo 按第 8b 条填"
		keys = slices.Concat(keys, []string{"album", "photos_last_hour", "photo_ready"})
		s.photoTimes = slices.DeleteFunc(s.photoTimes, func(t time.Time) bool { return time.Since(t) >= time.Hour })
		fields["photos_last_hour"] = len(s.photoTimes)
		fields["photo_ready"] = time.Now().After(s.photoReady)
		fields["album"], album, err = s.Images.Album(s.ctx, state.Preset, queries)
		if err != nil {
			s.Store.Warningf("读取相册失败: %v", err)
		}
	}
	status, err := s.statusFields(fields, state.Preset, turn.previousLook)
	if err != nil {
		if !errors.Is(err, errAway) && s.ctx.Err() == nil {
			s.Store.Warningf("刷新人设失败: %v", err)
		}
		return
	}
	fields["diary"] = status.ChatDiary(threads.Since)
	fields["weather"] = s.Timeline.Weather(s.ctx, status.Current())
	if feed := status.RecentFeed(); len(feed) > 0 && len(queries) > 0 {
		e := s.Settings.Rerank
		ranks, err := memory.Rerank(s.ctx, s.Store, s.HTTP, e.Endpoint, queries[0], feed, "", e.Threshold)
		if err != nil {
			log.Warn().Err(err).Msg("动态重排失败")
		}
		selected := []string{}
		for _, rank := range ranks[:min(2, len(ranks))] {
			selected = append(selected, feed[rank.Index])
		}
		fields["feed"] = selected
	}
	// Feedback、搜索和相册请求期间，消息可能已撤回或补齐图片。保持原下标和本轮边界。
	inputs := s.chatMessages(fields, history[:start], unread, focus)
	if jargons, err := s.index.MatchJargon(history[:start], unread); err != nil {
		s.Store.Warningf("黑话匹配失败: %v", err)
	} else {
		fields["jargon"] = jargons
	}
	prompt, err := prompts.Dynamic(prompts.Chat, keys, fields, args)
	if err != nil {
		s.Store.Warningf("生成聊天提示失败: %v", err)
		return
	}
	answer, err := s.Chat.Generate(s.ctx, s.ID, prompts.ChatSystemPrompt, prompt, inputs...)
	if err != nil {
		log.Error().Err(err).Msg("生成聊天回复失败")
	}
	if s.ctx.Err() != nil {
		return
	}
	s.sendPoke(self, turn.actions)
	if err != nil || !answer.Get("reply").IsArray() || s.ctx.Err() != nil {
		return
	}
	replies := parseReplies(answer.Get("reply").Array(), album, true)
	if len(replies) == 0 {
		return
	}
	s.partners = map[string]bool{}
	if statusUpdate := answer.Get("status"); statusUpdate.IsObject() {
		if err := s.Timeline.Apply(s.ctx, state.Preset, status, statusUpdate, "chat"); err != nil {
			s.Store.Warningf("更新时间线失败: %v", err)
		}
	}
	for i, m := range unread {
		if focus >= 0 && i != focus {
			continue
		}
		if m.User != "" && m.Name != s.Role.Name && m.User != messages.GroupBot {
			s.partners[m.User] = true
		}
	}
	if delay := time.Until(state.Spoke.Add(16 * time.Second)); delay > 0 {
		select {
		case <-s.ctx.Done():
			return
		case <-time.After(delay):
		}
	}
	s.dispatch(self, replies, history, unread, album)
}

type reply struct {
	content, target             string
	tag, want                   string
	photoRef, kind, description string
}

func parseReplies(items []gjson.Result, album map[string]images.Media, allowPhoto bool) []reply {
	var replies []reply
	for _, item := range items {
		if !item.IsObject() {
			continue
		}
		r := reply{}
		if content := item.Get("content"); content.Exists() && content.Type != gjson.Null {
			if content.Type != gjson.String {
				log.Warn().Str("raw", content.Raw).Msg("回复 content 字段不是字符串，已忽略")
			} else {
				r.content = strings.TrimSpace(content.Str)
			}
		}
		rawTarget := item.Get("target_id")
		if rawTarget.Type == gjson.Number && rawTarget.Int() != 0 && rawTarget.Float() == float64(rawTarget.Int()) {
			r.target = strconv.FormatInt(rawTarget.Int(), 10)
		} else if target := strings.TrimSpace(rawTarget.Str); target != "" {
			id, err := strconv.ParseInt(target, 10, 64)
			if err != nil {
				log.Warn().Err(err).Str("target", target).Msg("解析引用消息 ID 失败")
			} else if id != 0 {
				r.target = strconv.FormatInt(id, 10)
			}
		}
		tag := strings.TrimSpace(item.Get("sticker.tag").Str)
		if prompts.StickerTag(tag) {
			r.tag = tag
			r.want = strings.TrimSpace(item.Get("sticker.want").Str)
		}
		if photo := item.Get("photo"); allowPhoto && photo.IsObject() {
			ref := strings.TrimSpace(photo.Get("ref").Str)
			kind := strings.TrimSpace(photo.Get("kind").Str)
			description := strings.TrimSpace(photo.Get("describe").Str)
			if ref != "" {
				if _, ok := album[ref]; ok {
					r.photoRef = ref
				}
			} else if (kind == "selfie" || kind == "scene") && description != "" {
				r.kind, r.description = kind, description
			}
		}
		if r.content != "" || r.tag != "" || r.photoRef != "" || r.kind != "" {
			replies = append(replies, r)
		}
	}
	return replies
}

func (s *Session) photoProblem(err error) {
	if s.ctx.Err() != nil {
		return
	}
	note := messages.PhotoFailedNote
	switch {
	case errors.Is(err, images.Blocked):
		note = messages.PhotoBlockedNote
	case !errors.Is(err, images.MissingPortrait):
		s.photoReady = time.Now().Add(10 * time.Minute)
	}
	if err := s.RecordAction(messages.Message{Name: s.Role.Name, Kind: messages.KindNotice, Parts: messages.ActionParts(note), Time: time.Now()}); err != nil {
		s.Store.Warningf("保存照片提示失败: %v", err)
	}
}

func (s *Session) preparePhoto(item reply, album map[string]images.Media) (images.Media, error) {
	if item.photoRef != "" {
		return s.Images.OldPhoto(s.ctx, s.Snapshot().Preset, album[item.photoRef])
	}
	photo, err := s.Images.Photo(s.ctx, s.ID, s.Role, item.kind, item.description)
	if err != nil {
		s.photoProblem(err)
	}
	return photo, err
}

// dispatch 按顺序发送回复，每条之间模拟打字停顿；发送失败或会话结束时回收未发出的媒体。
// 至少成功发出一条消息时返回 true。
func (s *Session) dispatch(self int64, replies []reply, history, unread []messages.Message, album map[string]images.Media) bool {
	type part struct {
		text  string
		media images.Media
	}
	sent := false
	photoUsed, stickerUsed := false, false
	for i, item := range replies {
		if !s.canSend() {
			return sent
		}
		var outgoing []part
		if item.content != "" {
			outgoing = append(outgoing, part{text: item.content})
		}
		if item.kind != "" || item.photoRef != "" {
			if s.Settings.Image.Model == "" || photoUsed || time.Now().Before(s.photoReady) {
				continue
			}
			photoUsed = true
			photo, err := s.preparePhoto(item, album)
			if err != nil {
				s.Store.Warningf("照片准备失败: %v", err)
				continue
			}
			outgoing = append(outgoing, part{media: photo})
		}
		if item.tag != "" && !stickerUsed {
			stickerUsed = true
			sticker, err := s.Images.Sticker(s.ctx, item.tag, item.want)
			if err != nil {
				s.Store.Warningf("检索表情包失败: %v", err)
			} else if len(sticker.Data) > 0 {
				outgoing = append(outgoing, part{media: sticker})
			}
		}
		target := item.target
		hasTarget := func(m messages.Message) bool { return m.PlatformID() == target }
		if target != "" && !slices.ContainsFunc(history, hasTarget) && !slices.ContainsFunc(unread, hasTarget) {
			target = ""
		}
		for j, p := range outgoing {
			attempted, ok, err := s.sendOne(self, p.text, target, p.media)
			if err != nil {
				s.Store.Warningf("发送消息失败: %v", err)
			}
			if ok {
				sent = true
			}
			if !attempted {
				for _, left := range outgoing[j:] {
					s.Images.Discard(left.media)
				}
				return sent
			}
			target = ""
			text := p.text
			if text == "" {
				text = mediaText(p.media)
			}
			if (j+1 < len(outgoing) || i+1 < len(replies)) && !s.pause(text) {
				for _, left := range outgoing[j+1:] {
					s.Images.Discard(left.media)
				}
				return sent
			}
		}
	}
	return sent
}

func (s *Session) pause(text string) bool {
	delay := min(5*time.Second, time.Second+time.Duration(utf8.RuneCountInString(text))*100*time.Millisecond)
	select {
	case <-s.ctx.Done():
		return false
	case <-time.After(delay):
		return true
	}
}

func mediaText(media images.Media) string {
	label := "图片"
	if media.Kind == "sticker" {
		label = "表情包"
	}
	return "[" + label + ": " + media.Caption + "]"
}

func (s *Session) canSend() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.ctx.Err() == nil && !s.mutedUntil.After(time.Now())
}

func (s *Session) sendOne(self int64, content, target string, media images.Media) (attempted, sent bool, err error) {
	s.sending.Lock()
	defer s.sending.Unlock()
	if !s.canSend() {
		return false, false, errors.New("会话结束或禁言期间取消发送")
	}
	id, err := s.Send(s.ctx, self, s.ID, content, target, media)
	if err != nil {
		if len(media.Data) > 0 && media.Kind != "sticker" {
			s.Images.Discard(media)
			s.photoProblem(err)
		}
		return true, false, err
	}
	var parts []messages.Part
	if content != "" {
		parts = append(parts, messages.Part{Type: messages.PartText, Text: content})
	}
	if len(media.Data) > 0 {
		partType := messages.PartImage
		if media.Kind == "sticker" {
			partType = messages.PartSticker
		} else {
			s.photoTimes = append(s.photoTimes, time.Now())
		}
		parts = append(parts, messages.Part{Type: partType, Text: media.Caption, Digest: media.Digest})
		if err := s.Images.Sent(s.ctx, s.ID, s.Snapshot().Preset, media); err != nil {
			s.Store.Warningf("登记媒体失败: %v", err)
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.state.Spoke = time.Now()
	m := messages.Message{
		ID:      id,
		Name:    s.Role.Name,
		User:    strconv.FormatInt(self, 10),
		Kind:    messages.KindMessage,
		ReplyID: target,
		Parts:   parts,
		Time:    s.state.Spoke,
	}
	if err := s.remember(m); err != nil {
		return true, true, err
	}
	_, err = s.DB.Exec(`UPDATE nyabot_sessions SET last_speak_time=? WHERE id=?`, storage.Stamp(m.Time), s.ID)
	return true, true, err
}
