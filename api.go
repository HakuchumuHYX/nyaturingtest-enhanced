package nyaturingtest

import (
	"cmp"
	"crypto/subtle"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/rs/zerolog/log"
	zero "github.com/wdvxdr1123/ZeroBot"

	"autochat/plugins/nyaturingtest/chat"
	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/persona"
	"autochat/plugins/nyaturingtest/storage"
)

type apiError struct {
	status int
	detail string
}

func (e apiError) Error() string { return e.detail }

func (p *Plugin) serve() error {
	if p.Settings.ConsoleToken == "" {
		return nil
	}
	listener, err := net.Listen("tcp", p.Settings.ConsoleListen)
	if err != nil {
		return err
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /nyaturingtest/api/overview", p.handleAPI(p.apiOverview))
	mux.HandleFunc("GET /nyaturingtest/api/activity", p.handleAPI(p.apiActivity))
	mux.HandleFunc("GET /nyaturingtest/api/groups/{id}", p.handleAPI(p.apiGroupDetail))
	mux.HandleFunc("GET /nyaturingtest/api/groups/{id}/tokens", p.handleAPI(p.apiGroupTokens))
	mux.HandleFunc("GET /nyaturingtest/api/digest", p.handleAPI(p.apiDigest))
	p.api = &http.Server{Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	go func() {
		if err := p.api.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Error().Err(err).Msg("WebConsole API 服务异常")
		}
	}()
	return nil
}

func (p *Plugin) handleAPI(fn func(*http.Request) (any, error)) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		var data any
		status := http.StatusOK
		if subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+p.Settings.ConsoleToken)) != 1 {
			status = http.StatusUnauthorized
			data = map[string]string{"detail": "Unauthorized"}
		} else {
			var err error
			data, err = fn(r)
			if err != nil {
				var ae apiError
				if errors.As(err, &ae) {
					status = ae.status
					data = map[string]string{"detail": ae.detail}
				} else {
					p.Store.Warningf("控制台查询失败: %v", err)
					status = http.StatusInternalServerError
					data = map[string]string{"detail": "查询失败"}
				}
			}
		}
		w.WriteHeader(status)
		if err := json.NewEncoder(w).Encode(data); err != nil {
			log.Error().Err(err).Msg("写入 API 响应失败")
		}
	}
}

func parseGroupID(r *http.Request) (string, error) {
	id := r.PathValue("id")
	number, err := strconv.ParseInt(id, 10, 64)
	if err != nil {
		return "", apiError{status: http.StatusBadRequest, detail: "群号必须是数字"}
	}
	return strconv.FormatInt(number, 10), nil
}

func (p *Plugin) sortedSessions() []*chat.Session {
	p.mu.RLock()
	groups := make([]*chat.Session, 0, len(p.sessions))
	for _, s := range p.sessions {
		groups = append(groups, s)
	}
	p.mu.RUnlock()
	slices.SortFunc(groups, func(a, b *chat.Session) int { return cmp.Compare(a.ID, b.ID) })
	return groups
}

func (p *Plugin) groupNames(refresh bool) map[string]string {
	p.namesMu.Lock()
	cached := p.names
	if !refresh || time.Since(p.namesAt) < 10*time.Minute {
		p.namesMu.Unlock()
		return cached
	}
	self := onlineBot()
	p.namesMu.Unlock()
	if self == 0 {
		return cached
	}
	data, err := p.Action(p.ctx, self, "get_group_list", nil)
	if err != nil {
		p.Store.Warningf("拉取群名失败: %v", err)
		return cached
	}
	names := make(map[string]string, len(data.Array()))
	for _, g := range data.Array() {
		names[g.Get("group_id").String()] = g.Get("group_name").Str
	}
	p.namesMu.Lock()
	p.names = names
	p.namesAt = time.Now()
	p.namesMu.Unlock()
	return names
}

func optionalName(names map[string]string, id string) *string {
	if name, ok := names[id]; ok {
		return &name
	}
	return nil
}

type tokenModel struct {
	Model      string `json:"model"`
	Prompt     int64  `json:"prompt"`
	Completion int64  `json:"completion"`
	Reasoning  int64  `json:"reasoning"`
	Requests   int64  `json:"requests"`
}

type tokenResponse struct {
	Hours  int           `json:"hours"`
	Models []*tokenModel `json:"models"`
}

func (p *Plugin) apiGroupTokens(r *http.Request) (any, error) {
	id, err := parseGroupID(r)
	if err != nil {
		return nil, err
	}
	query := r.URL.Query()
	hours := 24
	if query.Has("hours") {
		arg := query.Get("hours")
		hours, err = strconv.Atoi(arg)
		if err != nil {
			return nil, apiError{status: http.StatusBadRequest, detail: "hours 必须是数字"}
		}
	}
	if hours != 24 && hours != 168 && hours != 720 {
		return nil, apiError{status: http.StatusBadRequest, detail: "hours 只能是 (24, 168, 720)"}
	}
	models, err := p.tokenModels(id, time.Now().Add(-time.Duration(hours)*time.Hour))
	if err != nil {
		return nil, err
	}
	return tokenResponse{Hours: hours, Models: models}, nil
}

func (p *Plugin) tokenModels(group string, since time.Time) ([]*tokenModel, error) {
	rows, err := p.DB.Query(`SELECT model_name,sum(prompt_tokens),sum(completion_tokens),sum(reasoning_tokens),count(*)
		FROM nyabot_token_usage WHERE session_id=? AND timestamp>=? GROUP BY model_name`, group, storage.Stamp(since))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	names := p.modelNames()
	merged := map[string]*tokenModel{}
	result := []*tokenModel{}
	for rows.Next() {
		var row tokenModel
		if err := rows.Scan(&row.Model, &row.Prompt, &row.Completion, &row.Reasoning, &row.Requests); err != nil {
			return nil, err
		}
		key := modelKey(row.Model)
		item := merged[key]
		if item == nil {
			item = &tokenModel{Model: cmp.Or(names[key], row.Model)}
			merged[key] = item
			result = append(result, item)
		}
		item.Prompt += row.Prompt
		item.Completion += row.Completion
		item.Reasoning += row.Reasoning
		item.Requests += row.Requests
	}
	slices.SortStableFunc(result, func(a, b *tokenModel) int { return cmp.Compare(b.Prompt+b.Completion, a.Prompt+a.Completion) })
	return result, rows.Err()
}

type digestLife struct {
	Preset  string `json:"preset"`
	Changes string `json:"changes"`
}

type digestGroup struct {
	SessionID string `json:"session_id"`
	Changes   string `json:"changes"`
}

type digestEntry struct {
	Preset string  `json:"preset"`
	Text   *string `json:"text"`
}

type digestJournal struct {
	SessionID string  `json:"session_id"`
	Text      *string `json:"text"`
}

type digestResponse struct {
	Life     []digestLife    `json:"life"`
	Groups   []digestGroup   `json:"groups"`
	Diary    []digestEntry   `json:"diary"`
	Journals []digestJournal `json:"journals"`
}

func (p *Plugin) apiDigest(r *http.Request) (any, error) {
	query := r.URL.Query()
	if !query.Has("day") {
		return nil, apiError{status: http.StatusBadRequest, detail: "缺少 day 参数"}
	}
	day := query.Get("day")
	if parsed, err := time.Parse(time.DateOnly, day); err != nil || parsed.Year() == 0 {
		return nil, apiError{status: http.StatusBadRequest, detail: "day 必须是 YYYY-MM-DD 格式"}
	}
	out := digestResponse{
		Life:     []digestLife{},
		Groups:   []digestGroup{},
		Diary:    []digestEntry{},
		Journals: []digestJournal{},
	}
	if err := p.queryDigestRows(`SELECT preset,changes FROM nyabot_persona_history WHERE scope='life' AND date=? ORDER BY id`, day, func(rows *sql.Rows) error {
		var row digestLife
		if err := rows.Scan(&row.Preset, &row.Changes); err != nil {
			return err
		}
		out.Life = append(out.Life, row)
		return nil
	}); err != nil {
		return nil, err
	}
	if err := p.queryDigestRows(`SELECT session_id,changes FROM nyabot_persona_history WHERE scope='group' AND date=? ORDER BY id`, day, func(rows *sql.Rows) error {
		var row digestGroup
		if err := rows.Scan(&row.SessionID, &row.Changes); err != nil {
			return err
		}
		out.Groups = append(out.Groups, row)
		return nil
	}); err != nil {
		return nil, err
	}
	if err := p.queryDigestRows(`SELECT preset,json_extract(value,'$.text') FROM nyabot_persona_status,json_each(diary) WHERE json_extract(value,'$.day')=?`, day, func(rows *sql.Rows) error {
		var row digestEntry
		if err := rows.Scan(&row.Preset, &row.Text); err != nil {
			return err
		}
		out.Diary = append(out.Diary, row)
		return nil
	}); err != nil {
		return nil, err
	}
	if err := p.queryDigestRows(`SELECT session_id,json_extract(value,'$.text') FROM nyabot_persona_group,json_each(journal) WHERE json_extract(value,'$.day')=?`, day, func(rows *sql.Rows) error {
		var row digestJournal
		if err := rows.Scan(&row.SessionID, &row.Text); err != nil {
			return err
		}
		out.Journals = append(out.Journals, row)
		return nil
	}); err != nil {
		return nil, err
	}
	return out, nil
}

func (p *Plugin) queryDigestRows(stmt string, day string, scan func(*sql.Rows) error) error {
	rows, err := p.DB.Query(stmt, day)
	if err != nil {
		return err
	}
	defer rows.Close()
	for rows.Next() {
		if err := scan(rows); err != nil {
			return err
		}
	}
	return rows.Err()
}

type nightSpan struct {
	SleepMs *int64 `json:"sleep_ms"`
	WakeMs  *int64 `json:"wake_ms"`
}

func personaNights(status persona.Status) []nightSpan {
	nights := []nightSpan{}
	for _, night := range status.Nights.Array() {
		nights = append(nights, nightSpan{
			SleepMs: isoMillis(night.Get("sleep").Str),
			WakeMs:  isoMillis(night.Get("wake").Str),
		})
	}
	return nights
}

func statusUntilMs(status persona.Status) *int64 {
	if status.Until.IsZero() {
		return nil
	}
	ms := status.Until.UnixMilli()
	return &ms
}

type overviewPersonaActive struct {
	Doing     string     `json:"doing"`
	Sleep     bool       `json:"sleep"`
	Source    string     `json:"source"`
	SinceMs   *int64     `json:"since_ms"`
	UntilMs   *int64     `json:"until_ms"`
	Calls     int        `json:"calls"`
	LastNight *nightSpan `json:"last_night"`
}

type overviewPersona struct {
	Name   string `json:"name"`
	Preset string `json:"preset"`
	Mode   any    `json:"mode"`
	*overviewPersonaActive
}

type overviewResponse struct {
	Groups      []chat.Overview   `json:"groups"`
	Personas    []overviewPersona `json:"personas"`
	NowMs       int64             `json:"now_ms"`
	Bots        []string          `json:"bots"`
	StartedAtMs int64             `json:"started_at_ms"`
	LLM         []clients.Status  `json:"llm"`
}

func (p *Plugin) apiOverview(_ *http.Request) (any, error) {
	now := time.Now()
	groups := p.sortedSessions()
	cards := make([]chat.Overview, 0, len(groups))
	roles := []overviewPersona{}
	seen := map[string]bool{}
	for _, group := range groups {
		state := group.Snapshot()
		cards = append(cards, group.Overview())
		if group.Role.Name == "" || seen[state.Preset] {
			continue
		}
		seen[state.Preset] = true
		status, err := persona.Load(p.DB, state.Preset)
		if err != nil {
			return nil, err
		}
		nights := personaNights(status)
		current := status.Current()
		role := overviewPersona{
			Name:   group.Role.Name,
			Preset: state.Preset,
			Mode:   current.Get("mode").Value(),
		}
		if current.Exists() {
			var lastNight *nightSpan
			if len(nights) > 0 {
				night := nights[len(nights)-1]
				lastNight = &night
			}
			role.overviewPersonaActive = &overviewPersonaActive{
				Doing:     current.Get("doing").Str,
				Sleep:     current.Get("sleep").Bool(),
				Source:    current.Get("source").Str,
				SinceMs:   isoMillis(current.Get("start").Str),
				UntilMs:   statusUntilMs(status),
				Calls:     p.Timeline.CallCount(state.Preset),
				LastNight: lastNight,
			}
		}
		roles = append(roles, role)
	}
	slices.SortFunc(roles, func(a, b overviewPersona) int { return cmp.Compare(a.Preset, b.Preset) })
	bots := []string{}
	zero.RangeBot(func(id int64, _ *zero.Ctx) bool { bots = append(bots, fmt.Sprint(id)); return true })
	slices.Sort(bots)
	return overviewResponse{
		Groups:      cards,
		Personas:    roles,
		NowMs:       now.UnixMilli(),
		Bots:        bots,
		StartedAtMs: p.started.UnixMilli(),
		LLM:         []clients.Status{p.Chat.Status(), p.Feedback.Status(), p.Background.Status()},
	}, nil
}

type activityGroup struct {
	ID       string  `json:"id"`
	Name     *string `json:"name"`
	Buckets  [48]int `json:"buckets"`
	Messages int     `json:"messages"`
	Speaks   []int64 `json:"speaks"`
}

type personaLife struct {
	Text         string          `json:"text"`
	LastDigest   *string         `json:"last_digest"`
	PendingFacts json.RawMessage `json:"pending_facts"`
}

type timelineSegment struct {
	StartMs *int64 `json:"start_ms"`
	EndMs   *int64 `json:"end_ms"`
	Mode    string `json:"mode"`
	Doing   string `json:"doing"`
	Sleep   bool   `json:"sleep"`
	Source  string `json:"source"`
}

type diaryMeta struct {
	DiaryUntil *string `json:"diary_until"`
}

type activityPersona struct {
	Name     string            `json:"name"`
	Preset   string            `json:"preset"`
	Life     personaLife       `json:"life"`
	Timeline []timelineSegment `json:"timeline"`
	Diary    []any             `json:"diary"`
	Nights   []nightSpan       `json:"nights"`
	*diaryMeta
}

type activityToken struct {
	SessionID string `json:"session_id"`
	Total     int64  `json:"total"`
	Requests  int64  `json:"requests"`
}

type activityResponse struct {
	Groups     []activityGroup   `json:"groups"`
	Personas   []activityPersona `json:"personas"`
	NowMs      int64             `json:"now_ms"`
	DayStartMs int64             `json:"day_start_ms"`
	Tokens     []activityToken   `json:"tokens"`
}

func (p *Plugin) apiActivity(_ *http.Request) (any, error) {
	now := time.Now()
	day := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.Local)
	groups := p.sortedSessions()
	names := p.groupNames(true)
	cards := make([]activityGroup, 0, len(groups))
	roles := []activityPersona{}
	seen := map[string]bool{}
	for _, group := range groups {
		state := group.Snapshot()
		card, err := p.groupActivity(group, optionalName(names, group.ID), day)
		if err != nil {
			return nil, err
		}
		cards = append(cards, card)
		if group.Role.Name == "" || seen[state.Preset] {
			continue
		}
		seen[state.Preset] = true
		role, err := p.personaActivity(group.Role.Name, state.Preset)
		if err != nil {
			return nil, err
		}
		roles = append(roles, role)
	}
	slices.SortFunc(roles, func(a, b activityPersona) int { return cmp.Compare(a.Preset, b.Preset) })
	tokens, err := p.recentActivityTokens(now.Add(-24 * time.Hour))
	if err != nil {
		return nil, err
	}
	return activityResponse{
		Groups:     cards,
		Personas:   roles,
		NowMs:      now.UnixMilli(),
		DayStartMs: day.UnixMilli(),
		Tokens:     tokens,
	}, nil
}

func (p *Plugin) groupActivity(group *chat.Session, name *string, day time.Time) (activityGroup, error) {
	item := activityGroup{ID: group.ID, Name: name, Speaks: []int64{}}
	since := storage.Stamp(day)
	rows, err := p.DB.Query(`SELECT CAST(substr(time,12,2) AS INT)*2+CAST(substr(time,15,2) AS INT)/30,
		count(*) FROM nyabot_global_messages WHERE session_id=? AND time>=? GROUP BY 1`, group.ID, since)
	if err != nil {
		return item, err
	}
	for rows.Next() {
		var bucket int64
		var count int
		if err := rows.Scan(&bucket, &count); err != nil {
			rows.Close()
			return item, err
		}
		if bucket < 0 || bucket >= int64(len(item.Buckets)) {
			continue
		}
		item.Buckets[bucket] = count
		item.Messages += count
	}
	err = rows.Err()
	rows.Close()
	if err != nil {
		return item, err
	}
	spokeRows, err := p.DB.Query(`SELECT cast(m.time AS text) FROM nyabot_global_messages m
		WHERE m.session_id=? AND m.user_name=? AND m.user_name<>'' AND m.time>=? AND m.kind='message' ORDER BY m.time`,
		group.ID, group.Role.Name, since)
	if err != nil {
		return item, err
	}
	defer spokeRows.Close()
	for spokeRows.Next() {
		var stamp string
		if err := spokeRows.Scan(&stamp); err != nil {
			return item, err
		}
		t, err := storage.ParseTime(stamp)
		if err != nil {
			return item, err
		}
		item.Speaks = append(item.Speaks, t.UnixMilli())
	}
	return item, spokeRows.Err()
}

func (p *Plugin) personaActivity(name, preset string) (activityPersona, error) {
	status, err := persona.Load(p.DB, preset)
	if err != nil {
		return activityPersona{}, err
	}
	life := personaLife{Text: "", LastDigest: nil, PendingFacts: json.RawMessage("[]")}
	var rawLife, pendingFacts string
	err = p.DB.QueryRow(`SELECT text,cast(last_digest AS text),pending_facts FROM nyabot_persona_life WHERE preset=?`, preset).
		Scan(&rawLife, &life.LastDigest, &pendingFacts)
	if err == nil {
		parsedLife, parseErr := storage.ParsePersonaLife(rawLife)
		if parseErr != nil {
			return activityPersona{}, parseErr
		}
		life.Text = parsedLife.Render()
		life.PendingFacts = json.RawMessage(pendingFacts)
	} else if err != sql.ErrNoRows {
		return activityPersona{}, err
	}
	until := statusUntilMs(status)
	segments := status.Timeline.Array()
	timeline := make([]timelineSegment, 0, len(segments))
	for i, seg := range segments {
		end := until
		if i+1 < len(segments) {
			end = isoMillis(segments[i+1].Get("start").Str)
		}
		timeline = append(timeline, timelineSegment{
			StartMs: isoMillis(seg.Get("start").Str),
			EndMs:   end,
			Mode:    seg.Get("mode").Str,
			Doing:   seg.Get("doing").Str,
			Sleep:   seg.Get("sleep").Bool(),
			Source:  seg.Get("source").Str,
		})
	}
	diary := status.Diary.Array()
	entries := []any{}
	for _, row := range diary[max(0, len(diary)-7):] {
		entries = append(entries, row.Value())
	}
	role := activityPersona{
		Name:     name,
		Preset:   preset,
		Life:     life,
		Timeline: timeline,
		Diary:    entries,
		Nights:   personaNights(status),
	}
	if status.Timeline.Exists() {
		var diaryUntil *string
		if status.DiaryUntil != "" {
			u := status.DiaryUntil
			diaryUntil = &u
		}
		role.diaryMeta = &diaryMeta{DiaryUntil: diaryUntil}
	}
	return role, nil
}

func (p *Plugin) recentActivityTokens(since time.Time) ([]activityToken, error) {
	rows, err := p.DB.Query(`SELECT session_id,sum(prompt_tokens+completion_tokens),count(*)
		FROM nyabot_token_usage WHERE timestamp>=? GROUP BY session_id`, storage.Stamp(since))
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	tokens := []activityToken{}
	for rows.Next() {
		var row activityToken
		if err := rows.Scan(&row.SessionID, &row.Total, &row.Requests); err != nil {
			return nil, err
		}
		tokens = append(tokens, row)
	}
	return tokens, rows.Err()
}

func (p *Plugin) apiGroupDetail(r *http.Request) (any, error) {
	id, err := parseGroupID(r)
	if err != nil {
		return nil, err
	}
	p.mu.RLock()
	s := p.sessions[id]
	p.mu.RUnlock()
	if s == nil {
		return nil, apiError{status: http.StatusNotFound, detail: "这个群没有启用 autochat"}
	}
	return p.detail(s)
}

func isoMillis(stamp string) *int64 {
	if stamp == "" {
		return nil
	}
	t, err := storage.ParseTime(strings.Replace(stamp, "T", " ", 1))
	if err != nil {
		log.Warn().Err(err).Msg("解析时间失败")
		return nil
	}
	ms := t.UnixMilli()
	return &ms
}

type detailMessage struct {
	TimeMs   int64  `json:"time_ms"`
	UserName string `json:"user_name"`
	Content  string `json:"content"`
	Self     bool   `json:"self"`
}

type detailThread struct {
	Kind       string `json:"kind"`
	Who        string `json:"who"`
	Content    string `json:"content"`
	Due        *int64 `json:"due"`
	AskFromMs  *int64 `json:"ask_from_ms"`
	ForgetAtMs *int64 `json:"forget_at_ms"`
}

type detailAffinity struct {
	UserID       string  `json:"user_id"`
	Affinity     float64 `json:"affinity"`
	Interactions int64   `json:"interactions"`
	Name         string  `json:"name"`
	LastMs       *int64  `json:"last_ms"`
}

type groupDetail struct {
	ID              string              `json:"id"`
	GroupName       *string             `json:"group_name"`
	Summary         string              `json:"summary"`
	Messages        []detailMessage     `json:"messages"`
	Threads         []detailThread      `json:"threads"`
	Jargons         []memory.JargonItem `json:"jargons"`
	Affinity        []detailAffinity    `json:"affinity"`
	PersonaGroup    string              `json:"persona_group"`
	Journal         json.RawMessage     `json:"journal"`
	Notes           string              `json:"notes"`
	DigestedUntil   *string             `json:"digested_until"`
	NotesUntilMs    *int64              `json:"notes_until_ms"`
	EpisodesUntilMs *int64              `json:"episodes_until_ms"`
}

func (p *Plugin) detail(s *chat.Session) (groupDetail, error) {
	state := s.Snapshot()
	now := time.Now()
	batch := s.RecentMessages()
	list := make([]detailMessage, 0, len(batch))
	for _, m := range batch {
		list = append(list, detailMessage{TimeMs: m.Time.UnixMilli(), UserName: m.Name, Content: m.Render(), Self: m.Name == s.Role.Name})
	}
	affinity, err := p.affinityTop(s.ID, now)
	if err != nil {
		return groupDetail{}, err
	}
	threadRows, err := p.DB.Query(`SELECT kind,user_name,content,due,cast(ask_from AS text),
		cast(forget_at AS text) FROM nyabot_threads WHERE session_id=? AND forget_at>? ORDER BY ask_from,id`, s.ID, storage.Stamp(now))
	if err != nil {
		return groupDetail{}, err
	}
	threads := []detailThread{}
	for threadRows.Next() {
		var row detailThread
		var kind, askFrom, forgetAt string
		if err := threadRows.Scan(&kind, &row.Who, &row.Content, &row.Due, &askFrom, &forgetAt); err != nil {
			threadRows.Close()
			return groupDetail{}, err
		}
		row.Kind = memory.Kinds[kind]
		row.AskFromMs = isoMillis(askFrom)
		row.ForgetAtMs = isoMillis(forgetAt)
		threads = append(threads, row)
	}
	err = threadRows.Err()
	threadRows.Close()
	if err != nil {
		return groupDetail{}, err
	}
	jargons, err := memory.ListJargons(p.DB, s.ID)
	if err != nil {
		return groupDetail{}, err
	}
	var journal, notes, episodes string
	var until *string
	err = p.DB.QueryRow(`SELECT coalesce(g.journal,'[]'),nullif(cast(g.digested_until as text),''),
		coalesce(s.notes_summarized_until,''),coalesce(s.episodes_until,'') FROM nyabot_sessions s
		LEFT JOIN nyabot_persona_group g ON g.session_id=s.id AND g.preset=s.preset WHERE s.id=?`, s.ID).
		Scan(&journal, &until, &notes, &episodes)
	if err != nil {
		return groupDetail{}, err
	}
	return groupDetail{
		ID:              s.ID,
		GroupName:       optionalName(p.groupNames(false), s.ID),
		Summary:         state.Summary,
		Messages:        list,
		Threads:         threads,
		Jargons:         jargons,
		Affinity:        affinity,
		PersonaGroup:    state.Layer.Render(),
		Journal:         json.RawMessage(journal),
		Notes:           state.Notes.Render(),
		DigestedUntil:   until,
		NotesUntilMs:    isoMillis(notes),
		EpisodesUntilMs: isoMillis(episodes),
	}, nil
}

func (p *Plugin) affinityTop(group string, now time.Time) ([]detailAffinity, error) {
	rows, err := p.DB.Query(`SELECT user_id, affinity, cast(affinity_updated_at AS text),
		interaction_count, cast(last_interaction_at AS text)
		FROM nyabot_user_profiles WHERE session_id=? ORDER BY id`, group)
	if err != nil {
		return nil, err
	}
	type profileEntry struct {
		detailAffinity
		last sql.NullString
	}
	profiles := []profileEntry{}
	for rows.Next() {
		var entry profileEntry
		var updated string
		if err := rows.Scan(&entry.UserID, &entry.Affinity, &updated, &entry.Interactions, &entry.last); err != nil {
			rows.Close()
			return nil, err
		}
		t, err := storage.ParseTime(updated)
		if err != nil {
			rows.Close()
			return nil, err
		}
		entry.Affinity = chat.SettledAffinity(entry.Affinity, t, now)
		profiles = append(profiles, entry)
	}
	err = rows.Err()
	rows.Close()
	if err != nil {
		return nil, err
	}
	slices.SortStableFunc(profiles, func(a, b profileEntry) int { return cmp.Compare(b.Affinity, a.Affinity) })
	profiles = profiles[:min(5, len(profiles))]
	result := make([]detailAffinity, 0, len(profiles))
	for _, entry := range profiles {
		var name string
		err := p.DB.QueryRow(`SELECT user_name FROM nyabot_global_messages WHERE session_id=? AND user_id=? ORDER BY time DESC,id DESC LIMIT 1`, group, entry.UserID).Scan(&name)
		if err != nil && err != sql.ErrNoRows {
			return nil, err
		}
		entry.Name = cmp.Or(name, entry.UserID)
		affinity := math.RoundToEven(entry.Affinity)
		if affinity == 0 {
			affinity = 0
		}
		entry.Affinity = affinity
		if entry.last.Valid {
			entry.LastMs = isoMillis(entry.last.String)
		}
		result = append(result, entry.detailAffinity)
	}
	return result, nil
}
