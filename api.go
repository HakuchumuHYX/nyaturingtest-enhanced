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
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/persona"
	"autochat/plugins/nyaturingtest/storage"
)

func (p *Plugin) serve() error {
	if p.Settings.ConsoleToken == "" {
		return nil
	}
	listener, err := net.Listen("tcp", p.Settings.ConsoleListen)
	if err != nil {
		return err
	}
	mux := http.NewServeMux()
	for _, path := range []string{"overview", "activity", "groups/{id}", "groups/{id}/tokens", "digest"} {
		mux.HandleFunc("GET /nyaturingtest/api/"+path, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			var data any
			var err error
			status := http.StatusUnauthorized
			if subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+p.Settings.ConsoleToken)) != 1 {
				data = map[string]string{"detail": "Unauthorized"}
			} else {
				data, status, err = p.view(path, r)
				if err != nil {
					p.Store.Warningf("控制台查询失败: %v", err)
					status = 500
					data = map[string]string{"detail": "查询失败"}
				}
			}
			w.WriteHeader(status)
			if err := json.NewEncoder(w).Encode(data); err != nil {
				log.Error().Err(err).Msg("写入 API 响应失败")
			}
		})
	}
	p.api = &http.Server{Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	go func() {
		if err := p.api.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Error().Err(err).Msg("WebConsole API 服务异常")
		}
	}()
	return nil
}

func (p *Plugin) records(query string, args ...any) ([]map[string]any, error) {
	rows, err := p.DB.Query(query, args...)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	columns, err := rows.Columns()
	if err != nil {
		return nil, err
	}
	values := make([]any, len(columns))
	ptrs := make([]any, len(columns))
	for i := range values {
		ptrs[i] = &values[i]
	}
	result := []map[string]any{}
	for rows.Next() {
		if err := rows.Scan(ptrs...); err != nil {
			return nil, err
		}
		item := map[string]any{}
		for i, k := range columns {
			item[k] = values[i]
		}
		result = append(result, item)
	}
	return result, rows.Err()
}

func (p *Plugin) groupNames(refresh bool) map[string]any {
	p.namesMu.Lock()
	cached := p.names
	if !refresh || time.Since(p.namesAt) < 10*time.Minute {
		p.namesMu.Unlock()
		return cached
	}
	var self int64
	zero.RangeBot(func(id int64, _ *zero.Ctx) bool { self = id; return false })
	if self == 0 {
		p.namesMu.Unlock()
		return cached
	}
	p.namesAt = time.Now()
	p.namesMu.Unlock()
	data, err := p.Action(p.ctx, self, "get_group_list", nil)
	if err != nil {
		p.Store.Warningf("拉取群名失败: %v", err)
		return cached
	}
	names := map[string]any{}
	for _, g := range data.Array() {
		names[g.Get("group_id").String()] = g.Get("group_name").Str
	}
	p.namesMu.Lock()
	p.names = names
	p.namesMu.Unlock()
	return names
}

func invalidParameter(location, name string, input any, kind, message string) (any, int, error) {
	detail := map[string]any{"loc": []string{location, name}, "input": input, "type": kind, "msg": message}
	return map[string]any{"detail": []any{detail}}, 422, nil
}

type tokenModel struct {
	Model      string `json:"model"`
	Prompt     int64  `json:"prompt"`
	Completion int64  `json:"completion"`
	Reasoning  int64  `json:"reasoning"`
	Requests   int64  `json:"requests"`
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

func (p *Plugin) view(path string, r *http.Request) (any, int, error) {
	now := time.Now()
	id := r.PathValue("id")
	const intError = "Input should be a valid integer, unable to parse string as an integer"
	if strings.HasPrefix(path, "groups/") {
		number, err := strconv.ParseInt(id, 10, 64)
		if err != nil {
			return invalidParameter("path", "group_id", id, "int_parsing", intError)
		}
		id = strconv.FormatInt(number, 10)
	}
	query := r.URL.Query()
	if path == "groups/{id}/tokens" {
		hours := 24
		if query.Has("hours") {
			arg := query.Get("hours")
			var err error
			hours, err = strconv.Atoi(arg)
			if err != nil {
				return invalidParameter("query", "hours", arg, "int_parsing", intError)
			}
		}
		if hours != 24 && hours != 168 && hours != 720 {
			return map[string]string{"detail": "hours 只能是 (24, 168, 720)"}, 400, nil
		}
		models, err := p.tokenModels(id, now.Add(-time.Duration(hours)*time.Hour))
		return map[string]any{"hours": hours, "models": models}, 200, err
	}
	if path == "digest" {
		if !query.Has("day") {
			return invalidParameter("query", "day", nil, "missing", "Field required")
		}
		day := query.Get("day")
		if parsed, err := time.Parse(time.DateOnly, day); err != nil || parsed.Year() == 0 {
			return invalidParameter("query", "day", day, "date_from_datetime_parsing", "Input should be a valid date or datetime")
		}
		out := map[string]any{}
		for key, sql := range map[string]string{
			"life":     `SELECT key AS preset,changes FROM nyabot_persona_history WHERE scope='life' AND date=? ORDER BY id`,
			"groups":   `SELECT substr(key,1,instr(key,':')-1) AS session_id,changes FROM nyabot_persona_history WHERE scope='group' AND date=? ORDER BY id`,
			"diary":    `SELECT preset,json_extract(value,'$.text') AS text FROM nyabot_persona_status,json_each(diary) WHERE json_extract(value,'$.day')=?`,
			"journals": `SELECT session_id,substr(value,7) AS text FROM nyabot_persona_group,json_each(journal) WHERE substr(value,1,6)=substr(?,6)||' '`,
		} {
			rows, err := p.records(sql, day)
			if err != nil {
				return nil, 500, err
			}
			out[key] = rows
		}
		return out, 200, nil
	}
	p.mu.RLock()
	groups := make([]*chat.Session, 0, len(p.sessions))
	for _, s := range p.sessions {
		groups = append(groups, s)
	}
	s := p.sessions[id]
	p.mu.RUnlock()
	slices.SortFunc(groups, func(a, b *chat.Session) int { return cmp.Compare(a.ID, b.ID) })
	if path == "groups/{id}" {
		if s == nil {
			return map[string]string{"detail": "这个群没有启用 autochat"}, 404, nil
		}
		data, err := p.detail(s)
		return data, 200, err
	}
	var names map[string]any
	if path == "activity" {
		names = p.groupNames(true)
	}
	cards := []map[string]any{}
	roles := []map[string]any{}
	seen := map[string]bool{}
	day := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.Local)
	for _, group := range groups {
		state := group.Snapshot()
		var card map[string]any
		if path == "overview" {
			card = group.Overview()
		} else {
			buckets := [48]int{}
			rows, err := p.records(`SELECT CAST(substr(time,12,2) AS INT)*2+CAST(substr(time,15,2) AS INT)/30 AS bucket,
				count(*) AS n FROM nyabot_global_messages WHERE session_id=? AND time>=? GROUP BY bucket`, group.ID, storage.Stamp(day))
			if err != nil {
				return nil, 500, err
			}
			count := 0
			for _, row := range rows {
				bucket := row["bucket"].(int64)
				if bucket < 0 || bucket >= int64(len(buckets)) {
					continue
				}
				n := int(row["n"].(int64))
				buckets[bucket] = n
				count += n
			}
			spoke, err := p.records(`SELECT cast(m.time AS text) AS t FROM nyabot_global_messages m
				WHERE m.session_id=? AND m.user_name=? AND m.user_name<>'' AND m.time>=? AND `+storage.SpeechFilter+` ORDER BY m.time`, group.ID, group.Role.Name, storage.Stamp(day))
			if err != nil {
				return nil, 500, err
			}
			speaks := []int64{}
			for _, row := range spoke {
				t, err := storage.ParseTime(row["t"].(string))
				if err != nil {
					return nil, 500, err
				}
				speaks = append(speaks, t.UnixMilli())
			}
			card = map[string]any{"id": group.ID, "name": names[group.ID], "buckets": buckets, "messages": count, "speaks": speaks}
		}
		cards = append(cards, card)
		if group.Role.Name == "" || seen[state.Preset] {
			continue
		}
		seen[state.Preset] = true
		status, err := persona.Load(p.DB, state.Preset)
		if err != nil {
			return nil, 500, err
		}
		role := map[string]any{"name": group.Role.Name, "preset": state.Preset}
		var until any
		if !status.Until.IsZero() {
			until = status.Until.UnixMilli()
		}
		nights := []map[string]any{}
		for _, night := range status.Nights.Array() {
			nights = append(nights, map[string]any{"sleep_ms": isoMillis(night.Get("sleep").Str), "wake_ms": isoMillis(night.Get("wake").Str)})
		}
		if path == "overview" {
			current := status.Current()
			role["mode"] = current.Get("mode").Value()
			if current.Exists() {
				role["doing"] = current.Get("doing").Str
				role["sleep"] = current.Get("sleep").Bool()
				role["source"] = current.Get("source").Str
				role["since_ms"] = isoMillis(current.Get("start").Str)
				role["until_ms"] = until
				role["calls"] = p.Timeline.CallCount(state.Preset)
				role["last_night"] = nil
				if len(nights) > 0 {
					role["last_night"] = nights[len(nights)-1]
				}
			}
		} else {
			life, err := p.records(`SELECT text,cast(last_digest AS text) AS last_digest,pending_facts FROM nyabot_persona_life WHERE preset=?`, state.Preset)
			if err != nil {
				return nil, 500, err
			}
			role["life"] = map[string]any{"text": "", "last_digest": nil, "pending_facts": []string{}}
			if len(life) > 0 {
				life[0]["pending_facts"] = json.RawMessage(life[0]["pending_facts"].(string))
				role["life"] = life[0]
			}
			segments := status.Timeline.Array()
			timeline := []map[string]any{}
			for i, seg := range segments {
				end := until
				if i+1 < len(segments) {
					end = isoMillis(segments[i+1].Get("start").Str)
				}
				timeline = append(timeline, map[string]any{"start_ms": isoMillis(seg.Get("start").Str), "end_ms": end,
					"mode": seg.Get("mode").Str, "doing": seg.Get("doing").Str, "sleep": seg.Get("sleep").Bool(), "source": seg.Get("source").Str})
			}
			role["timeline"] = timeline
			diary := status.Diary.Array()
			entries := []any{}
			for _, row := range diary[max(0, len(diary)-7):] {
				entries = append(entries, row.Value())
			}
			role["diary"] = entries
			role["nights"] = nights
			if status.Timeline.Exists() {
				role["diary_until"] = nil
				if status.DiaryUntil != "" {
					role["diary_until"] = status.DiaryUntil
				}
			}
		}
		roles = append(roles, role)
	}
	slices.SortFunc(roles, func(a, b map[string]any) int { return cmp.Compare(a["preset"].(string), b["preset"].(string)) })
	out := map[string]any{"groups": cards, "personas": roles, "now_ms": now.UnixMilli()}
	if path == "activity" {
		out["day_start_ms"] = day.UnixMilli()
		tokens, err := p.records(`SELECT session_id,sum(prompt_tokens+completion_tokens) AS total,count(*) AS requests
			FROM nyabot_token_usage WHERE timestamp>=? GROUP BY session_id`, storage.Stamp(now.Add(-24*time.Hour)))
		out["tokens"] = tokens
		return out, 200, err
	}
	bots := []string{}
	zero.RangeBot(func(id int64, _ *zero.Ctx) bool { bots = append(bots, fmt.Sprint(id)); return true })
	slices.Sort(bots)
	out["bots"] = bots
	out["started_at_ms"] = p.started.UnixMilli()
	out["llm"] = []any{p.Chat.Status(), p.Feedback.Status(), p.Background.Status()}
	return out, 200, nil
}

func isoMillis(stamp string) any {
	if stamp == "" {
		return nil
	}
	t, err := storage.ParseTime(strings.Replace(stamp, "T", " ", 1))
	if err != nil {
		log.Warn().Err(err).Msg("解析时间失败")
		return nil
	}
	return t.UnixMilli()
}

func (p *Plugin) detail(s *chat.Session) (map[string]any, error) {
	state := s.Snapshot()
	now := time.Now()
	batch := s.RecentMessages()
	list := []map[string]any{}
	for _, m := range batch {
		list = append(list, map[string]any{"time_ms": m.Time.UnixMilli(), "user_name": m.Name, "content": m.Content, "self": m.Name == s.Role.Name})
	}
	affinity, err := p.affinityTop(s.ID, now)
	if err != nil {
		return nil, err
	}
	threads, err := p.records(`SELECT kind,user_name AS who,content,due,cast(ask_from AS text) AS ask_from_ms,
		cast(forget_at AS text) AS forget_at_ms FROM nyabot_threads WHERE session_id=? AND forget_at>? ORDER BY ask_from,id`, s.ID, storage.Stamp(now))
	if err != nil {
		return nil, err
	}
	for _, row := range threads {
		row["kind"] = memory.Kinds[row["kind"].(string)]
		row["ask_from_ms"] = isoMillis(row["ask_from_ms"].(string))
		row["forget_at_ms"] = isoMillis(row["forget_at_ms"].(string))
	}
	var journal, notes, episodes string
	var until *string
	err = p.DB.QueryRow(`SELECT coalesce(g.journal,'[]'),nullif(cast(g.digested_until as text),''),
		coalesce(s.notes_summarized_until,''),coalesce(s.episodes_until,'') FROM nyabot_sessions s
		LEFT JOIN nyabot_persona_group g ON g.session_id=s.id AND g.preset=s.preset WHERE s.id=?`, s.ID).
		Scan(&journal, &until, &notes, &episodes)
	if err != nil {
		return nil, err
	}
	return map[string]any{"id": s.ID, "group_name": p.groupNames(false)[s.ID], "summary": state.Summary, "messages": list, "threads": threads,
		"affinity": affinity, "persona_group": state.Layer, "journal": json.RawMessage(journal), "notes": state.Notes,
		"digested_until": until, "notes_until_ms": isoMillis(notes), "episodes_until_ms": isoMillis(episodes)}, nil
}

func (p *Plugin) affinityTop(group string, now time.Time) ([]map[string]any, error) {
	profiles, err := p.records(`SELECT user_id, affinity, cast(affinity_updated_at AS text) AS updated,
		interaction_count AS interactions, cast(last_interaction_at AS text) AS last
		FROM nyabot_user_profiles WHERE session_id=? ORDER BY id`, group)
	if err != nil {
		return nil, err
	}
	for _, row := range profiles {
		updated, err := storage.ParseTime(row["updated"].(string))
		if err != nil {
			return nil, err
		}
		row["affinity"] = chat.SettledAffinity(row["affinity"].(float64), updated, now)
		delete(row, "updated")
	}
	slices.SortStableFunc(profiles, func(a, b map[string]any) int { return cmp.Compare(b["affinity"].(float64), a["affinity"].(float64)) })
	profiles = profiles[:min(5, len(profiles))]
	for _, row := range profiles {
		id := row["user_id"].(string)
		var name string
		err := p.DB.QueryRow(`SELECT user_name FROM nyabot_global_messages WHERE session_id=? AND user_id=? ORDER BY time DESC,id DESC LIMIT 1`, group, id).Scan(&name)
		if err != nil && err != sql.ErrNoRows {
			return nil, err
		}
		row["name"] = cmp.Or(name, id)
		affinity := math.RoundToEven(row["affinity"].(float64))
		if affinity == 0 {
			affinity = 0
		}
		row["affinity"] = affinity
		last, _ := row["last"].(string)
		row["last_ms"] = isoMillis(last)
		delete(row, "last")
	}
	return profiles, nil
}
