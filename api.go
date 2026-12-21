package nyaturingtest

import (
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net"
	"net/http"
	"strconv"
	"strings"
	"time"

	zero "github.com/wdvxdr1123/ZeroBot"

	"hakubot-autochat/plugins/nyaturingtest/chat"
	"hakubot-autochat/plugins/nyaturingtest/memory"
	"hakubot-autochat/plugins/nyaturingtest/persona"
	"hakubot-autochat/plugins/nyaturingtest/storage"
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
			if subtle.ConstantTimeCompare([]byte(r.Header.Get("Authorization")), []byte("Bearer "+p.Settings.ConsoleToken)) != 1 {
				http.Error(w, "Unauthorized", 401)
				return
			}
			data, status, err := p.view(path, r)
			if err != nil {
				log.Print(err)
				http.Error(w, "查询失败", 500)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			if err := json.NewEncoder(w).Encode(data); err != nil {
				log.Print(err)
			}
		})
	}
	p.api = &http.Server{Handler: mux, ReadHeaderTimeout: 5 * time.Second}
	go func() {
		if err := p.api.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Print(err)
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
	defer p.namesMu.Unlock()
	if !refresh || time.Since(p.namesAt) < 10*time.Minute {
		return p.names
	}
	var self int64
	zero.RangeBot(func(id int64, _ *zero.Ctx) bool { self = id; return false })
	if self == 0 {
		return p.names
	}
	p.namesAt = time.Now()
	data, err := p.Action(p.ctx, self, "get_group_list", nil)
	if err != nil {
		log.Print(err)
		return p.names
	}
	names := map[string]any{}
	for _, g := range data.Array() {
		names[g.Get("group_id").String()] = g.Get("group_name").Str
	}
	p.names = names
	return names
}

func (p *Plugin) view(path string, r *http.Request) (any, int, error) {
	now := time.Now()
	id := r.PathValue("id")
	if path == "groups/{id}/tokens" {
		hours := 24
		if arg := r.URL.Query().Get("hours"); arg != "" {
			var err error
			hours, err = strconv.Atoi(arg)
			if err != nil {
				log.Print(err)
				return nil, 422, nil
			}
		}
		if hours != 24 && hours != 168 && hours != 720 {
			return nil, 400, nil
		}
		rows, err := p.records(`SELECT model_name AS model,sum(prompt_tokens) AS prompt,
			sum(completion_tokens) AS completion,sum(reasoning_tokens) AS reasoning,count(*) AS requests
			FROM nyabot_token_usage WHERE session_id=? AND timestamp>=? GROUP BY model_name`, id,
			storage.Stamp(now.Add(-time.Duration(hours)*time.Hour)))
		return map[string]any{"hours": hours, "models": rows}, 200, err
	}
	if path == "digest" {
		day := r.URL.Query().Get("day")
		if _, err := time.Parse(time.DateOnly, day); err != nil {
			log.Print(err)
			return nil, 422, nil
		}
		out := map[string]any{}
		for key, sql := range map[string]string{
			"life":     `SELECT key AS preset,changes FROM nyabot_persona_history WHERE scope='life' AND date=? ORDER BY id`,
			"groups":   `SELECT substr(key,1,instr(key,':')-1) AS session_id,changes FROM nyabot_persona_history WHERE scope='group' AND date=? ORDER BY id`,
			"diary":    `SELECT preset,json_extract(value,'$.text') AS text FROM nyabot_persona_status,json_each(diary) WHERE json_extract(value,'$.day')=?`,
			"journals": `SELECT session_id,substr(value,7) AS text FROM nyabot_persona_group,json_each(journal) WHERE substr(value,1,5)=substr(?,6)`,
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
	if path == "groups/{id}" {
		if s == nil {
			return nil, 404, nil
		}
		data, err := p.detail(s)
		return data, 200, err
	}
	names := p.groupNames(path == "activity")
	cards := []map[string]any{}
	roles := []map[string]any{}
	seen := map[string]bool{}
	day := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.Local)
	for _, group := range groups {
		state := group.Snapshot()
		card := group.Overview()
		if path == "activity" {
			buckets := [48]int{}
			rows, err := p.records(`SELECT CAST(substr(time,12,2) AS INT)*2+CAST(substr(time,15,2) AS INT)/30 AS bucket,
				count(*) AS n FROM nyabot_global_messages WHERE session_id=? AND time>=? GROUP BY bucket`, group.ID, storage.Stamp(day))
			if err != nil {
				return nil, 500, err
			}
			count := 0
			for _, row := range rows {
				n := int(row["n"].(int64))
				buckets[row["bucket"].(int64)] = n
				count += n
			}
			spoke, err := p.records(`SELECT cast(time AS text) AS t FROM nyabot_global_messages
				WHERE session_id=? AND user_name=? AND time>=? ORDER BY time`, group.ID, group.Role.Name, storage.Stamp(day))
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
		current := status.Current()
		role := map[string]any{"name": group.Role.Name, "preset": state.Preset, "mode": current.Get("mode").Value(),
			"doing": current.Get("doing").Str, "sleep": current.Get("sleep").Bool(), "source": current.Get("source").Str, "calls": p.Timeline.CallCount(state.Preset)}
		if !status.Until.IsZero() {
			role["until_ms"] = status.Until.UnixMilli()
		}
		role["since_ms"] = isoMillis(current.Get("start").Str)
		nights := []map[string]any{}
		for _, night := range status.Nights.Array() {
			nights = append(nights, map[string]any{"sleep_ms": isoMillis(night.Get("sleep").Str), "wake_ms": isoMillis(night.Get("wake").Str)})
		}
		role["last_night"] = nil
		if len(nights) > 0 {
			role["last_night"] = nights[len(nights)-1]
		}
		if !current.Exists() {
			role = map[string]any{"name": group.Role.Name, "preset": state.Preset, "mode": nil}
		}
		if path == "activity" {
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
				end := role["until_ms"]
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
			role["diary_until"] = status.DiaryUntil
		}
		roles = append(roles, role)
	}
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
		log.Print(err)
		return nil
	}
	return t.UnixMilli()
}

func (p *Plugin) detail(s *chat.Session) (map[string]any, error) {
	state := s.Snapshot()
	batch, err := storage.History(p.DB, s.ID, time.Now(), 20)
	if err != nil {
		return nil, err
	}
	list := []map[string]any{}
	for _, m := range batch {
		list = append(list, map[string]any{"time_ms": m.Time.UnixMilli(), "user_name": m.Name, "content": m.Content, "self": m.Name == s.Role.Name})
	}
	affinity, err := p.records(`SELECT user_id,coalesce((SELECT user_name FROM nyabot_global_messages AS m
		WHERE m.session_id=u.session_id AND m.user_id=u.user_id ORDER BY time DESC LIMIT 1),user_id) AS name,
		round(affinity) AS affinity,interaction_count AS interactions,unixepoch(last_interaction_at,'utc')*1000 AS last_ms
		FROM nyabot_user_profiles AS u WHERE session_id=? ORDER BY affinity DESC LIMIT 5`, s.ID)
	if err != nil {
		return nil, err
	}
	threads, err := p.records(`SELECT kind,user_name AS who,content,due,unixepoch(ask_from,'utc')*1000 AS ask_from_ms,
		unixepoch(forget_at,'utc')*1000 AS forget_at_ms FROM nyabot_threads WHERE session_id=? AND forget_at>?`, s.ID, storage.Stamp(time.Now()))
	if err != nil {
		return nil, err
	}
	for _, row := range threads {
		row["kind"] = memory.Kinds[row["kind"].(string)]
	}
	var journal, until, notes, episodes string
	err = p.DB.QueryRow(`SELECT coalesce(g.journal,'[]'),coalesce(g.digested_until,''),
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
