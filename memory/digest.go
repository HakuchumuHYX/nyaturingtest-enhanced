package memory

import (
	"cmp"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
	"autochat/plugins/nyaturingtest/webconsole"
)

// Invalidate 丢弃已加载的群记忆索引和黑话缓存，下次检索时从数据库重建。
func (index *Index) Invalidate() {
	index.mu.Lock()
	index.loaded = nil
	index.mu.Unlock()
	index.invalidateJargon()
}

// DigestStats 是一次整理中各成员档案、群志和黑话推断的更新统计。
type DigestStats struct {
	Profiles        int  `json:"profiles"`
	ProfilesFailed  int  `json:"profiles_failed"`
	Notes           bool `json:"notes"`
	NotesFailed     bool `json:"notes_failed"`
	JargonInferred  int  `json:"jargon_inferred"`
	JargonConfirmed int  `json:"jargon_confirmed"`
	JargonFailed    int  `json:"jargon_failed"`
}

type fragment struct {
	date, stamp, category, text string
	correction, aboutOthers     bool
}

func (f fragment) line() string {
	tag := f.category
	if f.aboutOthers {
		tag += "|说到别人"
	}
	if f.correction {
		tag += "|更正"
	}
	return fmt.Sprintf("[%s|%s] %s", f.date, tag, f.text)
}

type material struct {
	name        string
	rows        []fragment
	impressions []string
}

func (index *Index) materials(ctx context.Context) (map[string]*material, error) {
	rows, err := index.DB.QueryContext(ctx, `SELECT subject_user_id,subject_user_name,speaker_user_id,speaker_user_name,
		category,content,participant_ids,date,cast(created_at AS text),is_correction
		FROM nyabot_memories WHERE session_id=? ORDER BY created_at,id`, index.Group)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	users := map[string]*material{"": {}}
	member := func(id string) *material {
		if users[id] == nil {
			users[id] = &material{name: id}
		}
		return users[id]
	}
	for rows.Next() {
		var subject, name, speaker, author, participants string
		var f fragment
		if err := rows.Scan(&subject, &name, &speaker, &author, &f.category, &f.text, &participants, &f.date, &f.stamp, &f.correction); err != nil {
			return nil, err
		}
		if f.category == "impression" {
			if subject != "" {
				m := member(subject)
				m.impressions = append(m.impressions, "- "+f.text)
			}
			continue
		}
		day, err := time.Parse("20060102", f.date)
		if err != nil {
			return nil, err
		}
		f.date = day.Format(time.DateOnly)
		users[""].rows = append(users[""].rows, f)
		if f.category == "episode" {
			for _, id := range strings.Fields(participants) {
				m := member(id)
				m.rows = append(m.rows, f)
			}
			continue
		}
		if subject != "" {
			m := member(subject)
			m.name = cmp.Or(name, m.name)
			m.rows = append(m.rows, f)
		}
		if speaker != "" && speaker != subject {
			m := member(speaker)
			m.name = cmp.Or(author, m.name)
			f.aboutOthers = true
			m.rows = append(m.rows, f)
		}
	}
	return users, rows.Err()
}

// Maintain 每日整理：汇总各成员的新记忆生成档案，再更新群志，单步失败会收集错误后继续。
func (index *Index) Maintain(ctx context.Context, model *clients.Client, bot string) (DigestStats, error) {
	var stats DigestStats
	users, err := index.materials(ctx)
	if err != nil {
		return stats, err
	}
	group := users[""]
	delete(users, "")
	var failures []error
	for _, id := range slices.Sorted(maps.Keys(users)) {
		if err := ctx.Err(); err != nil {
			return stats, err
		}
		updated, err := index.summarize(ctx, model, bot, id, users[id])
		if err != nil {
			stats.ProfilesFailed++
			failures = append(failures, fmt.Errorf("成员 %s: %w", id, err))
		}
		if updated {
			stats.Profiles++
		}
	}
	stats.Notes, err = index.summarize(ctx, model, bot, "", group)
	if err != nil && ctx.Err() == nil && webconsole.ErrorKind(err) == "invalid_json" {
		index.Store.Warningf("群志结果无效，重试一次: %v", err)
		stats.Notes, err = index.summarize(ctx, model, bot, "", group)
	}
	if err != nil {
		stats.NotesFailed = true
		failures = append(failures, fmt.Errorf("群志: %w", err))
	}
	jargonStats, err := index.InferDueJargons(ctx, model, bot, nil, 0)
	stats.JargonInferred = jargonStats.Inferred
	stats.JargonConfirmed = jargonStats.Confirmed
	stats.JargonFailed = jargonStats.Failed
	if err != nil {
		failures = append(failures, fmt.Errorf("黑话推断: %w", err))
	}
	return stats, errors.Join(failures...)
}

type chunk struct {
	first, last string
	lines       []string
}

// condense 把新碎片交给模型压缩；超过单次上下文上限时按时间分段并发提炼要点再合并。
func (index *Index) condense(ctx context.Context, model *clients.Client, rows []fragment, fields map[string]string) (gjson.Result, error) {
	limit, points, template := 12000, prompts.GroupPoints, prompts.GroupNotes
	if fields["user_id"] != "" {
		limit, points, template = 8000, prompts.ProfilePoints, prompts.Profile
	}
	var chunks []chunk
	size := 0
	for i, f := range rows {
		if i == 0 || size >= limit && rows[i-1].stamp != f.stamp {
			chunks = append(chunks, chunk{first: f.date, last: f.date})
			size = 0
		}
		c := &chunks[len(chunks)-1]
		c.first = min(c.first, f.date)
		c.last = max(c.last, f.date)
		line := f.line()
		c.lines = append(c.lines, line)
		size += utf8.RuneCountInString(line)
	}
	if len(chunks) == 1 {
		fields["material"] = "[新的记忆碎片]（按时间先后，格式 [日期|类别] 内容）\n" + strings.Join(chunks[0].lines, "\n")
	} else {
		// 按原顺序合并，所有块成功后只重写一次，避免半份档案覆盖旧印象。
		parts := make([]string, len(chunks))
		failures := make([]error, len(chunks))
		slots := make(chan struct{}, 4)
		var wg sync.WaitGroup
		for i, c := range chunks {
			slots <- struct{}{}
			wg.Go(func() {
				defer func() { <-slots }()
				args := maps.Clone(fields)
				args["span"] = c.first + "～" + c.last
				args["lines"] = strings.Join(c.lines, "\n")
				result, err := model.Generate(ctx, index.Group, prompts.JsonSystemPrompt, prompts.Render(points, args))
				if err != nil {
					failures[i] = err
					return
				}
				if result.Get("points").Type != gjson.String {
					failures[i] = fmt.Errorf("第 %d 段缺少 points", i+1)
					return
				}
				parts[i] = fmt.Sprintf("[第 %d 段 %s]\n%s", i+1, args["span"], strings.TrimSpace(result.Get("points").Str))
			})
		}
		wg.Wait()
		if err := errors.Join(failures...); err != nil {
			return gjson.Result{}, err
		}
		fields["material"] = "[新增要点]（新碎片较多，已按时间分段提炼，越靠后越新）\n" + strings.Join(parts, "\n\n")
	}
	return model.Generate(ctx, index.Group, prompts.JsonSystemPrompt, prompts.Render(template, fields))
}

func (index *Index) summarize(ctx context.Context, model *clients.Client, bot, user string, m *material) (bool, error) {
	var old, after string
	var err error
	if user == "" {
		var rawNotes string
		err = index.DB.QueryRowContext(ctx, `SELECT group_notes,coalesce(notes_summarized_until,'') FROM nyabot_sessions WHERE id=?`, index.Group).Scan(&rawNotes, &after)
		if err != nil && err != sql.ErrNoRows {
			return false, err
		}
		parsed, parseErr := storage.ParseGroupNotes(rawNotes)
		if parseErr != nil {
			return false, parseErr
		}
		old = parsed.Render()
	} else {
		err = index.DB.QueryRowContext(ctx, `SELECT summary,coalesce(summarized_until,'') FROM nyabot_user_profiles WHERE session_id=? AND user_id=?`, index.Group, user).Scan(&old, &after)
		if err != nil && err != sql.ErrNoRows {
			return false, err
		}
	}
	fresh := m.rows
	for len(fresh) > 0 && fresh[0].stamp <= after {
		fresh = fresh[1:]
	}
	if len(fresh) == 0 {
		return false, nil
	}
	if user != "" {
		facts := 0
		urgent := false
		for _, f := range fresh {
			if f.category != "episode" {
				facts++
			}
			urgent = urgent || f.correction
		}
		if facts == 0 || facts < 10 && !urgent && after > storage.Stamp(time.Now().AddDate(0, 0, -7)) {
			return false, nil
		}
		var latest string
		err = index.DB.QueryRowContext(ctx, `SELECT user_name FROM nyabot_global_messages WHERE session_id=? AND user_id=? ORDER BY time DESC,id DESC LIMIT 1`, index.Group, user).Scan(&latest)
		if err != nil && err != sql.ErrNoRows {
			return false, err
		}
		m.name = cmp.Or(latest, m.name)
	}
	fields := map[string]string{"bot_name": bot, "user_id": user, "name": m.name, "summary": cmp.Or(old, "(无)"),
		"notes": cmp.Or(old, "(无)"), "old_impressions": cmp.Or(strings.Join(m.impressions, "\n"), "(无)")}
	result, err := index.condense(ctx, model, fresh, fields)
	if err != nil {
		return false, err
	}
	var text string
	if user == "" {
		notes, err := storage.ParseGroupNotesResult(result.Get("group_notes"))
		if err != nil {
			return false, fmt.Errorf("群志整理输出无效: %w", err)
		}
		text, err = notes.Marshal()
		if err != nil {
			return false, err
		}
	} else {
		if result.Get("summary").Type != gjson.String {
			return false, fmt.Errorf("整理输出缺少 summary")
		}
		text = strings.TrimSpace(result.Get("summary").Str)
	}
	until := fresh[len(fresh)-1].stamp
	if user != "" && !result.Get("impressions").IsArray() {
		return false, fmt.Errorf("整理输出缺少 impressions")
	}
	var items []candidate
	if user != "" {
		seen := map[string]bool{}
		count := 0
		for _, v := range result.Get("impressions").Array() {
			if v.Type != gjson.String {
				continue
			}
			content := strings.TrimSpace(v.Str)
			if content == "" || seen[content] {
				continue
			}
			count++
			if count > 5 {
				break
			}
			seen[content] = true
			items = append(items, candidate{record: record{
				id: uuid.NewString(), content: content, category: "impression",
				subject: user, name: m.name, participants: []string{user}, confidence: .8, importance: .5,
			}})
		}
	}
	err = index.save(ctx, items, nil, func(tx *sql.Tx) error {
		if user == "" {
			_, err := tx.ExecContext(ctx, `UPDATE nyabot_sessions SET group_notes=?,notes_summarized_until=? WHERE id=?`, text, until, index.Group)
			return err
		}
		now := time.Now()
		_, err := tx.ExecContext(ctx, `INSERT INTO nyabot_user_profiles(session_id,user_id,summary,summarized_until,interaction_count,affinity,affinity_updated_at)
			VALUES(?,?,?,?,0,0,?) ON CONFLICT(session_id,user_id) DO UPDATE SET summary=excluded.summary,summarized_until=excluded.summarized_until`, index.Group, user, text, until, storage.Stamp(now))
		if err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, `DELETE FROM nyabot_memories WHERE session_id=? AND subject_user_id=? AND category='impression'`, index.Group, user)
		return err
	})
	return err == nil, err
}

// PhotoText 把照片描述和拍摄日期拼成带年、月、季节的索引文本。
func PhotoText(caption, created string) (string, error) {
	day, err := time.Parse(time.DateOnly, created)
	if err != nil {
		return "", err
	}
	season := []string{"冬天", "春天", "夏天", "秋天"}[int(day.Month())%12/3]
	return fmt.Sprintf("%d 年 %d 月，%s拍的。%s", day.Year(), day.Month(), season, caption), nil
}

// Fill 为 nyabot_memories 补算空向量，为 nyabot_stickers 和 nyabot_photos 补算空向量及模型已变更的向量，并累计补算的记忆条数。
func (index *Index) Fill(ctx context.Context, filled *int) error {
	var failures []error
	for _, table := range []string{"nyabot_memories", "nyabot_stickers", "nyabot_photos"} {
		if err := index.fillTable(ctx, table, filled); err != nil {
			failures = append(failures, fmt.Errorf("%s 向量补算: %w", table, err))
		}
	}
	return errors.Join(failures...)
}

func (index *Index) fillTable(ctx context.Context, table string, filled *int) error {
	key, column := "id", "content,''"
	filter := "embedding IS NULL"
	switch table {
	case "nyabot_stickers":
		key, column = "digest", "reaction,''"
		filter = "blocked=0 AND (embedding IS NULL OR embedding_model<>?)"
	case "nyabot_photos":
		column = "caption,substr(created_at,1,10)"
		filter = "embedding IS NULL OR embedding_model<>?"
	}
	var params []any
	model := index.Config.Embedding.Model
	if table != "nyabot_memories" {
		params = append(params, model)
	}
	for {
		rows, err := index.DB.QueryContext(ctx, "SELECT "+key+","+column+" FROM "+table+" WHERE "+filter+" LIMIT 32", params...)
		if err != nil {
			return err
		}
		var ids, texts []string
		for rows.Next() {
			var id, text, created string
			if err := rows.Scan(&id, &text, &created); err != nil {
				rows.Close()
				return err
			}
			if table == "nyabot_photos" {
				text, err = PhotoText(text, created)
				if err != nil {
					rows.Close()
					return err
				}
			}
			ids = append(ids, id)
			texts = append(texts, text)
		}
		if err := rows.Err(); err != nil {
			return err
		}
		if len(ids) == 0 {
			return nil
		}
		vectors, err := Embed(ctx, index.Store, index.HTTP, index.Config.Embedding, texts, "")
		if err != nil {
			return err
		}
		err = storage.Write(index.DB, func(tx *sql.Tx) error {
			for i, id := range ids {
				query := "UPDATE " + table + " SET embedding=?,embedding_model=?"
				args := []any{Blob(vectors[i]), model}
				if table == "nyabot_memories" {
					query += ",updated_at=?"
					args = append(args, storage.Stamp(time.Now()))
				}
				query += " WHERE " + key + "=?"
				if table == "nyabot_stickers" {
					query += " AND blocked=0"
				}
				if _, err := tx.ExecContext(ctx, query, append(args, id)...); err != nil {
					return err
				}
			}
			return nil
		})
		if err != nil {
			return err
		}
		if table == "nyabot_memories" {
			*filled += len(ids)
		}
		log.Info().Str("table", table).Int("count", len(ids)).Msg("补算向量")
	}
}
