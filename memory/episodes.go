package memory

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

type candidate struct {
	record
	sources, replaces, speakerName string
}

func sources(item gjson.Result, batch []messages.Message) []messages.Message {
	if !item.Get("source").IsArray() {
		return nil
	}
	var result []messages.Message
	for _, n := range item.Get("source").Array() {
		if n.Type == gjson.Number && n.Int() >= 0 && n.Int() < int64(len(batch)) && !strings.ContainsAny(n.Raw, ".eE") {
			m := batch[n.Int()]
			m.EnsureID()
			result = append(result, m)
		}
	}
	return result
}

func sourceIDs(src []messages.Message) string {
	var ids []string
	for _, m := range src {
		if !slices.Contains(ids, m.ID) {
			ids = append(ids, m.ID)
		}
	}
	return strings.Join(ids, " ")
}

func candidates(raw gjson.Result, batch []messages.Message, bot string, refs, known map[string]string, episode bool) []candidate {
	if !raw.IsArray() {
		return nil
	}
	var out []candidate
	seen := map[[3]string]bool{}
	for _, v := range raw.Array() {
		src := sources(v, batch)
		content := strings.TrimSpace(v.Get("content").Str)
		if len(src) == 0 || utf8.RuneCountInString(content) < 10 {
			continue
		}
		var c candidate
		c.id = uuid.NewString()
		c.content = content
		c.confidence = .7
		c.importance = .5
		c.sources = sourceIDs(src)
		if episode {
			c.category = "episode"
			c.confidence = .8
			c.importance = .2
			for _, m := range src {
				if m.User != "" && m.Name != bot && m.User != messages.GroupBot && !slices.Contains(c.participants, m.User) {
					c.participants = append(c.participants, m.User)
				}
			}
		} else {
			action := strings.ToLower(strings.TrimSpace(cmp.Or(v.Get("action").String(), "add")))
			if action != "add" && action != "correct" {
				continue
			}
			c.correction = action == "correct"
			if c.correction {
				c.replaces = refs[strings.TrimSpace(v.Get("target").Str)]
			}
			c.category = cmp.Or(strings.ToLower(strings.TrimSpace(v.Get("category").String())), "event")
			switch c.category {
			case "event", "profile", "preference", "relationship":
			default:
				continue
			}
			c.speaker = src[0].User
			c.speakerName = cmp.Or(known[c.speaker], src[0].Name)
			if src[0].Name == bot || c.speakerName == bot || c.speaker == messages.GroupBot {
				continue
			}
			c.subject = strings.TrimSpace(v.Get("subject_user_id").String())
			c.name = strings.TrimSpace(v.Get("subject_user_name").Str)
			_, identified := known[c.subject]
			if !identified || c.subject == c.speaker {
				// 同名群友无法仅凭名字确定主体。
				byName := ""
				for id, name := range known {
					if name == "" || name != c.name {
						continue
					}
					if byName != "" {
						byName = ""
						break
					}
					byName = id
				}
				if byName != "" || !identified {
					c.subject = byName
				}
			}
			if c.name == "" && c.subject == "" {
				c.subject = c.speaker
			}
			if c.subject == messages.GroupBot || c.subject == "" && c.name == "" {
				continue
			}
			if c.subject != "" {
				c.name = known[c.subject]
				c.participants = append(c.participants, c.subject)
			}
			if c.speaker != "" && c.speaker != c.subject {
				c.participants = append(c.participants, c.speaker)
			}
			c.confidence = clients.Score(v.Get("confidence"), .7)
			if c.confidence < .6 {
				continue
			}
		}
		c.importance = clients.Score(v.Get("importance"), c.importance)
		key := [3]string{content, c.subject, c.category}
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, c)
	}
	return out
}

// Blob 把 float32 向量编码成小端 BLOB；空向量返回 nil。
func Blob(v []float32) []byte {
	if len(v) == 0 {
		return nil
	}
	data := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(x))
	}
	return data
}

// save 补齐候选记忆的向量，并在同一事务里执行可选回调、替换旧记忆和写入新记忆。
// 向量请求失败时仍保存记忆，向量留待每日维护补算。
func (index *Index) save(ctx context.Context, items []candidate, batch []messages.Message, update func(*sql.Tx) error) error {
	texts := make([]string, len(items))
	for i, item := range items {
		texts[i] = item.content
	}
	var vectors [][]float32
	if len(texts) > 0 {
		var err error
		vectors, err = Embed(ctx, index.Store, index.HTTP, index.Config.Embedding, texts, "")
		if err != nil {
			log.Warn().Err(err).Msg("记忆待补算")
		}
	}
	index.mu.Lock()
	defer index.mu.Unlock()

	err := storage.Write(index.DB, func(tx *sql.Tx) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		// 档案替换先删除旧印象，分段进度与新记忆也在同一事务内提交。
		if update != nil {
			if err := update(tx); err != nil {
				return err
			}
		}
		replaced := map[string]bool{}
		for _, item := range items {
			if item.replaces == "" {
				continue
			}
			if _, checked := replaced[item.replaces]; checked {
				continue
			}
			deleted, err := tx.ExecContext(ctx, `DELETE FROM nyabot_memories WHERE session_id=? AND id=?`, index.Group, item.replaces)
			if err != nil {
				return err
			}
			n, err := deleted.RowsAffected()
			if err != nil {
				return err
			}
			replaced[item.replaces] = n > 0
		}
		created := time.Now()
		for i, item := range items {
			// 同一引用已被更正或清理，迟到的结果不能再写成新事实。
			if item.replaces != "" && !replaced[item.replaces] {
				continue
			}
			stamp := storage.Stamp(created.Add(time.Duration(i) * time.Microsecond))
			day := created
			if item.category == "episode" {
				day = batch[len(batch)-1].Time
			}
			start := time.Date(day.Year(), day.Month(), day.Day(), 0, 0, 0, 0, time.Local)
			ttl := 150
			if item.category == "event" || item.category == "episode" {
				ttl = 60
			}
			expires := start.AddDate(0, 0, int(float64(ttl)*(1+item.importance))+1)
			var blob []byte
			model := ""
			if len(vectors) > 0 {
				blob = Blob(vectors[i])
				model = index.Config.Embedding.Model
			}
			_, err := tx.Exec(`INSERT INTO nyabot_memories(id,session_id,content,category,subject_user_id,
				subject_user_name,speaker_user_id,speaker_user_name,source_msg_ids,participant_ids,
				confidence,importance,is_correction,date,expires_at,created_at,updated_at,embedding,embedding_model)
				VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`, item.id, index.Group, item.content, item.category,
				item.subject, item.name, item.speaker, item.speakerName, item.sources, strings.Join(item.participants, " "),
				item.confidence, item.importance, item.correction, day.Format("20060102"), storage.Stamp(expires), stamp, stamp, blob, model)
			if err != nil {
				return err
			}
		}
		return nil
	})
	if err == nil {
		index.loaded = nil
	}
	return err
}

// Correct 把观察者给出的更正转换为新记忆并替换被更正的旧记忆。
func (index *Index) Correct(ctx context.Context, feedback gjson.Result, batch []messages.Message, bot string, refs, known map[string]string) error {
	items := candidates(feedback.Get("corrections"), batch, bot, refs, known, false)
	if len(items) == 0 {
		return nil
	}
	return index.save(ctx, items, batch, nil)
}

type episodeMessage struct {
	Index   int    `json:"index"`
	Time    string `json:"time"`
	User    string `json:"user_id"`
	Name    string `json:"name"`
	Content string `json:"content"`
}

type memberProfile struct {
	User    string `json:"user_id"`
	Name    string `json:"name"`
	Summary string `json:"summary"`
}

func (index *Index) memberProfiles(ctx context.Context, batch []messages.Message, bot string, names map[string]string) ([]memberProfile, error) {
	profiles := []memberProfile{}
	seen := map[string]bool{}
	for _, m := range batch {
		if m.User == "" || m.Name == bot || m.User == messages.GroupBot || seen[m.User] {
			continue
		}
		seen[m.User] = true
		p := memberProfile{User: m.User, Name: names[m.User]}
		err := index.DB.QueryRowContext(ctx, `SELECT summary FROM nyabot_user_profiles
			WHERE session_id=? AND user_id=? AND summary!=''`, index.Group, m.User).Scan(&p.Summary)
		if err == sql.ErrNoRows {
			continue
		}
		if err != nil {
			return nil, err
		}
		profiles = append(profiles, p)
		if len(profiles) == 8 {
			break
		}
	}
	return profiles, nil
}

// Digest 按 episodes_until 分批整理新消息为事实碎片、共同经历和待办事项，并推进整理进度。
func (index *Index) Digest(ctx context.Context, client *clients.Client, bot, notes string) error {
	var after string
	if err := index.DB.QueryRowContext(ctx, `SELECT coalesce(episodes_until,'') FROM nyabot_sessions WHERE id=?`, index.Group).Scan(&after); err != nil {
		return err
	}
	for {
		batch, err := storage.MessageBatch(ctx, index.DB, index.Group, after, "", 80, 0)
		if err != nil || len(batch) == 0 {
			return err
		}
		until := storage.Stamp(batch[len(batch)-1].Time)
		if until <= after {
			return fmt.Errorf("分段整理进度未推进")
		}
		members := 0
		for _, m := range batch {
			if m.Name != bot && m.User != messages.GroupBot {
				members++
			}
		}
		if len(batch) < 80 && time.Since(batch[0].Time) < 6*time.Hour && (members < 5 || time.Since(batch[len(batch)-1].Time) < 15*time.Minute) {
			return nil
		}
		advance := func(tx *sql.Tx) error {
			result, err := tx.ExecContext(ctx, `UPDATE nyabot_sessions SET episodes_until=? WHERE id=? AND coalesce(episodes_until,'')=?`, until, index.Group, after)
			if err != nil {
				return err
			}
			n, err := result.RowsAffected()
			if err != nil {
				return err
			}
			if n != 1 {
				return fmt.Errorf("分段进度已变化，放弃过期结果")
			}
			return nil
		}
		if members == 0 {
			err = storage.Write(index.DB, advance)
		} else {
			err = index.digestBatch(ctx, client, bot, notes, batch, advance)
		}
		if err != nil {
			return err
		}
		after = until
	}
}

func (index *Index) latestNames(ctx context.Context) (map[string]string, error) {
	rows, err := index.DB.QueryContext(ctx, `SELECT user_id,user_name FROM nyabot_global_messages WHERE id IN (
		SELECT (SELECT id FROM nyabot_global_messages WHERE session_id=? AND user_id=m.user_id ORDER BY time DESC,id DESC LIMIT 1)
		FROM nyabot_global_messages m WHERE session_id=? AND user_id<>'' GROUP BY user_id)`, index.Group, index.Group)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	names := map[string]string{}
	for rows.Next() {
		var id, name string
		if err := rows.Scan(&id, &name); err != nil {
			return nil, err
		}
		names[id] = name
	}
	return names, rows.Err()
}

func (index *Index) digestBatch(ctx context.Context, client *clients.Client, bot, notes string, batch []messages.Message, advance func(*sql.Tx) error) error {
	var payload []episodeMessage
	for i, m := range batch {
		payload = append(payload, episodeMessage{Index: i, Name: m.Name, User: m.User, Time: m.Time.Format("01-02 15:04"), Content: prompts.Limit(m.Render(), 300)})
	}
	names, err := index.latestNames(ctx)
	if err != nil {
		return err
	}
	profiles, err := index.memberProfiles(ctx, batch, bot, names)
	if err != nil {
		return err
	}
	var previous string
	err = index.DB.QueryRow(`SELECT content FROM nyabot_memories WHERE session_id=? AND category='episode'
		ORDER BY created_at DESC,id DESC LIMIT 1`, index.Group).Scan(&previous)
	if err != nil && err != sql.ErrNoRows {
		return err
	}
	threads, err := OpenThreads(index.DB, index.Group, batch, true, true)
	if err != nil {
		return err
	}
	fields := map[string]any{"bot_name": bot, "group_notes": notes, "member_profiles": profiles,
		"previous_episode": previous, "open_threads": threads.Items, "messages": payload}
	prompt, err := prompts.Dynamic(prompts.Episode, prompts.EpisodeFields, fields, map[string]string{})
	if err != nil {
		return err
	}
	result, err := client.Generate(ctx, index.Group, prompts.JsonSystemPrompt, prompt)
	if err != nil {
		return err
	}
	items := candidates(result.Get("facts"), batch, bot, nil, names, false)
	items = append(items, candidates(result.Get("episodes"), batch, bot, nil, nil, true)...)
	var explained []string
	err = index.save(ctx, items, batch, func(tx *sql.Tx) error {
		if err := threads.Close(tx, result.Get("threads_done")); err != nil {
			return err
		}
		if err := addThreads(tx, index.Group, bot, batch, result.Get("threads")); err != nil {
			return err
		}
		var err error
		explained, err = recordJargonsTx(ctx, tx, index.Group, bot, names, batch, result.Get("jargons"))
		if err != nil {
			return err
		}
		return advance(tx)
	})
	if err != nil {
		return err
	}
	if _, err := index.InferDueJargons(ctx, client, bot, explained, 2); err != nil {
		log.Warn().Err(err).Str("group", index.Group).Msg("黑话推断失败")
	}
	return nil
}
