package memory

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/binary"
	"log"
	"math"
	"slices"

	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/tidwall/gjson"

	"hakubot-autochat/plugins/nyaturingtest/llm"
	"hakubot-autochat/plugins/nyaturingtest/messages"
	"hakubot-autochat/plugins/nyaturingtest/prompts"
	"hakubot-autochat/plugins/nyaturingtest/storage"
)

type candidate struct {
	record
	sources, replaces string
}

func sources(item gjson.Result, batch []messages.Message) []messages.Message {
	if !item.Get("source").IsArray() {
		return nil
	}
	var result []messages.Message
	for _, n := range item.Get("source").Array() {
		if n.Type == gjson.Number && n.Int() >= 0 && n.Int() < int64(len(batch)) && !strings.ContainsAny(n.Raw, ".eE") {
			result = append(result, batch[n.Int()])
		}
	}
	return result
}

func candidates(raw gjson.Result, batch []messages.Message, bot string, refs map[string]string, episode bool) []candidate {
	if !raw.IsArray() {
		return nil
	}
	known := map[string]string{}
	for _, m := range batch {
		known[m.User] = m.Name
		for id, name := range m.Mentions {
			known[id] = name
		}
	}
	var out []candidate
	seen := map[string]bool{}
	for _, v := range raw.Array() {
		src := sources(v, batch)
		content := strings.TrimSpace(v.Get("content").Str)
		if len(src) == 0 || utf8.RuneCountInString(content) < 10 || seen[content] {
			continue
		}
		var c candidate
		c.id = uuid.NewString()
		c.content = content
		c.confidence = .7
		c.importance = .5
		var ids []string
		for _, m := range src {
			if m.ID != "" && !slices.Contains(ids, m.ID) {
				ids = append(ids, m.ID)
			}
		}
		if len(ids) == 0 {
			continue
		}
		c.sources = strings.Join(ids, " ")
		if episode {
			c.category = "episode"
			c.confidence = .8
			c.importance = .2
			for _, m := range src {
				if m.Name != bot && m.User != messages.GroupBot && !slices.Contains(c.participants, m.User) {
					c.participants = append(c.participants, m.User)
				}
			}
		} else {
			action := strings.ToLower(strings.TrimSpace(cmp.Or(v.Get("action").Str, "add")))
			if action != "add" && action != "correct" {
				continue
			}
			c.correction = action == "correct"
			if c.correction {
				c.replaces = refs[strings.TrimSpace(v.Get("target").Str)]
			}
			c.category = cmp.Or(strings.ToLower(strings.TrimSpace(v.Get("category").Str)), "event")
			switch c.category {
			case "event", "profile", "preference", "relationship":
			default:
				continue
			}
			c.speaker = src[0].User
			if src[0].Name == bot || c.speaker == messages.GroupBot {
				continue
			}
			c.subject = strings.TrimSpace(v.Get("subject_user_id").String())
			c.name = strings.TrimSpace(v.Get("subject_user_name").Str)
			if known[c.subject] == "" || c.subject == c.speaker {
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
				if byName != "" || known[c.subject] == "" {
					c.subject = byName
				}
			}
			if c.name == "" && c.subject == "" {
				c.subject = c.speaker
			}
			if c.subject == messages.GroupBot {
				continue
			}
			if c.subject != "" {
				c.name = known[c.subject]
				c.participants = append(c.participants, c.subject)
			}
			if c.speaker != c.subject {
				c.participants = append(c.participants, c.speaker)
			}
			c.confidence = llm.Score(v.Get("confidence"), .7)
			if c.confidence < .6 {
				continue
			}
		}
		c.importance = llm.Score(v.Get("importance"), c.importance)
		seen[content] = true
		out = append(out, c)
	}
	return out
}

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

func (index *Index) Save(ctx context.Context, items []candidate, batch []messages.Message, finish func(*sql.Tx) error) error {
	texts := make([]string, len(items))
	for i, item := range items {
		texts[i] = item.content
	}
	var vectors [][]float32
	if len(texts) > 0 {
		var err error
		vectors, err = Embed(ctx, index.HTTP, index.Config.Embedding, texts, "")
		if err != nil {
			log.Printf("记忆待补算: %v", err)
		}
	}
	index.mu.Lock()
	defer index.mu.Unlock()
	stamp := storage.Stamp(time.Now())
	err := storage.Write(index.DB, func(tx *sql.Tx) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		for i, item := range items {
			if item.replaces != "" {
				if _, err := tx.Exec(`DELETE FROM nyabot_memories WHERE session_id=? AND id=?`, index.Group, item.replaces); err != nil {
					return err
				}
			}
			day := time.Now()
			if item.category == "episode" {
				day = batch[len(batch)-1].Time
			}
			start := time.Date(day.Year(), day.Month(), day.Day(), 0, 0, 0, 0, time.Local)
			ttl := 180
			if item.category == "event" || item.category == "episode" {
				ttl = 90
			}
			expires := start.AddDate(0, 0, int(float64(ttl)*(1+item.importance))+1)
			var blob []byte
			model := ""
			if len(vectors) > 0 {
				blob = Blob(vectors[i])
				model = index.Config.Embedding.Model
			}
			var speaker string
			for _, m := range batch {
				if m.User == item.speaker {
					speaker = m.Name
				}
			}
			_, err := tx.Exec(`INSERT INTO nyabot_memories(id,session_id,content,category,subject_user_id,
				subject_user_name,speaker_user_id,speaker_user_name,source_msg_ids,participant_ids,
				confidence,importance,is_correction,date,expires_at,created_at,updated_at,embedding,embedding_model)
				VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)`, item.id, index.Group, item.content, item.category,
				item.subject, item.name, item.speaker, speaker, item.sources, strings.Join(item.participants, " "),
				item.confidence, item.importance, item.correction, day.Format("20060102"), storage.Stamp(expires), stamp, stamp, blob, model)
			if err != nil {
				return err
			}
		}
		if finish != nil {
			return finish(tx)
		}
		return nil
	})
	if err == nil && len(items) > 0 {
		index.rows = nil
	}
	return err
}

func (index *Index) Correct(ctx context.Context, feedback gjson.Result, batch []messages.Message, bot string, refs map[string]string) error {
	items := candidates(feedback.Get("corrections"), batch, bot, refs, false)
	if len(items) == 0 {
		return nil
	}
	return index.Save(ctx, items, batch, nil)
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

func (index *Index) memberProfiles(ctx context.Context, batch []messages.Message, bot string) ([]memberProfile, error) {
	profiles := []memberProfile{}
	seen := map[string]bool{}
	for _, m := range batch {
		if m.User == "" || m.Name == bot || m.User == messages.GroupBot || seen[m.User] {
			continue
		}
		seen[m.User] = true
		p := memberProfile{User: m.User}
		err := index.DB.QueryRowContext(ctx, `SELECT p.summary,
   (SELECT user_name FROM nyabot_global_messages WHERE session_id=p.session_id AND user_id=p.user_id ORDER BY time DESC,id DESC LIMIT 1)
   FROM nyabot_user_profiles p WHERE p.session_id=? AND p.user_id=? AND p.summary!=''`, index.Group, m.User).Scan(&p.Summary, &p.Name)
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

func (index *Index) Digest(ctx context.Context, client *llm.Client, bot, notes string) error {
	rows, err := index.DB.Query(`SELECT msg_id,user_id,user_name,content,cast(time as text) FROM nyabot_global_messages
		WHERE session_id=? AND time>coalesce((SELECT episodes_until FROM nyabot_sessions WHERE id=?),'')
		ORDER BY time,id LIMIT 80`, index.Group, index.Group)
	if err != nil {
		return err
	}
	defer rows.Close()
	var batch []messages.Message
	var payload []episodeMessage
	members := 0
	for rows.Next() {
		var m messages.Message
		var stamp string
		if err := rows.Scan(&m.ID, &m.User, &m.Name, &m.Content, &stamp); err != nil {
			return err
		}
		m.Time, err = storage.ParseTime(stamp)
		if err != nil {
			return err
		}
		if m.Name != bot && m.User != messages.GroupBot {
			members++
		}
		payload = append(payload, episodeMessage{Index: len(batch), Name: m.Name, User: m.User, Time: m.Time.Format("01-02 15:04"), Content: prompts.Limit(m.Content, 300)})
		batch = append(batch, m)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	if len(batch) == 0 {
		return nil
	}
	until := batch[len(batch)-1].Time
	if len(batch) < 80 && time.Since(batch[0].Time) < 6*time.Hour && (members < 5 || time.Since(until) < 15*time.Minute) {
		return nil
	}
	if members == 0 {
		_, err := index.DB.ExecContext(ctx, `UPDATE nyabot_sessions SET episodes_until=? WHERE id=?`, storage.Stamp(until), index.Group)
		return err
	}
	profiles, err := index.memberProfiles(ctx, batch, bot)
	if err != nil {
		return err
	}
	var previous string
	err = index.DB.QueryRow(`SELECT content FROM nyabot_memories WHERE session_id=? AND category='episode'
		ORDER BY created_at DESC LIMIT 1`, index.Group).Scan(&previous)
	if err != nil && err != sql.ErrNoRows {
		return err
	}
	threads, err := OpenThreads(index.DB, index.Group, batch, true)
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
	items := candidates(result.Get("facts"), batch, bot, nil, false)
	items = append(items, candidates(result.Get("episodes"), batch, bot, nil, true)...)
	return index.Save(ctx, items, batch, func(tx *sql.Tx) error {
		if err := threads.Close(tx, result.Get("threads_done")); err != nil {
			return err
		}
		if err := addThreads(tx, index.Group, bot, batch, result.Get("threads")); err != nil {
			return err
		}
		_, err := tx.Exec(`UPDATE nyabot_sessions SET episodes_until=? WHERE id=?`, storage.Stamp(until), index.Group)
		return err
	})
}
