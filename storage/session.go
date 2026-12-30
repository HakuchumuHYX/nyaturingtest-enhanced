package storage

import (
	"context"
	"database/sql"
	"errors"
	"slices"
	"time"
	"unicode/utf8"

	"autochat/plugins/nyaturingtest/messages"
)

// State 是一个群会话持久化的状态快照。
type State struct {
	Preset, Summary               string
	Notes                         GroupNotes
	Life                          PersonaLife
	LifeSeed                      string
	Layer                         PersonaGroup
	Read, Climbed, Spoke, Updated time.Time
	Mood                          [3]float64
}

// LifeText 返回给模型和控制台展示的人生线文本；尚未初始化人生线时回退到预设出发点。
func (s State) LifeText() string {
	if text := s.Life.Render(); text != "" {
		return text
	}
	return s.LifeSeed
}

// ParseTime 解析数据库时间字符串，空值返回零时间。
func ParseTime(value string) (time.Time, error) {
	if value == "" {
		return time.Time{}, nil
	}
	return time.ParseInLocation(time.DateTime, value, time.Local)
}

type sessionReader interface {
	QueryRow(string, ...any) *sql.Row
	Query(string, ...any) (*sql.Rows, error)
}

// Load 读取群会话状态，并关联当前预设的人生线和群层结构化文档。
func Load(db sessionReader, group string) (State, error) {
	var s State
	var rawNotes, rawLife, rawLayer string
	var read, climbed, spoke, updated string
	err := db.QueryRow(`
		SELECT s.preset, s.chat_summary, s.group_notes, s.valence, s.arousal, s.dominance,
			coalesce(s.last_read_time,''), coalesce(s.climbed_until,''), coalesce(s.last_speak_time,''),
			coalesce(s.emotion_updated_at,''), coalesce(l.text,''), coalesce(g.text,'')
		FROM nyabot_sessions s LEFT JOIN nyabot_persona_life l ON l.preset=s.preset
		LEFT JOIN nyabot_persona_group g ON g.session_id=s.id AND g.preset=s.preset WHERE s.id=?`, group).
		Scan(&s.Preset, &s.Summary, &rawNotes, &s.Mood[0], &s.Mood[1], &s.Mood[2], &read, &climbed, &spoke, &updated, &rawLife, &rawLayer)
	if err != nil {
		return s, err
	}
	if s.Notes, err = ParseGroupNotes(rawNotes); err != nil {
		return s, err
	}
	if s.Life, err = ParsePersonaLife(rawLife); err != nil {
		return s, err
	}
	if s.Layer, err = ParsePersonaGroup(rawLayer); err != nil {
		return s, err
	}
	for dst, value := range map[*time.Time]string{&s.Read: read, &s.Climbed: climbed, &s.Spoke: spoke, &s.Updated: updated} {
		*dst, err = ParseTime(value)
		if err != nil {
			return s, err
		}
	}
	return s, nil
}

// Enable 在事务中启用群或切换预设，并跳过该预设不在本群期间的其他群层日期。
func Enable(tx *sql.Tx, group, preset string) error {
	// 切回旧预设时，跳过其他预设在这个群里生活的日期。
	yesterday := time.Now().AddDate(0, 0, -1).Format(time.DateOnly)
	_, err := tx.Exec(`UPDATE nyabot_persona_group SET digested_until=?
		WHERE session_id=? AND preset=? AND digested_until<?
		AND EXISTS(SELECT 1 FROM nyabot_sessions WHERE id=? AND preset<>?)`,
		yesterday, group, preset, yesterday, group, preset)
	if err != nil {
		return err
	}
	_, err = tx.Exec(`
		INSERT INTO nyabot_sessions(id,preset,chat_summary,group_notes,valence,arousal,dominance,emotion_updated_at)
		VALUES (?,?,'','',0,0.3,0,?) ON CONFLICT(id) DO UPDATE SET preset=excluded.preset`, group, preset, Stamp(time.Now()))
	if err != nil {
		return err
	}
	_, err = tx.Exec(`INSERT OR IGNORE INTO nyabot_enabled_groups(group_id) VALUES (?)`, group)
	return err
}

// Reset 在事务中清空群记忆、画像、历史消息、群层、待办和黑话词典，并把会话状态恢复为初始值。
func Reset(tx *sql.Tx, group string) error {
	for _, table := range []string{"memories", "user_profiles", "global_messages", "persona_group", "threads", "jargon"} {
		if _, err := tx.Exec("DELETE FROM nyabot_"+table+" WHERE session_id=?", group); err != nil {
			return err
		}
	}
	_, err := tx.Exec(`UPDATE nyabot_sessions SET valence=0,arousal=0.3,dominance=0,emotion_updated_at=?,
		chat_summary='',group_notes='',last_read_time=NULL,last_speak_time=NULL,climbed_until=NULL,
		notes_summarized_until=NULL,episodes_until=NULL WHERE id=?`, Stamp(time.Now()), group)
	return err
}

// SaveMessage 按 (session_id, msg_id) 插入或更新全局消息记录。
func SaveMessage(db *sql.DB, group string, m messages.Message) error {
	raw, err := messages.MarshalParts(m.Parts)
	if err != nil {
		return err
	}
	_, err = db.Exec(`INSERT INTO nyabot_global_messages(session_id,msg_id,user_id,user_name,kind,reply_to,parts,recall_note,time,to_me)
		VALUES (?,?,?,?,?,?,?,?,?,?) ON CONFLICT(session_id,msg_id) DO UPDATE SET
		user_name=excluded.user_name, user_id=excluded.user_id, kind=excluded.kind,
		reply_to=excluded.reply_to, parts=excluded.parts, recall_note=excluded.recall_note,
		time=excluded.time, to_me=excluded.to_me`,
		group, m.ID, m.User, m.Name, m.MessageKind(), m.ReplyID, raw, m.RecallNote, Stamp(m.Time), m.ToMe)
	return err
}

// History 读取指定时间之前最近的 limit 条消息，按时间正序返回。
func History(db sessionReader, group string, before time.Time, limit int) ([]messages.Message, error) {
	rows, err := db.Query(`SELECT msg_id,user_id,user_name,kind,reply_to,parts,recall_note,cast(time as text),to_me
		FROM nyabot_global_messages WHERE session_id=? AND time<? ORDER BY time DESC,id DESC LIMIT ?`, group, Stamp(before), limit)
	if err != nil {
		return nil, err
	}
	items, err := readMessages(rows, 0, 0)
	slices.Reverse(items)
	return items, err
}

// UserRecent 读取群友最近 limit 条普通发言，按时间正序返回。
func UserRecent(db sessionReader, group, user string, limit int) ([]messages.Message, error) {
	rows, err := db.Query(`SELECT msg_id,user_id,user_name,kind,reply_to,parts,recall_note,cast(time as text),to_me
		FROM nyabot_global_messages WHERE session_id=? AND user_id=? AND kind='message'
		ORDER BY time DESC,id DESC LIMIT ?`, group, user, limit)
	if err != nil {
		return nil, err
	}
	items, err := readMessages(rows, 0, 0)
	slices.Reverse(items)
	return items, err
}

// Missed 统计 after 到 before 之间错过的消息数，并预取最近五次呼叫。
// 爬楼只预取条数和最近五次呼叫，正文等每批实际处理时再读。
func Missed(ctx context.Context, db *sql.DB, group string, after, before, read time.Time) (int, []messages.Message, error) {
	var count int
	err := db.QueryRowContext(ctx, `SELECT count(*) FROM nyabot_global_messages
		WHERE session_id=? AND time>? AND time<?`, group, Stamp(after), Stamp(before)).Scan(&count)
	if err != nil || count == 0 {
		return count, nil, err
	}
	if read.After(after) {
		after = read
	}
	rows, err := db.QueryContext(ctx, `SELECT msg_id,user_id,user_name,kind,reply_to,parts,recall_note,cast(time as text),to_me
		FROM nyabot_global_messages WHERE session_id=? AND time>? AND time<? AND to_me=1
		ORDER BY time DESC,id DESC LIMIT 5`, group, Stamp(after), Stamp(before))
	if err != nil {
		return 0, nil, err
	}
	calls, err := readMessages(rows, 0, 0)
	slices.Reverse(calls)
	return count, calls, err
}

// MessageBatch 按时间正序读取一段消息，可限制条数和总字符数，但不拆开同一时刻的消息。
func MessageBatch(ctx context.Context, db *sql.DB, group, after, before string, limit, chars int) ([]messages.Message, error) {
	query := `SELECT msg_id,user_id,user_name,kind,reply_to,parts,recall_note,cast(time as text),to_me
		FROM nyabot_global_messages WHERE session_id=? AND time>?`
	args := []any{group, after}
	if before != "" {
		query += " AND time<?"
		args = append(args, before)
	}
	rows, err := db.QueryContext(ctx, query+" ORDER BY time,id", args...)
	if err != nil {
		return nil, err
	}
	return readMessages(rows, limit, chars)
}

func readMessages(rows *sql.Rows, limit, chars int) ([]messages.Message, error) {
	defer rows.Close()
	var out []messages.Message
	size := 0
	for rows.Next() {
		var m messages.Message
		var rawParts, stamp string
		if err := rows.Scan(&m.ID, &m.User, &m.Name, &m.Kind, &m.ReplyID, &rawParts, &m.RecallNote, &stamp, &m.ToMe); err != nil {
			return nil, err
		}
		parts, err := messages.UnmarshalParts(rawParts)
		if err != nil {
			return nil, err
		}
		m.Parts = parts
		parsed, err := ParseTime(stamp)
		if err != nil {
			return nil, err
		}
		// 进度只存时间，边界同一时刻的消息必须一起提交。
		if chars > 0 {
			size += utf8.RuneCountInString(m.Render())
		}
		full := limit > 0 && len(out) >= limit || chars > 0 && size > chars
		if full && len(out) > 0 && !parsed.Equal(out[len(out)-1].Time) {
			break
		}
		m.Time = parsed
		out = append(out, m)
	}
	return out, rows.Err()
}

// Original 从全局消息表读取原始消息记录；找不到时返回 false。
func Original(db *sql.DB, group, id string) (messages.Message, bool, error) {
	var m messages.Message
	var rawParts string
	err := db.QueryRow(`SELECT user_id,user_name,kind,reply_to,parts,recall_note
		FROM nyabot_global_messages WHERE session_id=? AND msg_id=?`, group, id).
		Scan(&m.User, &m.Name, &m.Kind, &m.ReplyID, &rawParts, &m.RecallNote)
	if errors.Is(err, sql.ErrNoRows) {
		return m, false, nil
	}
	if err != nil {
		return m, false, err
	}
	parts, err := messages.UnmarshalParts(rawParts)
	if err != nil {
		return m, false, err
	}
	m.Parts = parts
	return m, true, nil
}
