package storage

import (
	"database/sql"
	"errors"
	"slices"
	"time"

	"hakubot-autochat/plugins/nyaturingtest/messages"
)

type State struct {
	Preset, Summary, Notes        string
	Life, Layer                   string
	Read, Climbed, Spoke, Updated time.Time
	Mood                          [3]float64
}

func ParseTime(value string) (time.Time, error) {
	if value == "" {
		return time.Time{}, nil
	}
	return time.ParseInLocation(time.DateTime, value, time.Local)
}

func Load(db *sql.DB, group string) (State, error) {
	var s State
	var read, climbed, spoke, updated string
	err := db.QueryRow(`
		SELECT s.preset, s.chat_summary, s.group_notes, s.valence, s.arousal, s.dominance,
			coalesce(s.last_read_time,''), coalesce(s.climbed_until,''), coalesce(s.last_speak_time,''),
			coalesce(s.emotion_updated_at,''), coalesce(l.text,''), coalesce(g.text,'')
		FROM nyabot_sessions s LEFT JOIN nyabot_persona_life l ON l.preset=s.preset
		LEFT JOIN nyabot_persona_group g ON g.session_id=s.id AND g.preset=s.preset WHERE s.id=?`, group).
		Scan(&s.Preset, &s.Summary, &s.Notes, &s.Mood[0], &s.Mood[1], &s.Mood[2], &read, &climbed, &spoke, &updated, &s.Life, &s.Layer)
	if err != nil {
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

func Enable(db *sql.DB, group, preset string) error {
	return Write(db, func(tx *sql.Tx) error {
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
	})
}

func Reset(db *sql.DB, group string) error {
	return Write(db, func(tx *sql.Tx) error {
		for _, table := range []string{"memories", "user_profiles", "global_messages", "persona_group", "threads"} {
			if _, err := tx.Exec("DELETE FROM nyabot_"+table+" WHERE session_id=?", group); err != nil {
				return err
			}
		}
		_, err := tx.Exec(`UPDATE nyabot_sessions SET valence=0,arousal=0.3,dominance=0,emotion_updated_at=?,
			chat_summary='',group_notes='',last_read_time=NULL,last_speak_time=NULL,climbed_until=NULL,
			notes_summarized_until=NULL,episodes_until=NULL WHERE id=?`, Stamp(time.Now()), group)
		return err
	})
}

func SaveMessage(db *sql.DB, group string, m messages.Message) error {
	_, err := db.Exec(`INSERT INTO nyabot_global_messages(session_id,msg_id,user_id,user_name,content,time,to_me)
		VALUES (?,?,?,?,?,?,?) ON CONFLICT(session_id,msg_id) DO UPDATE SET
		content=excluded.content, user_name=excluded.user_name, user_id=excluded.user_id,
		time=excluded.time, to_me=excluded.to_me`, group, m.ID, m.User, m.Name, m.Content, Stamp(m.Time), m.ToMe)
	return err
}

func History(db *sql.DB, group string, before time.Time, limit int) ([]messages.Message, error) {
	rows, err := db.Query(`SELECT msg_id,user_id,user_name,content,cast(time as text),to_me
		FROM nyabot_global_messages WHERE session_id=? AND time<? ORDER BY time DESC,id DESC LIMIT ?`, group, Stamp(before), limit)
	if err != nil {
		return nil, err
	}
	items, err := readMessages(rows)
	slices.Reverse(items)
	return items, err
}

func Between(db *sql.DB, group string, after, before time.Time) ([]messages.Message, error) {
	rows, err := db.Query(`SELECT msg_id,user_id,user_name,content,cast(time as text),to_me
		FROM nyabot_global_messages WHERE session_id=? AND time>? AND time<? ORDER BY time,id`,
		group, Stamp(after), Stamp(before))
	if err != nil {
		return nil, err
	}
	return readMessages(rows)
}

func readMessages(rows *sql.Rows) ([]messages.Message, error) {
	defer rows.Close()
	var out []messages.Message
	for rows.Next() {
		var m messages.Message
		var stamp string
		if err := rows.Scan(&m.ID, &m.User, &m.Name, &m.Content, &stamp, &m.ToMe); err != nil {
			return nil, err
		}
		parsed, err := ParseTime(stamp)
		if err != nil {
			return nil, err
		}
		m.Time = parsed
		m.OwnText = m.Content
		out = append(out, m)
	}
	return out, rows.Err()
}

func Original(db *sql.DB, group, id string) (messages.Message, bool, error) {
	var m messages.Message
	err := db.QueryRow(`SELECT user_id,user_name,content FROM nyabot_global_messages WHERE session_id=? AND msg_id=?`, group, id).
		Scan(&m.User, &m.Name, &m.Content)
	if errors.Is(err, sql.ErrNoRows) {
		return m, false, nil
	}
	return m, err == nil, err
}
