package memory

import (
	"cmp"
	"database/sql"
	"fmt"
	"log"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/tidwall/gjson"

	"hakubot-autochat/plugins/nyaturingtest/messages"
	"hakubot-autochat/plugins/nyaturingtest/storage"
)

var Kinds = map[string]string{
	"matter": "ta的事", "state": "ta的状况", "promise": "你答应ta的",
	"recommend": "ta安利给你的", "group": "群里约好的",
}

type ThreadItem struct {
	Ref     string `json:"ref"`
	Who     string `json:"who"`
	Kind    string `json:"kind"`
	Content string `json:"content"`
	Said    string `json:"said"`
	Due     string `json:"due,omitempty"`
	User    string `json:"-"`
}

type Threads struct {
	Since string
	Items []ThreadItem
	ids   map[string]string
}

func OpenThreads(db *sql.DB, group string, batch []messages.Message, all bool) (Threads, error) {
	out := Threads{Items: []ThreadItem{}, ids: map[string]string{}}
	users := map[string]bool{"": true}
	for _, m := range batch {
		users[m.User] = true
	}
	now := storage.Stamp(time.Now())
	rows, err := db.Query(`SELECT id,kind,user_id,user_name,content,coalesce(due,''),substr(created_at,1,10)
		FROM nyabot_threads WHERE session_id=? AND forget_at>? AND (? OR ask_from<=?) ORDER BY CASE WHEN ? THEN created_at ELSE forget_at END`, group, now, all, now, all)
	if err != nil {
		return out, err
	}
	defer rows.Close()
	for rows.Next() {
		var id, kind, user, name, text, due, said string
		if err := rows.Scan(&id, &kind, &user, &name, &text, &due, &said); err != nil {
			return out, err
		}
		if batch != nil && !users[user] {
			continue
		}
		ref := fmt.Sprintf("t%d", len(out.Items)+1)
		item := ThreadItem{Ref: ref, Who: cmp.Or(name, "全群"), Kind: Kinds[kind], Content: text, Said: said[5:], User: user}
		if kind == "recommend" && (out.Since == "" || said < out.Since) {
			out.Since = said
		}
		if len(due) == 8 {
			item.Due = due[4:6] + "-" + due[6:]
		}
		out.Items = append(out.Items, item)
		out.ids[ref] = id
		if len(out.Items) == 10 {
			break
		}
	}
	return out, rows.Err()
}

func (threads Threads) Close(tx *sql.Tx, refs gjson.Result) error {
	if !refs.IsArray() {
		return nil
	}
	for _, ref := range refs.Array() {
		if id := threads.ids[ref.Str]; id != "" {
			if _, err := tx.Exec(`DELETE FROM nyabot_threads WHERE id=?`, id); err != nil {
				return err
			}
		}
	}
	return nil
}

func threadDates(kind, due string, said time.Time) (string, time.Time, time.Time) {
	day := time.Date(said.Year(), said.Month(), said.Day(), 0, 0, 0, 0, time.Local)
	if due != "" && kind != "state" {
		for year := said.Year(); year <= said.Year()+1; year++ {
			t, err := time.ParseInLocation(time.DateOnly, fmt.Sprintf("%04d-%s", year, due), time.Local)
			if err != nil {
				log.Print(err)
				break
			}
			if t.Before(day) {
				continue
			}
			if t.After(day.AddDate(0, 0, 60)) {
				break
			}
			days := 8
			if kind == "group" {
				days = 3
			}
			return t.Format("20060102"), t, t.AddDate(0, 0, days)
		}
	}
	switch kind {
	case "state":
		return "", day.AddDate(0, 0, 1), said.AddDate(0, 0, 3)
	case "promise":
		return "", said, said.AddDate(0, 0, 14)
	case "recommend":
		return "", day.AddDate(0, 0, 1), said.AddDate(0, 0, 14)
	default:
		return "", said.AddDate(0, 0, 2), said.AddDate(0, 0, 30)
	}
}

func addThreads(tx *sql.Tx, group, bot string, batch []messages.Message, items gjson.Result) error {
	if !items.IsArray() {
		return nil
	}
	names := map[string]string{}
	for _, m := range batch {
		if m.Name != bot && m.User != messages.GroupBot {
			names[m.User] = m.Name
		}
	}
	for _, v := range items.Array() {
		kind, text := strings.TrimSpace(v.Get("kind").Str), strings.TrimSpace(v.Get("content").Str)
		src := sources(v, batch)
		if Kinds[kind] == "" || len(src) == 0 || utf8.RuneCountInString(text) < 6 {
			continue
		}
		user := strings.TrimSpace(v.Get("user_id").String())
		if kind == "group" {
			user = ""
		} else if names[user] == "" {
			continue
		}
		said := src[0].Time
		due, ask, forget := threadDates(kind, v.Get("due").Str, said)
		if kind == "group" && due == "" {
			continue
		}
		var ids []string
		for _, m := range src {
			if !slices.Contains(ids, m.ID) {
				ids = append(ids, m.ID)
			}
		}
		_, err := tx.Exec(`INSERT INTO nyabot_threads(id,kind,user_id,user_name,content,due,ask_from,forget_at,
			source_msg_ids,created_at,session_id) VALUES(?,?,?,?,?,nullif(?,''),?,?,?,?,?)`,
			uuid.NewString(), kind, user, names[user], text, due, storage.Stamp(ask), storage.Stamp(forget),
			strings.Join(ids, " "), storage.Stamp(said), group)
		if err != nil {
			return err
		}
	}
	return nil
}
