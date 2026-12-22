package memory

import (
	"cmp"
	"database/sql"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/storage"
)

// Kinds 把待办事项类型映射为给模型和群友看的中文标签。
var Kinds = map[string]string{
	"matter": "ta的事", "state": "ta的状况", "promise": "你答应ta的",
	"recommend": "ta安利给你的", "group": "群里约好的",
}

// ThreadItem 是一条待跟进事项在提示词里使用的表示。
type ThreadItem struct {
	Ref     string `json:"ref"`
	Who     string `json:"who"`
	Kind    string `json:"kind"`
	Content string `json:"content"`
	Said    string `json:"said"`
	Due     string `json:"due,omitempty"`
	User    string `json:"-"`
}

// Threads 是一次查询得到的待跟进事项集合，ids 保存对外引用编号到数据库 ID 的映射。
type Threads struct {
	Since string
	Items []ThreadItem
	ids   map[string]string
}

// OpenThreads 读取群内尚未过期的事项；filterByBatch 为真时仅保留 batch 中的用户和全群事项，为假时查询全群；all 为真时包含尚未到期提醒的事项。
func OpenThreads(db *sql.DB, group string, batch []messages.Message, filterByBatch, all bool) (Threads, error) {
	out := Threads{Items: []ThreadItem{}, ids: map[string]string{}}
	var users map[string]bool
	if filterByBatch {
		users = map[string]bool{"": true}
		for _, m := range batch {
			users[m.User] = true
		}
	}
	now := storage.Stamp(time.Now())
	rows, err := db.Query(`SELECT id,kind,user_id,user_name,content,coalesce(due,''),substr(created_at,1,10)
		FROM nyabot_threads WHERE session_id=? AND forget_at>? AND (? OR ask_from<=?) ORDER BY CASE WHEN ? THEN created_at ELSE forget_at END,id`, group, now, all, now, all)
	if err != nil {
		return out, err
	}
	defer rows.Close()
	for rows.Next() {
		var id, kind, user, name, text, due, said string
		if err := rows.Scan(&id, &kind, &user, &name, &text, &due, &said); err != nil {
			return out, err
		}
		if filterByBatch && !users[user] {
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

// Close 在事务里删除模型标记为已完成的待跟进事项。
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
			t, err := time.ParseInLocation("2006-1-2", fmt.Sprintf("%04d-%s", year, due), time.Local)
			if err != nil {
				log.Warn().Err(err).Msg("解析日程日期失败")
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
		if m.User != "" && m.Name != bot && m.User != messages.GroupBot {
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
		} else if _, ok := names[user]; !ok {
			continue
		}
		said := src[0].Time
		due, ask, forget := threadDates(kind, strings.TrimSpace(v.Get("due").Str), said)
		if kind == "group" && due == "" {
			continue
		}
		_, err := tx.Exec(`INSERT INTO nyabot_threads(id,kind,user_id,user_name,content,due,ask_from,forget_at,
			source_msg_ids,created_at,session_id) VALUES(?,?,?,?,?,nullif(?,''),?,?,?,?,?)`,
			uuid.NewString(), kind, user, names[user], text, due, storage.Stamp(ask), storage.Stamp(forget),
			sourceIDs(src), storage.Stamp(time.Now()), group)
		if err != nil {
			return err
		}
	}
	return nil
}
