package storage

import (
	"database/sql"
	_ "embed"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"time"

	"github.com/rs/zerolog/log"

	_ "modernc.org/sqlite"
)

//go:embed schema.sql
var schema string

const Layout = "2006-01-02 15:04:05.000000"

func Stamp(t time.Time) string { return t.Local().Format(Layout) }

func Open(dir string) (*sql.DB, error) {
	if err := os.MkdirAll(dir, 0750); err != nil {
		return nil, err
	}
	file, err := filepath.Abs(filepath.Join(dir, "nyabot.sqlite"))
	if err != nil {
		return nil, err
	}
	uri := url.URL{Scheme: "file", Path: file}
	db, err := sql.Open("sqlite", uri.String()+"?_pragma=busy_timeout(5000)&_pragma=foreign_keys(1)&_pragma=journal_mode(WAL)")
	if err != nil {
		return nil, err
	}
	// 将写入串行化，事务内所有操作使用同一个 tx。
	db.SetMaxOpenConns(1)
	err = Write(db, func(tx *sql.Tx) error {
		_, err := tx.Exec(schema)
		return err
	})
	if err != nil {
		if closeErr := db.Close(); closeErr != nil {
			log.Error().Err(closeErr).Msg("关闭数据库失败")
		}
		return nil, fmt.Errorf("打开 %s: %w", file, err)
	}
	return db, nil
}

func Write(db *sql.DB, fn func(*sql.Tx) error) error {
	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer func() {
		if err := tx.Rollback(); err != nil && err != sql.ErrTxDone {
			log.Error().Err(err).Msg("回滚事务失败")
		}
	}()
	if err := fn(tx); err != nil {
		return err
	}
	return tx.Commit()
}

type Usage struct {
	Prompt, Completion, Hit, Reasoning int64
	Finish                             string
}

func RecordUsage(db *sql.DB, group, model string, u Usage) error {
	now := time.Now()
	miss := u.Prompt - u.Hit
	return Write(db, func(tx *sql.Tx) error {
		_, err := tx.Exec(`
			INSERT INTO nyabot_token_usage (
				session_id, model_name, timestamp, prompt_tokens, completion_tokens,
				prompt_cache_hit_tokens, prompt_cache_miss_tokens, reasoning_tokens, finish_reason
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
			group, model, Stamp(now), u.Prompt, u.Completion, u.Hit, miss, u.Reasoning, u.Finish)
		if err != nil {
			return err
		}
		_, err = tx.Exec(`
			INSERT INTO nyabot_daily_token_usage (
				day, session_id, model_name, prompt_tokens, completion_tokens,
				prompt_cache_hit_tokens, prompt_cache_miss_tokens, reasoning_tokens, request_count
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
			ON CONFLICT(day, session_id, model_name) DO UPDATE SET
				prompt_tokens = prompt_tokens + excluded.prompt_tokens,
				completion_tokens = completion_tokens + excluded.completion_tokens,
				prompt_cache_hit_tokens = prompt_cache_hit_tokens + excluded.prompt_cache_hit_tokens,
				prompt_cache_miss_tokens = prompt_cache_miss_tokens + excluded.prompt_cache_miss_tokens,
				reasoning_tokens = reasoning_tokens + excluded.reasoning_tokens,
				request_count = request_count + 1`,
			now.Format(time.DateOnly), group, model, u.Prompt, u.Completion, u.Hit, miss, u.Reasoning)
		return err
	})
}
