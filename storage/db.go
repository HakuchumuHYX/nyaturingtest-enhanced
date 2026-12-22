// Package storage 封装 SQLite 持久化：数据库初始化、事务、会话状态、消息历史和 Token 用量。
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

// Layout 是数据库中时间字符串的固定格式。
const Layout = "2006-01-02 15:04:05.000000"

// Stamp 把时间转换为本地时区的数据库时间字符串。
func Stamp(t time.Time) string { return t.Local().Format(Layout) }

// SQLiteDSN 把本地文件路径转换为带查询参数的 SQLite file: URI。
func SQLiteDSN(path, query string) (string, error) {
	file, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	uri := url.URL{Scheme: "file", Path: file, RawQuery: query}
	return uri.String(), nil
}

// Open 打开或创建数据目录下的 nyabot.sqlite，应用 WAL 和外键配置并执行内嵌建表脚本。
func Open(dir string) (*sql.DB, error) {
	if err := os.MkdirAll(dir, 0750); err != nil {
		return nil, err
	}
	file := filepath.Join(dir, "nyabot.sqlite")
	dsn, err := SQLiteDSN(file, "_pragma=busy_timeout(5000)&_pragma=foreign_keys(1)&_pragma=journal_mode(WAL)")
	if err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite", dsn)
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

// Write 在事务中执行 fn，成功提交，失败回滚并记录回滚错误。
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

// Usage 是一次模型调用的 Token 用量明细。
type Usage struct {
	Prompt, Completion, Hit, Reasoning int64
	Finish                             string
}

// RecordUsage 在同一事务里写入单次调用明细并累加当日按群、按模型的用量汇总。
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
