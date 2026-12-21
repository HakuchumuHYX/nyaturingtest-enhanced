package webconsole

import (
	"bytes"
	"compress/gzip"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"io"
	"net"
	"net/url"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"github.com/rs/zerolog/log"
)

type entry struct {
	query string
	args  []any
}

type Store struct {
	queue   chan entry
	done    chan struct{}
	cancel  context.CancelFunc
	mu      sync.Mutex
	closed  bool
	dropped int
	pending atomic.Int64
}

func Open(path string) *Store {
	if path == "" {
		log.Info().Msg("未设置 webconsole_db，跳过历史记录")
		return nil
	}
	file, err := filepath.Abs(path)
	if err != nil {
		log.Error().Err(err).Msg("WebConsole 数据库路径无效")
		return nil
	}
	uri := url.URL{Scheme: "file", Path: file}
	db, err := sql.Open("sqlite", uri.String()+"?mode=rw&_pragma=busy_timeout(5000)&_pragma=synchronous(NORMAL)")
	if err != nil {
		log.Error().Err(err).Msg("WebConsole 打开数据库失败")
		return nil
	}
	db.SetMaxOpenConns(1)
	for _, table := range []string{"autochat_llm_calls", "autochat_looks", "autochat_maintenance_runs", "diagnostic_logs"} {
		if _, err := db.Exec("SELECT 1 FROM " + table + " LIMIT 0"); err != nil {
			log.Error().Err(err).Str("table", table).Msg("WebConsole 无法读取数据表")
			if err := db.Close(); err != nil {
				log.Error().Err(err).Msg("WebConsole 关闭数据库失败")
			}
			return nil
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	s := &Store{cancel: cancel, queue: make(chan entry, 256), done: make(chan struct{})}
	go func() {
		defer close(s.done)
		failed := false
		for row := range s.queue {
			if ctx.Err() != nil {
				break
			}
			_, err := db.ExecContext(ctx, row.query, row.args...)
			s.pending.Add(-1)
			if ctx.Err() != nil {
				break
			}
			if err != nil && !failed {
				log.Warn().Err(err).Msg("WebConsole 写入失败")
			}
			if err == nil && failed {
				log.Info().Msg("WebConsole 写入恢复")
			}
			failed = err != nil
		}
		if err := db.Close(); err != nil {
			log.Error().Err(err).Msg("WebConsole 关闭数据库失败")
		}
	}()
	return s
}

func (s *Store) Close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	if !s.closed {
		s.closed = true
		close(s.queue)
		s.reportDrops()
	}
	s.mu.Unlock()
	defer s.cancel()
	select {
	case <-s.done:
	case <-time.After(5 * time.Second):
		log.Warn().Int64("pending", s.pending.Load()).Msg("WebConsole 退出等待超时")
	}
}

// 队列自身的错误只走本地日志，避免递归写库。
func (s *Store) reportDrops() {
	if s.dropped > 0 {
		log.Warn().Int("dropped", s.dropped).Msg("WebConsole 队列累计跳过记录")
		s.dropped = 0
	}
}

func (s *Store) Record(query string, args ...any) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.pending.Add(1)
	select {
	case s.queue <- entry{query, args}:
		s.reportDrops()
	default:
		s.pending.Add(-1)
		if s.dropped == 0 {
			log.Warn().Msg("WebConsole 写入队列已满")
		}
		s.dropped++
	}
}

func (s *Store) Warningf(format string, args ...any) {
	text := fmt.Sprintf(format, args...)
	log.Warn().Msg(text)
	s.diagnostic("WARNING", text)
}

func (s *Store) Diagnostic(level, message string) {
	s.diagnostic(level, message)
}

func (s *Store) diagnostic(level, message string) {
	if s == nil {
		return
	}
	now := time.Now()
	_, file, line, _ := runtime.Caller(2)
	source := filepath.Base(filepath.Dir(file))
	name := "nyaturingtest"
	if source != name {
		name += "." + source
	}
	full := fmt.Sprintf("%s | %s | %s:%d | %s", now.Format("2006-01-02 15:04:05.000"), level, filepath.Base(file), line, message)
	var compressed bytes.Buffer
	writer := gzip.NewWriter(&compressed)
	if _, err := writer.Write([]byte(full)); err != nil {
		log.Error().Err(err).Msg("WebConsole 压缩诊断日志失败")
		return
	}
	if err := writer.Close(); err != nil {
		log.Error().Err(err).Msg("WebConsole 压缩诊断日志失败")
		return
	}
	text := []rune(message)
	s.Record(`INSERT INTO diagnostic_logs(created_at_ms,level,logger_name,plugin_name,message_summary,full_log_gzip)
		VALUES(?,?,?,'nyaturingtest',?,?)`, now.UnixMilli(), level, name, string(text[:min(2000, len(text))]), compressed.Bytes())
}

// 调用统计使用固定分类，详细原因只用于诊断。
type CallError struct {
	Kind string
	Err  error
}

func (e *CallError) Error() string { return e.Kind + ": " + e.Err.Error() }
func (e *CallError) Unwrap() error { return e.Err }

func HTTPError(status int) *CallError {
	kind := "api_error"
	if status == 429 {
		kind = "rate_limit"
	} else if status >= 500 {
		kind = "server_error"
	}
	return &CallError{Kind: kind, Err: fmt.Errorf("HTTP %d", status)}
}

func ErrorKind(err error) string {
	var call *CallError
	var network net.Error
	switch {
	case err == nil:
		return ""
	case errors.As(err, &call):
		return call.Kind
	case errors.Is(err, context.Canceled):
		return "cancelled"
	case errors.Is(err, context.DeadlineExceeded), errors.Is(err, io.ErrUnexpectedEOF), errors.As(err, &network):
		return "network_error"
	default:
		return "invalid_response"
	}
}

func (s *Store) Call(endpoint, model, group string, start time.Time, err error) {
	if s == nil {
		return
	}
	now := time.Now()
	var kind any
	if err != nil {
		kind = ErrorKind(err)
		s.diagnostic("ERROR", fmt.Sprintf("%s 调用失败（%s）: %v", endpoint, kind, err))
	}
	s.Record(`INSERT INTO autochat_llm_calls(created_at_ms,endpoint,model,session_id,ok,latency_ms,error_type)
		VALUES(?,?,?,NULLIF(?,''),?,?,?)`, now.UnixMilli(), endpoint, model, group, err == nil, now.Sub(start).Milliseconds(), kind)
}
