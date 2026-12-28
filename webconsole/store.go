// Package webconsole 异步写入 WebConsole 的调用记录、看群决策和诊断日志。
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
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"

	"github.com/rs/zerolog/log"

	"autochat/plugins/nyaturingtest/storage"
)

type entry struct {
	query string
	args  []any
}

// Store 用单条后台队列串行写库；未配置或初始化失败时可为 nil，各方法按 nil 安全跳过。
type Store struct {
	queue   chan entry
	done    chan struct{}
	cancel  context.CancelFunc
	mu      sync.Mutex
	closed  bool
	dropped int
	pending atomic.Int64
}

// Open 打开现有 WebConsole 数据库并校验所需数据表；路径为空或失败时返回 nil 禁用记录。
func Open(path string) *Store {
	if path == "" {
		log.Info().Msg("未设置 webconsole_db，跳过历史记录")
		return nil
	}
	dsn, err := storage.SQLiteDSN(path, "mode=rw&_pragma=busy_timeout(5000)&_pragma=synchronous(NORMAL)")
	if err != nil {
		log.Error().Err(err).Msg("WebConsole 数据库路径无效")
		return nil
	}
	db, err := sql.Open("sqlite", dsn)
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

// Close 停止接收新记录，等待队列写完最多 5 秒后取消后台写入。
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

// Record 非阻塞地投递一条写库语句；队列满时跳过并累计丢弃数量。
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

// Warningf 输出警告日志并写入一条 WARNING 级诊断记录。
func (s *Store) Warningf(format string, args ...any) {
	text := fmt.Sprintf(format, args...)
	log.Warn().Msg(text)
	s.diagnostic("WARNING", text)
}

// Diagnostic 写入一条带调用来源和 gzip 全文的诊断记录。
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
	s.Record(`INSERT INTO diagnostic_logs(created_at_ms,level,logger_name,plugin_name,message_summary,full_log_gzip)
		VALUES(?,?,?,'nyaturingtest',?,?)`, now.UnixMilli(), level, name, prefix(message, 2000), compressed.Bytes())
}

// CallError 把失败归类为固定分类供统计使用，原始错误保留用于诊断。
type CallError struct {
	Kind string
	Err  error
}

// Error 返回分类和原始错误信息。
func (e *CallError) Error() string { return e.Kind + ": " + e.Err.Error() }

// Unwrap 支持 errors.Is/As 检查底层错误。
func (e *CallError) Unwrap() error { return e.Err }

// HTTPError 按 HTTP 状态码构造限流、服务端错误或一般 API 错误分类，并附带截断后的上游响应摘要。
func HTTPError(status int, body string) *CallError {
	kind := "api_error"
	if status == 429 {
		kind = "rate_limit"
	} else if status >= 500 {
		kind = "server_error"
	}
	msg := fmt.Sprintf("HTTP %d", status)
	if detail := strings.Join(strings.Fields(body), " "); detail != "" {
		msg += ": " + limitText(detail, 300)
	}
	return &CallError{Kind: kind, Err: errors.New(msg)}
}

// ErrorKind 把任意错误归类为统计用的错误类型字符串。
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
	case errors.Is(err, context.DeadlineExceeded), errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF), errors.As(err, &network):
		return "network_error"
	default:
		return "invalid_response"
	}
}

// Call 记录一次模型或外部服务调用，失败时同时写入诊断详情；主动取消不计入失败统计。
func (s *Store) Call(endpoint, model, group string, start time.Time, err error) {
	if s == nil || errors.Is(err, context.Canceled) {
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

func prefix(s string, limit int) string {
	if limit <= 0 {
		return ""
	}
	count := 0
	for i := range s {
		if count == limit {
			return s[:i]
		}
		count++
	}
	return s
}

func limitText(s string, limit int) string {
	if limit <= 0 {
		return ""
	}
	count := 0
	cut := -1
	for i := range s {
		if count == limit-1 {
			cut = i
		}
		if count == limit {
			return strings.TrimRightFunc(s[:cut], unicode.IsSpace) + "…"
		}
		count++
	}
	return s
}
