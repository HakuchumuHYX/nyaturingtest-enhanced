package webconsole

import (
	"bytes"
	"compress/gzip"
	"database/sql"
	"fmt"
	"log"
	"net/url"
	"path/filepath"
	"strings"
	"time"
)

type entry struct {
	query string
	args  []any
}

type Store struct {
	queue chan entry
	done  chan struct{}
}

func Open(path string) *Store {
	if path == "" {
		log.Print("未设置 webconsole_db，跳过历史记录")
		return nil
	}
	file, err := filepath.Abs(path)
	if err != nil {
		log.Print(err)
		return nil
	}
	uri := url.URL{Scheme: "file", Path: file}
	db, err := sql.Open("sqlite", uri.String()+"?mode=rw&_pragma=busy_timeout(5000)")
	if err != nil {
		log.Print(err)
		return nil
	}
	db.SetMaxOpenConns(1)
	for _, table := range []string{"autochat_llm_calls", "autochat_looks", "autochat_maintenance_runs", "diagnostic_logs"} {
		if _, err := db.Exec("SELECT 1 FROM " + table + " LIMIT 0"); err != nil {
			log.Printf("WebConsole 无法读取 %s: %v", table, err)
			if err := db.Close(); err != nil {
				log.Print(err)
			}
			return nil
		}
	}
	s := &Store{queue: make(chan entry, 256), done: make(chan struct{})}
	go func() {
		defer close(s.done)
		failed := false
		for row := range s.queue {
			_, err := db.Exec(row.query, row.args...)
			if err != nil && !failed {
				log.Printf("WebConsole 写入失败: %v", err)
			}
			if err == nil && failed {
				log.Print("WebConsole 写入恢复")
			}
			failed = err != nil
		}
		if err := db.Close(); err != nil {
			log.Print(err)
		}
	}()
	return s
}

func (s *Store) Close() {
	if s != nil {
		close(s.queue)
		<-s.done
	}
}

func (s *Store) Record(query string, args ...any) {
	if s == nil {
		return
	}
	select {
	case s.queue <- entry{query, args}:
	default:
		log.Print("WebConsole 写入队列已满，跳过本次统计")
	}
}

func (s *Store) Warningf(format string, args ...any) {
	text := fmt.Sprintf(format, args...)
	log.Print(text)
	s.Diagnostic("WARNING", text)
}

func (s *Store) Diagnostic(level, message string) {
	if s == nil {
		return
	}
	var compressed bytes.Buffer
	writer := gzip.NewWriter(&compressed)
	if _, err := writer.Write([]byte(message)); err != nil {
		log.Print(err)
		return
	}
	if err := writer.Close(); err != nil {
		log.Print(err)
		return
	}
	text := []rune(message)
	s.Record(`INSERT INTO diagnostic_logs(created_at_ms,level,logger_name,plugin_name,message_summary,full_log_gzip)
		VALUES(?,?,'nyaturingtest','nyaturingtest',?,?)`, time.Now().UnixMilli(), level, string(text[:min(2000, len(text))]), compressed.Bytes())
}

func (s *Store) Call(endpoint, model, group string, start time.Time, err error) {
	var kind any
	if err != nil {
		kind, _, _ = strings.Cut(err.Error(), ":")
		s.Diagnostic("ERROR", fmt.Sprintf("%s 调用失败（%s）: %v", endpoint, kind, err))
	}
	s.Record(`INSERT INTO autochat_llm_calls(created_at_ms,endpoint,model,session_id,ok,latency_ms,error_type)
		VALUES(?,?,?,?,?,?,?)`, time.Now().UnixMilli(), endpoint, model, group, err == nil, time.Since(start).Milliseconds(), kind)
}
