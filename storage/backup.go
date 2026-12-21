package storage

import (
	"archive/zip"
	"database/sql"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/rs/zerolog/log"

	"autochat/plugins/nyaturingtest/config"
)

var backupLock sync.Mutex

// Backup 生成数据库一致性快照并连同媒体文件打包为 zip，只保留最新备份，随后清理过期历史消息和用量。
func Backup(db *sql.DB, dir string) error {
	backupLock.Lock()
	defer backupLock.Unlock()
	if err := os.MkdirAll(config.BackupDir, 0700); err != nil {
		return err
	}
	stage, err := os.MkdirTemp(config.BackupDir, ".snapshot-")
	if err != nil {
		return err
	}
	defer func() {
		if err := os.RemoveAll(stage); err != nil {
			log.Warn().Err(err).Msg("清理备份临时目录失败")
		}
	}()
	snapshot := filepath.Join(stage, "nyabot.sqlite")
	if _, err = db.Exec(`VACUUM INTO ?`, snapshot); err != nil {
		return err
	}
	archive := filepath.Join(stage, "backup.zip")
	out, err := os.OpenFile(archive, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	writer := zip.NewWriter(out)
	err = filepath.WalkDir(dir, func(path string, entry fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if entry.IsDir() || !entry.Type().IsRegular() {
			return nil
		}
		name, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		if name == "nyabot.sqlite" {
			path = snapshot
		}
		if strings.HasPrefix(name, "nyabot.sqlite-") {
			return nil
		}
		switch strings.ToLower(filepath.Ext(path)) {
		case ".ttf", ".otf", ".ttc":
			return nil
		}
		file, err := os.Open(path)
		if err != nil {
			return err
		}
		dst, err := writer.Create(filepath.ToSlash(name))
		if err == nil {
			_, err = io.Copy(dst, file)
		}
		return errors.Join(err, file.Close())
	})
	if err = errors.Join(err, writer.Close(), out.Close()); err != nil {
		return err
	}
	now := time.Now()
	dest := filepath.Join(config.BackupDir, now.Format("nyabot_backup_20060102_150405.zip"))
	if err = os.Rename(archive, dest); err != nil {
		return err
	}
	old, err := filepath.Glob(filepath.Join(config.BackupDir, "nyabot_backup_*.zip"))
	if err != nil {
		log.Error().Err(err).Msg("查找旧备份失败")
	}
	for _, name := range old {
		if name != dest {
			if err := os.Remove(name); err != nil {
				log.Error().Err(err).Msg("删除旧备份失败")
			}
		}
	}
	// 清理失败不影响已完成的备份和随后执行的重置。
	if _, err = db.Exec(`DELETE FROM nyabot_global_messages WHERE time<?`, Stamp(now.AddDate(0, 0, -180))); err != nil {
		log.Warn().Err(err).Msg("清理过期全局消息失败")
	}
	if _, err = db.Exec(`DELETE FROM nyabot_token_usage WHERE timestamp<?`, Stamp(now.AddDate(0, 0, -90))); err != nil {
		log.Warn().Err(err).Msg("清理过期 token 用量失败")
	}
	return nil
}
