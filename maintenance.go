package nyaturingtest

import (
	"encoding/json"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/rs/zerolog/log"

	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/persona"
	"autochat/plugins/nyaturingtest/storage"
)

func (p *Plugin) maintain() {
	start := time.Now()
	p.mu.RLock()
	sessions := maps.Clone(p.sessions)
	p.mu.RUnlock()
	groups := map[string][]persona.Group{}
	failures := []string{}
	groupStats := map[string]memory.DigestStats{}
	personaStats := map[string]*persona.GrowthStats{}
	record := func(err error) {
		if err != nil {
			log.Error().Err(err).Msg("定时维护失败")
			p.Store.Diagnostic("ERROR", err.Error())
			failures = append(failures, err.Error())
		}
	}
	for _, id := range slices.Sorted(maps.Keys(sessions)) {
		s := sessions[id]
		if s.Role.Name == "" {
			continue
		}
		preset := s.Snapshot().Preset
		groups[preset] = append(groups[preset], persona.Group{ID: id, Context: s.Context()})
		stats, err := s.Maintain()
		groupStats[id] = stats
		record(err)
	}
	roles := config.Presets()
	for preset, list := range groups {
		if role, ok := roles[preset]; ok {
			stats := &persona.GrowthStats{}
			personaStats[preset] = stats
			record(p.Timeline.Grow(p.ctx, preset, role, list, stats))
			record(p.Timeline.RefreshFeed(p.ctx, preset, role, stats))
		}
	}
	stamp := storage.Stamp(time.Now())
	remove := func(query string) *int64 {
		result, err := p.DB.ExecContext(p.ctx, query, stamp)
		if err != nil {
			record(err)
			return nil
		}
		n, err := result.RowsAffected()
		if err != nil {
			record(err)
			return nil
		}
		return &n
	}
	deleted := remove(`DELETE FROM nyabot_memories WHERE expires_at<?`)
	forgotten := remove(`DELETE FROM nyabot_threads WHERE forget_at<=?`)
	jargonPruned, err := memory.PruneJargons(p.ctx, p.DB, time.Now())
	record(err)
	index := memory.Index{Store: p.Store, DB: p.DB, HTTP: p.HTTP, Searcher: p.Searcher, Config: p.Settings}
	var filled, pending int
	record(index.Fill(p.ctx, &filled))
	record(p.DB.QueryRowContext(p.ctx, `SELECT count(*) FROM nyabot_memories WHERE embedding IS NULL`).Scan(&pending))
	p.mu.RLock()
	current := maps.Clone(p.sessions)
	p.mu.RUnlock()
	for _, id := range slices.Sorted(maps.Keys(current)) {
		record(current[id].Refresh())
	}
	status := "ok"
	if len(failures) > 0 || pending > 0 {
		status = "partial"
	}
	detail, err := json.Marshal(map[string]any{
		"errors": failures, "groups": groupStats, "personas": personaStats, "threads_forgotten": forgotten,
		"jargon":   jargonPruned,
		"memories": map[string]any{"deleted": deleted, "filled": filled, "pending": pending},
	})
	if err != nil {
		log.Error().Err(err).Msg("序列化维护结果失败")
		return
	}
	p.Store.Record(`INSERT INTO autochat_maintenance_runs(started_at_ms,finished_at_ms,status,detail_json)
		VALUES(?,?,?,?)`, start.UnixMilli(), time.Now().UnixMilli(), status, string(detail))
}

func (p *Plugin) pruneCache() {
	now := time.Now()
	for folder, age := range map[string]time.Duration{"raw": 48 * time.Hour, "caption": 30 * 24 * time.Hour} {
		dir := filepath.Join(config.CacheDir, folder)
		files, err := os.ReadDir(dir)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			p.Store.Warningf("清理缓存失败: %v", err)
			continue
		}
		for _, entry := range files {
			info, err := entry.Info()
			if err != nil {
				p.Store.Warningf("清理缓存失败: %v", err)
				continue
			}
			if info.Mode().IsRegular() && now.Sub(info.ModTime()) > age {
				if err := os.Remove(filepath.Join(dir, entry.Name())); err != nil {
					p.Store.Warningf("清理缓存失败: %v", err)
				}
			}
		}
	}
}
