// Package memory 负责 Nyabot 的长期记忆：向量召回、重排、分段整理、档案和待办事项。
package memory

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/binary"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
	"autochat/plugins/nyaturingtest/webconsole"
)

const (
	instruction         = "Given a group chat message, retrieve memories about the chat members that are relevant to it"
	memoryTouchLimit    = 5
	memoryTouchCooldown = 24 * time.Hour
)

// RecallError 表示外部召回或向量异常，允许印象查询降级；数据库错误需直接上报。
type RecallError struct{ error }

// Index 按群懒加载记忆向量索引；首次检索时读取该群全部带向量的记忆，代际变化后重新加载。
type Index struct {
	DB           *sql.DB
	HTTP         *http.Client
	Searcher     *clients.Searcher
	Config       *config.Settings
	Group        string
	Store        *webconsole.Store
	mu           sync.Mutex
	loaded       *indexData
	jargonMu     sync.Mutex
	jargonLoaded []jargonEntry
	jargonReady  bool
}

// indexData 是加载后不可变的群记忆快照；向量按行连续存放，避免每行单独分配。
type indexData struct {
	rows    []record
	vectors []float32
	dim     int
}

type record struct {
	id, content, subject, name, speaker, category, date string
	participants                                        []string
	confidence, importance                              float64
	correction                                          bool
	lastRecalled                                        time.Time
	recallCount                                         int
}

type match struct {
	row   *record
	score float64
}

func rank(a, b match) int { return cmp.Compare(b.score, a.score) }

func decodeFloat32(data []byte, i int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
}

// DotBlob 计算查询向量与小端 float32 字节切片的点积；长度不匹配时返回 false。
func DotBlob(query []float32, blob []byte) (float64, bool) {
	if len(query) == 0 || len(blob) != len(query)*4 {
		return 0, false
	}
	var score float64
	for i, x := range query {
		score += float64(x) * float64(decodeFloat32(blob, i))
	}
	return score, true
}

func (index *Index) load() error {
	var total int
	if err := index.DB.QueryRow(`SELECT count(*) FROM nyabot_memories WHERE session_id=? AND embedding IS NOT NULL`, index.Group).Scan(&total); err != nil {
		return err
	}
	rows, err := index.DB.Query(`SELECT id,content,subject_user_id,subject_user_name,speaker_user_id,
		category,date,participant_ids,confidence,importance,is_correction,
		coalesce(cast(last_recalled_at AS text),''),recall_count,embedding_model,embedding
		FROM nyabot_memories WHERE session_id=? AND embedding IS NOT NULL ORDER BY created_at,id`, index.Group)
	if err != nil {
		return err
	}
	defer rows.Close()
	items := make([]record, 0, total)
	var vectors []float32
	dim := 0
	for rows.Next() {
		var r record
		var ids, lastRaw, model string
		var data []byte
		err := rows.Scan(&r.id, &r.content, &r.subject, &r.name, &r.speaker, &r.category, &r.date, &ids,
			&r.confidence, &r.importance, &r.correction, &lastRaw, &r.recallCount, &model, &data)
		if err != nil {
			return err
		}
		r.lastRecalled, err = storage.ParseTime(lastRaw)
		if err != nil {
			return err
		}
		if model != index.Config.Embedding.Model {
			return RecallError{fmt.Errorf("群 %s 向量模型不匹配", index.Group)}
		}
		if len(data) == 0 || len(data)%4 != 0 {
			return RecallError{fmt.Errorf("无效向量长度 %d", len(data))}
		}
		width := len(data) / 4
		if dim == 0 {
			dim = width
			vectors = make([]float32, 0, total*width)
		} else if width != dim {
			return RecallError{fmt.Errorf("群 %s 向量维度不一致", index.Group)}
		}
		r.participants = strings.Fields(ids)
		var norm float64
		for i := range width {
			v := decodeFloat32(data, i)
			norm += float64(v) * float64(v)
			vectors = append(vectors, v)
		}
		if norm == 0 || math.IsNaN(norm) || math.IsInf(norm, 0) {
			return RecallError{fmt.Errorf("记忆向量数值无效")}
		}
		items = append(items, r)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	index.loaded = &indexData{rows: items, vectors: vectors, dim: dim}
	return nil
}

// Embed 调用 OpenAI 兼容的 Embeddings 接口并把每条向量归一化，同时把调用计入 WebConsole。
func Embed(ctx context.Context, store *webconsole.Store, httpClient *http.Client, e config.Endpoint, texts []string, prefix string) (vectors [][]float32, err error) {
	start := time.Now()
	defer func() { store.Call("embedding", e.Model, "", start, err) }()
	input := make([]string, len(texts))
	for i, text := range texts {
		input[i] = prefix + strings.ReplaceAll(text, "\n", " ")
	}
	e.URL = strings.TrimRight(e.URL, "/") + "/embeddings"
	embeddingClient := *httpClient
	embeddingClient.CheckRedirect = nil
	resp, err := clients.Post(ctx, &embeddingClient, e, map[string]any{"input": input, "model": e.Model, "encoding_format": "float"})
	if err != nil {
		return nil, err
	}
	data := resp.Get("data").Array()
	if len(data) != len(input) {
		return nil, fmt.Errorf("向量数量不符 %d/%d", len(data), len(input))
	}
	out := make([][]float32, len(data))
	for i, item := range data {
		var norm float64
		for _, n := range item.Get("embedding").Array() {
			if n.Type != gjson.Number || math.Abs(n.Float()) > math.MaxFloat32 {
				return nil, fmt.Errorf("向量数值无效")
			}
			norm += n.Float() * n.Float()
			out[i] = append(out[i], float32(n.Float()))
		}
		if norm == 0 || math.IsNaN(norm) || math.Sqrt(norm) > math.MaxFloat32 {
			return nil, fmt.Errorf("空向量")
		}
		for j := range out[i] {
			out[i][j] /= float32(math.Sqrt(norm))
		}
	}
	return out, nil
}

func candidatesFor(data *indexData, vectors [][]float32, users map[string]bool) ([]match, error) {
	best := map[string]match{}
	for _, query := range vectors {
		if len(query) != data.dim {
			return nil, fmt.Errorf("查询与记忆向量维度不符")
		}
		matches := []match{}
		for i := range data.rows {
			r := &data.rows[i]
			if !(len(r.participants) == 0 && users[""]) && !slices.ContainsFunc(r.participants, func(id string) bool { return users[id] }) {
				continue
			}
			vector := data.vectors[i*data.dim : (i+1)*data.dim]
			var score float32
			for j, x := range query {
				score += x * vector[j]
			}
			matches = append(matches, match{r, float64(score)})
		}
		slices.SortStableFunc(matches, rank)
		for _, m := range matches[:min(40, len(matches))] {
			m.score = max(0, min(1, m.score))
			if old, ok := best[m.row.content]; !ok || m.score > old.score {
				best[m.row.content] = m
			}
		}
	}
	out := make([]match, 0, len(best))
	for _, m := range best {
		out = append(out, m)
	}
	slices.SortFunc(out, func(a, b match) int { return cmp.Or(rank(a, b), strings.Compare(a.row.id, b.row.id)) })
	return out[:min(64, len(out))], nil
}

// Rank 是重排接口返回的文档下标和相关性分数。
type Rank struct {
	Index int
	Score float64
}

// Rerank 调用重排接口，校验返回下标和分数，只保留不低于 cutoff 的结果。
func Rerank(ctx context.Context, store *webconsole.Store, client *http.Client, endpoint config.Endpoint, query string, docs []string, task string, cutoff float64) (ranks []Rank, err error) {
	start := time.Now()
	defer func() { store.Call("rerank", endpoint.Model, "", start, err) }()
	body := map[string]any{"query": query, "documents": docs, "model": endpoint.Model, "top_n": len(docs), "return_documents": false}
	if task != "" {
		body["instruction"] = task
	}
	resp, err := clients.Post(ctx, client, endpoint, body)
	if err != nil {
		return nil, err
	}
	rows := resp.Get("results")
	if !rows.IsArray() {
		return nil, fmt.Errorf("重排结果缺少 results 数组")
	}
	var result []Rank
	seen := map[int64]bool{}
	for _, row := range rows.Array() {
		id, score := row.Get("index"), row.Get("relevance_score")
		if id.Type != gjson.Number || id.Float() != float64(id.Int()) || id.Int() < 0 || id.Int() >= int64(len(docs)) || seen[id.Int()] || score.Type != gjson.Number || math.IsInf(score.Float(), 0) || math.IsNaN(score.Float()) {
			return nil, fmt.Errorf("无效重排结果")
		}
		seen[id.Int()] = true
		if score.Float() >= cutoff {
			result = append(result, Rank{int(id.Int()), score.Float()})
		}
	}
	return result, nil
}

func (index *Index) rerank(ctx context.Context, items []match, queries []string, summary string) []match {
	docs := make([]string, len(items))
	for i, m := range items {
		docs[i] = m.row.content
	}
	all := slices.Clone(queries)
	if summary != "" {
		all = append(all, summary)
	}
	type rerankOutcome struct {
		ranks []Rank
		ok    bool
	}
	done := make(chan rerankOutcome, len(all))
	for i, q := range all {
		go func() {
			e := index.Config.Rerank
			cutoff := e.Threshold
			if i == len(queries) {
				cutoff = e.SummaryThreshold
			}
			result, err := Rerank(ctx, index.Store, index.HTTP, e.Endpoint, q, docs, instruction, cutoff)
			if err != nil {
				log.Warn().Err(err).Msg("重排请求失败")
			}
			done <- rerankOutcome{ranks: result, ok: err == nil}
		}()
	}
	ok := false
	best := map[int]float64{}
	for range all {
		outcome := <-done
		ok = ok || outcome.ok
		for _, r := range outcome.ranks {
			best[r.Index] = max(best[r.Index], r.Score)
		}
	}
	if !ok {
		return items[:min(40, len(items))]
	}
	chosen := []match{}
	for i, item := range items {
		if score, found := best[i]; found {
			chosen = append(chosen, match{item.row, score})
		}
	}
	slices.SortStableFunc(chosen, rank)
	return chosen[:min(40, len(chosen))]
}

// Queries 从未读消息里取最近最多 3 条有实质内容的正文作为检索查询。
func Queries(unread []messages.Message) []string {
	var queries []string
	for i := len(unread) - 1; i >= 0 && len(queries) < 3; i-- {
		m := unread[i]
		text := strings.TrimSpace(m.Render())
		if m.Substantive && text != "" && !slices.Contains(queries, text) {
			queries = append(queries, text)
		}
	}
	return queries
}

// Search 根据未读消息召回相关记忆，返回格式化文本和引用到记忆 ID 的映射。
func (index *Index) Search(ctx context.Context, unread []messages.Message, summary string) ([]string, map[string]string, error) {
	queries := Queries(unread)
	summary = strings.TrimSpace(summary)
	active, users := map[string]bool{}, map[string]bool{}
	for i := len(unread) - 1; i >= 0; i-- {
		m := unread[i]
		if m.User != "" && m.User != messages.GroupBot {
			active[m.User] = true
			users[m.User] = true
		}
		for id := range m.Mentions {
			if id != "" && id != messages.GroupBot {
				users[id] = true
			}
		}

	}
	if len(queries) == 0 || len(users) == 0 {
		return []string{}, nil, nil
	}
	items, err := index.retrieve(ctx, queries, nil, summary, active, users)
	if err != nil {
		return nil, nil, err
	}
	lines, refs := formatLines(items)
	touched := index.touchRecalled(ctx, items[:min(memoryTouchLimit, len(lines))], time.Now())
	log.Info().Str("group", index.Group).Int("queries", len(queries)).Int("matches", len(items)).Int("touched", touched).Msg("rag_search")
	return lines, refs, nil
}

func memoryExtendDays(category string, recallCount int) int {
	n := min(max(recallCount, 1), 5)
	if category == "event" || category == "episode" {
		return min(180, 60+25*n)
	}
	return min(365, 150+45*n)
}

// touchRecalled 为群聊检索命中的前排记忆记一次有效触达，按 24 小时冷却延长过期时间，
// 并原地更新内存快照，避免重载向量索引。
func (index *Index) touchRecalled(ctx context.Context, items []match, now time.Time) int {
	if len(items) == 0 {
		return 0
	}
	type pending struct {
		row      *record
		newCount int
	}
	index.mu.Lock()
	snapshot := index.loaded
	var due []pending
	for _, item := range items {
		r := item.row
		if r.lastRecalled.IsZero() || now.Sub(r.lastRecalled) >= memoryTouchCooldown {
			due = append(due, pending{row: r, newCount: r.recallCount + 1})
		}
	}
	index.mu.Unlock()
	if len(due) == 0 {
		return 0
	}

	stamp := storage.Stamp(now)
	cutoff := storage.Stamp(now.Add(-memoryTouchCooldown))
	start := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.Local)
	updated := make([]pending, 0, len(due))
	err := storage.Write(index.DB, func(tx *sql.Tx) error {
		for _, p := range due {
			exp := storage.Stamp(start.AddDate(0, 0, memoryExtendDays(p.row.category, p.newCount)+1))
			res, err := tx.ExecContext(ctx, `UPDATE nyabot_memories
				SET last_recalled_at=?, recall_count=recall_count+1,
					expires_at=CASE WHEN expires_at IS NULL OR expires_at<? THEN ? ELSE expires_at END,
					updated_at=?
				WHERE session_id=? AND id=? AND (last_recalled_at IS NULL OR last_recalled_at<=?)`,
				stamp, exp, exp, stamp, index.Group, p.row.id, cutoff)
			if err != nil {
				return err
			}
			n, err := res.RowsAffected()
			if err != nil {
				return err
			}
			if n > 0 {
				updated = append(updated, p)
			}
		}
		return nil
	})
	if err != nil {
		log.Warn().Err(err).Str("group", index.Group).Msg("更新记忆活跃续期失败")
		return 0
	}
	if len(updated) == 0 {
		return 0
	}
	index.mu.Lock()
	if index.loaded == snapshot {
		for _, p := range updated {
			p.row.lastRecalled = now
			p.row.recallCount++
		}
	}
	index.mu.Unlock()
	return len(updated)
}

// About 召回关于指定用户的个人记忆和群内共享记忆，按用户是否参与拆成两段文本。
func (index *Index) About(ctx context.Context, user, name string) (string, string, error) {
	queries := []string{"关于" + name + "的记忆"}
	extra := []string{"我对" + name + "的看法", name + "做过的事", name + "的性格特点"}
	items, err := index.retrieve(ctx, queries, extra, "", map[string]bool{user: true}, map[string]bool{user: true, "": true})
	if err != nil {
		return "", "", err
	}
	var personal, shared []string
	remaining := 1500
	for _, m := range items {
		text := prompts.Prefix(m.row.content, min(500, remaining))
		if slices.Contains(m.row.participants, user) {
			personal = append(personal, "- "+text)
		} else {
			shared = append(shared, "- "+text)
		}
		remaining -= utf8.RuneCountInString(text)
		if remaining == 0 {
			break
		}
	}
	return strings.Join(personal, "\n"), strings.Join(shared, "\n"), nil
}

// retrieve 懒加载索引、查询向量、筛选候选并重排，最后按时间衰减和关系权重调整分数。
func (index *Index) retrieve(ctx context.Context, queries, extra []string, summary string, active, users map[string]bool) ([]match, error) {
	index.mu.Lock()
	if index.loaded == nil {
		if err := index.load(); err != nil {
			index.mu.Unlock()
			return nil, err
		}
	}
	data := index.loaded
	index.mu.Unlock()
	if len(data.rows) == 0 {
		return nil, nil
	}
	all := slices.Concat(queries, extra)
	if summary != "" && !slices.Contains(all, summary) {
		all = append(all, summary)
	}
	vectors, err := Embed(ctx, index.Store, index.HTTP, index.Config.Embedding, all, "Instruct: "+instruction+"\nQuery: ")
	if err != nil {
		return nil, RecallError{err}
	}
	items, err := candidatesFor(data, vectors, users)
	if err != nil {
		return nil, RecallError{err}
	}
	if len(items) == 0 {
		return nil, nil
	}
	items = index.rerank(ctx, items, queries, summary)
	type recallMeta struct {
		last  time.Time
		count int
	}
	meta := make([]recallMeta, len(items))
	index.mu.Lock()
	for i, item := range items {
		meta[i] = recallMeta{last: item.row.lastRecalled, count: item.row.recallCount}
	}
	index.mu.Unlock()
	now := time.Now()
	for i, item := range items {
		r := item.row
		day, err := time.ParseInLocation("20060102", r.date, time.Local)
		if err != nil {
			return nil, err
		}
		decay, weight := .003, 1.0
		switch r.category {
		case "episode", "event":
			decay = .02
		case "preference", "profile", "impression":
			weight = 1.05
		}
		switch {
		case active[r.subject]:
			weight *= 1.10
		case utf8.RuneCountInString(r.name) >= 2 && strings.Contains(strings.Join(all, "\n"), r.name):
			weight *= 1.08
		case active[r.speaker]:
			weight *= 1.04
		case r.subject != "":
			weight *= .5
		}
		ageDays := math.Floor(max(0, now.Sub(day).Hours()/24))
		effectiveDays := ageDays
		if !meta[i].last.IsZero() {
			recDays := math.Floor(max(0, now.Sub(meta[i].last).Hours()/24))
			effectiveDays = 0.3*ageDays + 0.7*min(ageDays, recDays)
		}
		boost := 1 + 0.06*float64(min(meta[i].count, 5))
		items[i].score *= math.Exp(-effectiveDays*decay) * weight * boost * (.7 + .3*r.confidence) * (1 + .15*r.importance)
	}
	slices.SortStableFunc(items, rank)
	return items[:min(20, len(items))], nil
}

func formatLines(items []match) ([]string, map[string]string) {
	lines, refs := []string{}, map[string]string{}
	remaining := 1500
	for i, item := range items {
		if remaining <= 0 {
			break
		}
		r := item.row
		ref := fmt.Sprintf("m%d", i+1)
		tag := ""
		if r.correction {
			tag = "更正|"
		}
		line := fmt.Sprintf("【%s%s|主体:%s|d:%s】%s", tag, ref, cmp.Or(r.name, "无"), r.date, r.content)
		text := strings.TrimSpace(prompts.Prefix(line, min(remaining, 500)))
		lines = append(lines, text)
		refs[ref] = r.id
		remaining -= utf8.RuneCountInString(text)
	}
	return lines, refs
}
