// Package images 管理群聊图片与表情包：下载缓存、看图描述、表情包收录、相册检索和生图。
package images

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/rs/zerolog/log"

	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/storage"
)

type choice struct {
	Media
	Ext, Last, Created, Model, Text string
	Score                           float32
	Vector                          []byte
}

// Block 把表情包加入黑名单、清空索引并删除已存文件和描述缓存；返回值表示之前是否在库里。
func (l *Library) Block(digest string) (bool, error) {
	l.mediaMu.Lock()
	defer l.mediaMu.Unlock()
	_, err := l.DB.Exec(`INSERT INTO nyabot_stickers(digest,ext,reaction,subject,tags,source,embedding_model,blocked,created_at,seen_count)
		VALUES(?,'','','','[]','','',1,?,0) ON CONFLICT(digest) DO UPDATE SET
		blocked=1,ext='',reaction='',subject='',tags='[]',source='',embedding=NULL,embedding_model=''`, digest, storage.Stamp(time.Now()))
	if err != nil {
		return false, err
	}
	files, err := filepath.Glob(filepath.Join(l.Settings.DataDir, "stickers", digest+".*"))
	if err != nil {
		return false, err
	}
	for _, file := range files {
		remove(file)
	}
	remove(captionPath(digest))
	return len(files) > 0, nil
}

func remove(path string) {
	if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
		log.Warn().Err(err).Msg("删除文件失败")
	}
}

// 同一个文件可以属于多条相册记录，描述缓存还可能由两类媒体共用。
// 调用方持有 mediaMu，确保检查和删除之间没有新的文件登记。
func (l *Library) cleanup(digest, ext string, sticker bool) error {
	var photoUsed, stickerUsed bool
	err := l.DB.QueryRow(`SELECT EXISTS(SELECT 1 FROM nyabot_photos WHERE digest=?),
		EXISTS(SELECT 1 FROM nyabot_stickers WHERE digest=? AND blocked=0)`, digest, digest).Scan(&photoUsed, &stickerUsed)
	if err != nil {
		return err
	}
	if sticker && !stickerUsed {
		remove(filepath.Join(l.Settings.DataDir, "stickers", digest+"."+ext))
	}
	if !sticker && !photoUsed {
		remove(filepath.Join(l.Settings.DataDir, "photos", digest+".jpg"))
	}
	if !photoUsed && !stickerUsed {
		remove(captionPath(digest))
	}
	return nil
}

// DeletePhoto 根据群消息里的 [图片: 描述] 标记删除本群相册中最近发送的对应照片。
func (l *Library) DeletePhoto(group, content string) (bool, error) {
	caption, ok := strings.CutPrefix(content, "[图片: ")
	if !ok {
		return false, nil
	}
	caption, ok = strings.CutSuffix(caption, "]")
	if !ok || caption == "" || strings.ContainsAny(caption, "[]") {
		return false, nil
	}
	l.mediaMu.Lock()
	defer l.mediaMu.Unlock()
	var digest string
	err := l.DB.QueryRow(`DELETE FROM nyabot_photos WHERE id=(SELECT id FROM nyabot_photos WHERE caption=?
		AND preset=(SELECT preset FROM nyabot_sessions WHERE id=?) ORDER BY last_sent_at DESC,id DESC LIMIT 1) RETURNING digest`, caption, group).Scan(&digest)
	if errors.Is(err, sql.ErrNoRows) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	return true, l.cleanup(digest, "jpg", false)
}

const embedBatchSize = 32

// BackfillStickers 在启动后分批补算缺失或旧模型的表情包向量；失败记警告后停止，下次启动再试。
func (l *Library) BackfillStickers(ctx context.Context) {
	model := l.Settings.Embedding.Model
	var total, filled int
	if err := l.DB.QueryRowContext(ctx, `SELECT count(*) FROM nyabot_stickers WHERE blocked=0 AND (embedding IS NULL OR embedding_model<>?)`, model).Scan(&total); err != nil {
		log.Warn().Err(err).Msg("查询待补算表情包失败")
		return
	}
	if total == 0 {
		return
	}
	for ctx.Err() == nil {
		rows, err := l.DB.QueryContext(ctx, `SELECT digest,reaction FROM nyabot_stickers WHERE blocked=0 AND (embedding IS NULL OR embedding_model<>?) LIMIT ?`, model, embedBatchSize)
		if err != nil {
			log.Warn().Err(err).Msg("读取待补算表情包失败")
			return
		}
		var digests, texts []string
		for rows.Next() {
			var digest, reaction string
			if err := rows.Scan(&digest, &reaction); err != nil {
				rows.Close()
				log.Warn().Err(err).Msg("扫描待补算表情包失败")
				return
			}
			digests = append(digests, digest)
			texts = append(texts, reaction)
		}
		err = rows.Err()
		rows.Close()
		if err != nil {
			log.Warn().Err(err).Msg("遍历待补算表情包失败")
			return
		}
		if len(digests) == 0 {
			break
		}
		vectors, err := memory.Embed(ctx, l.Model.Store, l.HTTP, l.Settings.Embedding, texts, "")
		if err != nil {
			log.Warn().Err(err).Msg("表情包补算向量失败，下次启动再试")
			return
		}
		err = storage.Write(l.DB, func(tx *sql.Tx) error {
			for i, digest := range digests {
				if _, err := tx.ExecContext(ctx, `UPDATE nyabot_stickers SET embedding=?,embedding_model=? WHERE digest=? AND blocked=0`,
					memory.Blob(vectors[i]), model, digest); err != nil {
					return err
				}
			}
			return nil
		})
		if err != nil {
			log.Warn().Err(err).Msg("保存表情包补算向量失败")
			return
		}
		filled += len(digests)
	}
	log.Info().Int("filled", filled).Int("total", total).Msg("表情包启动补算向量完成")
}

func (l *Library) mediaVector(ctx context.Context, text string) ([]byte, string) {
	vectors, err := memory.Embed(ctx, l.Model.Store, l.HTTP, l.Settings.Embedding, []string{text}, "")
	if err != nil {
		log.Warn().Err(err).Msg("媒体向量待补算")
		return nil, ""
	}
	return memory.Blob(vectors[0]), l.Settings.Embedding.Model
}

func (l *Library) selectMedia(ctx context.Context, filter string, queries []string, sticker bool) ([]choice, error) {
	sql := `SELECT id,digest,kind,caption,'','jpg',substr(created_at,1,10),substr(last_sent_at,1,10),embedding,embedding_model
		FROM nyabot_photos WHERE preset=? ORDER BY last_sent_at DESC`
	if sticker {
		sql = `SELECT 0,digest,'sticker',reaction,subject,ext,'',coalesce(last_sent_at,''),embedding,embedding_model FROM nyabot_stickers
			WHERE blocked=0 AND EXISTS(SELECT 1 FROM json_each(tags) WHERE value=?) ORDER BY last_sent_at`
	}
	rows, err := l.DB.Query(sql, filter)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var matches []choice
	for rows.Next() {
		var c choice
		var subject string
		if err := rows.Scan(&c.ID, &c.Digest, &c.Kind, &c.Caption, &subject, &c.Ext, &c.Created, &c.Last, &c.Vector, &c.Model); err != nil {
			return nil, err
		}
		if sticker {
			c.Caption = stickerCaption(c.Caption, subject)
		}
		matches = append(matches, c)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if len(matches) == 0 || len(queries) == 0 {
		return matches, nil
	}
	model := l.Settings.Embedding
	prefix := "Instruct: Given a group chat message, retrieve a photo from the phone album that is relevant to it\nQuery: "
	if sticker {
		prefix = "Instruct: Given the reaction a chat member wants to express, retrieve a sticker whose description matches it\nQuery: "
	} else {
		var stale []int
		var texts []string
		for i := range matches {
			c := &matches[i]
			c.Text, err = memory.PhotoText(c.Caption, c.Created)
			if err != nil {
				return nil, err
			}
			if len(c.Vector) == 0 || c.Model != model.Model {
				stale = append(stale, i)
				texts = append(texts, c.Text)
			}
		}
		for start := 0; start < len(stale); start += embedBatchSize {
			end := min(start+embedBatchSize, len(stale))
			vectors, err := memory.Embed(ctx, l.Model.Store, l.HTTP, model, texts[start:end], "")
			if err != nil {
				return nil, err
			}
			for i, idx := range stale[start:end] {
				c := &matches[idx]
				c.Vector = memory.Blob(vectors[i])
				c.Model = model.Model
				if _, err := l.DB.ExecContext(ctx, `UPDATE nyabot_photos SET embedding=?,embedding_model=? WHERE id=?`, c.Vector, c.Model, c.ID); err != nil {
					return nil, err
				}
			}
		}
	}
	scored := slices.DeleteFunc(slices.Clone(matches), func(c choice) bool { return len(c.Vector) == 0 || c.Model != model.Model })
	if len(scored) == 0 {
		return matches, nil
	}
	vectors, err := memory.Embed(ctx, l.Model.Store, l.HTTP, model, queries, prefix)
	if err != nil {
		if !sticker {
			return nil, err
		}
		log.Warn().Err(err).Msg("图片向量计算失败")
		return matches, nil
	}
	valid := make([]choice, 0, len(scored))
	for _, item := range scored {
		item.Score = -math.MaxFloat32
		bad := false
		for _, v := range vectors {
			if len(item.Vector) != 4*len(v) {
				log.Warn().Str("digest", item.Digest).Int("bytes", len(item.Vector)).Int("want", 4*len(v)).Msg("跳过维度不符的图片向量")
				bad = true
				break
			}
			var score float32
			for j, x := range v {
				score += x * math.Float32frombits(binary.LittleEndian.Uint32(item.Vector[4*j:]))
			}
			item.Score = max(item.Score, score)
		}
		if !bad {
			valid = append(valid, item)
		}
	}
	if len(valid) == 0 {
		return matches, nil
	}
	slices.SortStableFunc(valid, func(a, b choice) int { return cmp.Compare(b.Score, a.Score) })
	return valid, nil
}

// Sticker 按标签（可选结合向量相似度）挑选表情包，在靠前的候选里优先选最久未发送的。
func (l *Library) Sticker(ctx context.Context, tag, want string) (Media, error) {
	var queries []string
	if want != "" {
		queries = []string{want}
	}
	choices, err := l.selectMedia(ctx, tag, queries, true)
	if err != nil || len(choices) == 0 {
		return Media{}, err
	}
	pick := slices.MinFunc(choices[:min(3, len(choices))], func(a, b choice) int { return cmp.Compare(a.Last, b.Last) })
	pick.Data, err = os.ReadFile(filepath.Join(l.Settings.DataDir, "stickers", pick.Digest+"."+pick.Ext))
	return pick.Media, err
}

// AlbumItem 是提供给模型挑选旧照的相册条目。
type AlbumItem struct {
	Ref      string `json:"ref"`
	Taken    string `json:"taken"`
	LastSent string `json:"last_sent"`
	Caption  string `json:"caption"`
}

// Album 检索与当前话题相关的旧照片，经重排后返回最多 3 条候选及引用编号映射。
func (l *Library) Album(ctx context.Context, preset string, queries []string) ([]AlbumItem, map[string]Media, error) {
	items := []AlbumItem{}
	choices, err := l.selectMedia(ctx, preset, queries, false)
	if err != nil {
		return items, nil, err
	}

	refs := map[string]Media{}
	if len(choices) == 0 || len(queries) == 0 {
		return items, refs, nil
	}
	choices = choices[:min(8, len(choices))]
	var docs []string
	for _, c := range choices {
		docs = append(docs, c.Text)
	}
	e := l.Settings.Rerank
	result, err := memory.Rerank(ctx, l.Model.Store, l.HTTP, e.Endpoint, queries[0], docs, "", e.Threshold)
	if err != nil {
		return items, refs, err
	}
	for _, r := range result {
		c := choices[r.Index]
		ref := fmt.Sprintf("p%d", c.ID)
		items = append(items, AlbumItem{ref, c.Created, c.Last, c.Caption})
		refs[ref] = c.Media
		if len(items) == 3 {
			break
		}
	}
	return items, refs, nil
}

// Prune 清理过期相册照片（180 天未发送）或过期表情包（长期未使用），并删除无引用的文件。
func (l *Library) Prune(sticker bool) error {
	now := time.Now()
	query := `DELETE FROM nyabot_photos WHERE last_sent_at<? RETURNING digest,'jpg'`
	args := []any{storage.Stamp(now.AddDate(0, 0, -180))}
	l.mediaMu.Lock()
	defer l.mediaMu.Unlock()
	if sticker {
		query = `DELETE FROM nyabot_stickers WHERE blocked=0 AND source LIKE 'group:%' AND
			((seen_count<=1 AND last_sent_at IS NULL AND created_at<=?) OR max(coalesce(last_seen_at,''),coalesce(last_sent_at,''))<=?)
			RETURNING digest,ext`
		args = []any{storage.Stamp(now.AddDate(0, 0, -3)), storage.Stamp(now.AddDate(0, 0, -7))}
	}
	rows, err := l.DB.Query(query, args...)
	if err != nil {
		return err
	}
	defer rows.Close()
	type file struct{ digest, ext string }
	var files []file
	for rows.Next() {
		var f file
		if err := rows.Scan(&f.digest, &f.ext); err != nil {
			return err
		}
		files = append(files, f)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	var failures []error
	for _, f := range files {
		if err := l.cleanup(f.digest, f.ext, sticker); err != nil {
			failures = append(failures, err)
		}
	}
	return errors.Join(failures...)
}
