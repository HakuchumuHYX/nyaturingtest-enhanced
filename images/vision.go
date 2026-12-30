package images

import (
	"bytes"
	"context"
	"crypto/sha1"
	"database/sql"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/disintegration/imaging"
	"github.com/gen2brain/webp"
	"github.com/kettek/apng"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

// Library 是表情包和相册共用的存储、HTTP 客户端、配置及后台模型。
type Library struct {
	mediaMu  sync.Mutex // 串行提交媒体索引和对应文件，网络请求在锁外完成。
	DB       *sql.DB
	HTTP     *http.Client
	Settings *config.Settings
	Model    *clients.Client
}

var downloads = make(chan struct{}, 3)
var captions = make(chan struct{}, 4)

const (
	maxBytes      = 16 << 20
	maxAnimFrames = 300
	maxAnimPixels = 64 * 1024 * 1024
)

var fileID = regexp.MustCompile(`[?&]fileid=([A-Za-z0-9_-]+)`)
var safeKey = regexp.MustCompile(`^[A-Za-z0-9_.-]{1,128}$`)

func rawKey(url, unique string) string {
	key := strings.TrimSpace(unique)
	if match := fileID.FindStringSubmatch(url); match != nil {
		key = match[1]
	}
	if !safeKey.MatchString(key) || strings.Contains(key, "..") || key == "." {
		return ""
	}
	return key
}

func writeAtomic(path string, data []byte) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0750); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".image-*")
	if err != nil {
		return err
	}
	defer remove(f.Name())
	_, writeErr := f.Write(data)
	if err := errors.Join(writeErr, f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func dataURL(mime string, data []byte) string {
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data)
}

// Fetch 下载调用方指定的图片地址，不做群消息图片的缓存与重试。
// 头像使用调用方的超时，只有群消息图片需要 QQ 缓存与重试。
func (l *Library) Fetch(ctx context.Context, url string) ([]byte, error) {
	data, _, err := l.download(ctx, url)
	return data, err
}

func (l *Library) download(ctx context.Context, url string) ([]byte, string, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, "无效图片", err
	}
	res, err := l.HTTP.Do(req)
	if err != nil {
		return nil, "", err
	}
	defer res.Body.Close()
	if res.StatusCode/100 != 2 {
		reason := ""
		if res.StatusCode/100 == 4 {
			reason = "图片下载失败"
		}
		return nil, reason, fmt.Errorf("取图 HTTP %d", res.StatusCode)
	}
	if res.ContentLength > maxBytes {
		return nil, "图片过大", errors.New("图片超过 16 MiB")
	}
	data, err := io.ReadAll(io.LimitReader(res.Body, maxBytes+1))
	if err != nil {
		return nil, "", err
	}
	if len(data) > maxBytes {
		return nil, "图片过大", errors.New("图片超过 16 MiB")
	}
	if len(data) == 0 {
		return nil, "图片下载失败", errors.New("图片响应为空")
	}
	return data, "", nil
}

func (l *Library) raw(ctx context.Context, url, unique string) ([]byte, string, error) {
	if url == "" {
		return nil, "无效图片", errors.New("图片地址为空")
	}
	key := rawKey(url, unique)
	path := filepath.Join(config.CacheDir, "raw", key)
	if key != "" {
		data, err := os.ReadFile(path)
		if err == nil && len(data) > 0 {
			return data, "", nil
		}
		if err != nil && !os.IsNotExist(err) {
			log.Warn().Err(err).Msg("读取图片缓存失败")
		}
	}
	for attempt := 1; ; attempt++ {
		deadline, cancel := context.WithTimeout(ctx, 10*time.Second)
		data, reason, err := l.download(deadline, url)
		cancel()
		if err == nil {
			if key != "" {
				if err := writeAtomic(path, data); err != nil {
					log.Warn().Err(err).Msg("写入图片缓存失败")
				}
			}
			return data, "", nil
		}
		if reason != "" {
			return nil, reason, err
		}
		if attempt == 2 || ctx.Err() != nil {
			return nil, "图片下载失败", err
		}
		log.Warn().Err(err).Msg("图片下载失败，稍后重试")
		select {
		case <-ctx.Done():
			return nil, "图片下载失败", ctx.Err()
		case <-time.After(500 * time.Millisecond):
		}
	}
}

// Picture 是下载并预处理后的图片，包含原始字节、模型输入和内容摘要。
type Picture struct {
	Data        []byte
	Input       clients.Image
	Ext, Digest string
}

// ReadPicture 在下载并发限制下获取并预处理群消息图片；失败时返回不含方括号的失败原因。
func (l *Library) ReadPicture(ctx context.Context, url, unique string) (Picture, string, error) {
	select {
	case downloads <- struct{}{}:
	case <-ctx.Done():
		return Picture{}, "图片处理出错", ctx.Err()
	}
	defer func() { <-downloads }()
	data, reason, err := l.raw(ctx, url, unique)
	if err != nil {
		return Picture{}, reason, err
	}
	input, ext, err := Prepare(data)
	if err != nil {
		return Picture{}, "", err
	}
	return Picture{data, input, ext, fmt.Sprintf("%x", sha1.Sum(data))}, "", nil
}

func decode(data []byte, limitPixels bool) (image.Image, string, error) {
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, "", err
	}
	if limitPixels && cfg.Width*cfg.Height > 4096*4096 {
		return nil, "", fmt.Errorf("图片像素超限 (%dx%d)", cfg.Width, cfg.Height)
	}
	// apng 也注册了 PNG 文件头，首帧用标准库解码，避免普通图片解出所有帧。
	if format == "apng" || format == "png" {
		img, err := png.Decode(bytes.NewReader(data))
		return img, "png", err
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	if format == "jpeg" {
		format = "jpg"
	}
	return img, format, err
}

func jpegBytes(img image.Image, quality int) ([]byte, error) {
	canvas := imaging.New(img.Bounds().Dx(), img.Bounds().Dy(), color.White)
	draw.Draw(canvas, canvas.Bounds(), img, img.Bounds().Min, draw.Over)
	var out bytes.Buffer
	err := jpeg.Encode(&out, canvas, &jpeg.Options{Quality: quality})
	return out.Bytes(), err
}

// Prepare 校验图片像素，按最长边 1280 缩放并编码为 data URL，返回扩展名。
// Chat 只看原图首帧；描述请求可能比看群等待时间更长，先把原图交给会话。
func Prepare(data []byte) (clients.Image, string, error) {
	img, ext, err := decode(data, true)
	if err != nil {
		return clients.Image{}, "", err
	}
	img = imaging.Fit(img, 1280, 1280, imaging.Lanczos)
	var payload []byte
	mime := "image/jpeg"
	if ext == "png" {
		var out bytes.Buffer
		err = png.Encode(&out, img)
		payload = out.Bytes()
		mime = "image/png"
	} else {
		payload, err = jpegBytes(img, 90)
	}
	if err != nil {
		return clients.Image{}, "", err
	}
	return clients.Image{URL: dataURL(mime, payload)}, ext, nil
}

// animationFrames 在全帧解码前扫描容器头部统计帧数，不解码像素；无法识别时返回 ok=false。
func animationFrames(data []byte, ext string) (int, bool) {
	switch ext {
	case "png":
		if len(data) < 8 {
			return 0, false
		}
		for pos := 8; pos+12 <= len(data); {
			size := int64(binary.BigEndian.Uint32(data[pos : pos+4]))
			if size > int64(len(data)-pos-12) {
				return 0, false
			}
			kind := string(data[pos+4 : pos+8])
			if kind == "acTL" {
				if size < 8 {
					return 0, false
				}
				n := binary.BigEndian.Uint32(data[pos+8 : pos+12])
				if n > maxAnimFrames {
					return maxAnimFrames + 1, true
				}
				return int(n), true
			}
			if kind == "IEND" {
				return 1, true
			}
			pos += 12 + int(size)
		}
		return 1, true
	case "webp":
		if len(data) < 12 || string(data[:4]) != "RIFF" || string(data[8:12]) != "WEBP" {
			return 0, false
		}
		frames := 0
		for pos := 12; pos+8 <= len(data); {
			size := int64(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
			if size > int64(len(data)-pos-8) {
				return 0, false
			}
			if string(data[pos:pos+4]) == "ANMF" {
				frames++
			}
			pos += 8 + int(size) + int(size&1)
		}
		return frames, true
	case "gif":
		if len(data) < 13 || (string(data[:6]) != "GIF87a" && string(data[:6]) != "GIF89a") {
			return 0, false
		}
		pos := 13
		if packed := data[10]; packed&0x80 != 0 {
			pos += 3 * (1 << ((packed & 0x07) + 1))
		}
		skipSubBlocks := func() bool {
			for pos < len(data) {
				n := int(data[pos])
				pos++
				if n == 0 {
					return true
				}
				if pos+n > len(data) {
					return false
				}
				pos += n
			}
			return false
		}
		frames := 0
		for pos < len(data) {
			b := data[pos]
			pos++
			switch b {
			case 0x3B:
				return frames, true
			case 0x21:
				if pos >= len(data) {
					return 0, false
				}
				pos++
				if !skipSubBlocks() {
					return 0, false
				}
			case 0x2C:
				if pos+9 > len(data) {
					return 0, false
				}
				packed := data[pos+8]
				pos += 9
				if packed&0x80 != 0 {
					pos += 3 * (1 << ((packed & 0x07) + 1))
				}
				if pos >= len(data) {
					return 0, false
				}
				pos++
				if !skipSubBlocks() {
					return 0, false
				}
				frames++
			default:
				return 0, false
			}
		}
		return frames, true
	}
	return 0, false
}

// 用 APNG 的帧描述统一处理局部更新、透明叠加和还原上一帧。
func animation(data []byte, ext string) ([]apng.Frame, error) {
	reader := bytes.NewReader(data)
	var frames []apng.Frame
	switch ext {
	case "png":
		if !bytes.Contains(data, []byte("acTL")) {
			return nil, nil
		}
		anim, err := apng.DecodeAll(reader)
		if err != nil {
			return nil, err
		}
		return anim.Frames, nil
	case "gif":
		anim, err := gif.DecodeAll(reader)
		if err != nil {
			return nil, err
		}
		for i, img := range anim.Image {
			frame := apng.Frame{Image: img, BlendOp: apng.BLEND_OP_OVER}
			switch anim.Disposal[i] {
			case gif.DisposalBackground:
				frame.DisposeOp = apng.DISPOSE_OP_BACKGROUND
			case gif.DisposalPrevious:
				frame.DisposeOp = apng.DISPOSE_OP_PREVIOUS
			}
			frames = append(frames, frame)
		}
	case "webp":
		anim, err := webp.DecodeAll(reader)
		if err != nil {
			return nil, err
		}
		for _, img := range anim.Image {
			frames = append(frames, apng.Frame{Image: img})
		}
	}
	return frames, nil
}

func stickerGrid(data []byte, ext string) ([]byte, error) {
	if ext != "png" && ext != "gif" && ext != "webp" {
		return nil, nil
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	frameCount, ok := animationFrames(data, ext)
	if !ok {
		return nil, fmt.Errorf("无法读取 %s 动图帧数", ext)
	}
	if frameCount < 2 {
		return nil, nil
	}
	if frameCount > maxAnimFrames || int64(frameCount)*int64(cfg.Width)*int64(cfg.Height) > maxAnimPixels {
		log.Warn().Str("ext", ext).Int("width", cfg.Width).Int("height", cfg.Height).Int("frames", frameCount).Msg("动图帧数或总像素超限，使用首帧")
		return nil, nil
	}
	frames, err := animation(data, ext)
	if err != nil || len(frames) < 2 {
		return nil, err
	}
	canvas := imaging.New(cfg.Width, cfg.Height, color.Transparent)
	count := min(9, len(frames))
	cols := int(math.Ceil(math.Sqrt(float64(count))))
	rows := (count + cols - 1) / cols
	result := imaging.New(cols*324-4, rows*324-4, color.Gray{Y: 200})
	next := 0
	for i, frame := range frames {
		var previous *image.NRGBA
		if frame.DisposeOp == apng.DISPOSE_OP_PREVIOUS {
			previous = imaging.Clone(canvas)
		}
		bounds := frame.Image.Bounds().Add(image.Pt(frame.XOffset, frame.YOffset))
		op := draw.Src
		if frame.BlendOp == apng.BLEND_OP_OVER {
			op = draw.Over
		}
		draw.Draw(canvas, bounds, frame.Image, frame.Image.Bounds().Min, op)
		if i == int(math.RoundToEven(float64(next*(len(frames)-1))/float64(count-1))) {
			thumb := imaging.Fit(canvas, 320, 320, imaging.Lanczos)
			cell := image.Pt(next%cols*324, next/cols*324)
			draw.Draw(result, image.Rect(0, 0, 320, 320).Add(cell), image.White, image.Point{}, draw.Src)
			origin := cell.Add(image.Pt((320-thumb.Bounds().Dx())/2, (320-thumb.Bounds().Dy())/2))
			draw.Draw(result, thumb.Bounds().Add(origin), thumb, image.Point{}, draw.Over)
			next++
		}
		switch frame.DisposeOp {
		case apng.DISPOSE_OP_BACKGROUND:
			draw.Draw(canvas, bounds, image.Transparent, image.Point{}, draw.Src)
		case apng.DISPOSE_OP_PREVIOUS:
			canvas = previous
		}
	}
	return jpegBytes(result, 90)
}

func normalizeCaption(text string) string {
	text = strings.ReplaceAll(strings.ReplaceAll(text, "[", "【"), "]", "】")
	return strings.Join(strings.Fields(text), " ")
}

func cleanCaption(text string) string {
	return prompts.Prefix(normalizeCaption(text), 120)
}

// StickerInfo 是表情包描述中决定是否收录的字段。
type StickerInfo struct {
	Reaction, Subject string
	Tags              []string
}

func stickerCaption(reaction, subject string) string {
	if subject != "" {
		return reaction + "；" + subject
	}
	return reaction
}

type captionCache struct {
	Caption  string `json:"caption"`
	Reaction string `json:"reaction,omitempty"`
	Subject  string `json:"subject,omitempty"`
}

// NoteSeen 增加表情包出现次数并更新最近出现时间；重压缩图片按结构化描述匹配回原图。
func (l *Library) NoteSeen(digest string) error {
	now := storage.Stamp(time.Now())
	res, err := l.DB.Exec(`UPDATE nyabot_stickers SET seen_count=seen_count+1,last_seen_at=? WHERE digest=? AND blocked=0`, now, digest)
	if err != nil {
		return err
	}
	if count, err := res.RowsAffected(); err != nil || count > 0 {
		return err
	}
	// 重压缩的图片只有描述缓存，按结构化 reaction/subject 归到库里的原图。
	cached, ok := readCaptionCache(digest)
	if !ok || cached.Reaction == "" {
		return nil
	}
	_, err = l.DB.Exec(`UPDATE nyabot_stickers SET seen_count=seen_count+1,last_seen_at=?
		WHERE digest=(SELECT digest FROM nyabot_stickers WHERE blocked=0 AND reaction=? AND subject=? LIMIT 1)
		AND NOT EXISTS(SELECT 1 FROM nyabot_stickers WHERE digest=?)`, now, cached.Reaction, cached.Subject, digest)
	return err
}

func captionPath(digest string) string {
	return filepath.Join(config.CacheDir, "caption", digest+".json")
}

func readCaptionCache(digest string) (captionCache, bool) {
	path := captionPath(digest)
	data, err := os.ReadFile(path)
	if err != nil {
		if !os.IsNotExist(err) {
			log.Warn().Err(err).Msg("读取图片缓存失败")
		}
		return captionCache{}, false
	}
	now := time.Now()
	if err := os.Chtimes(path, now, now); err != nil {
		log.Warn().Err(err).Msg("更新图片缓存时间失败")
	}
	var entry captionCache
	if err := json.Unmarshal(data, &entry); err != nil {
		log.Warn().Err(err).Msg("解析图片缓存失败")
		return captionCache{}, false
	}
	return entry, entry.Caption != ""
}

func writeCaptionCache(path string, entry captionCache) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(entry); err != nil {
		return err
	}
	return writeAtomic(path, bytes.TrimSuffix(buf.Bytes(), []byte("\n")))
}

// Describe 生成或读取按摘要缓存的图片描述；表情包先拼动图九宫格，可收录时返回 StickerInfo。
func (l *Library) Describe(ctx context.Context, group string, pic Picture, sticker bool) (string, *StickerInfo, error) {
	data, input, ext := pic.Data, pic.Input, pic.Ext
	path := captionPath(pic.Digest)
	if cached, ok := readCaptionCache(pic.Digest); ok {
		return cached.Caption, nil, nil
	}
	select {
	case captions <- struct{}{}:
	case <-ctx.Done():
		return "", nil, ctx.Err()
	}
	defer func() { <-captions }()
	prompt := prompts.ImageCaption
	if sticker {
		prompt = prompts.StickerCaption
		if grid, err := stickerGrid(data, ext); err != nil {
			log.Warn().Err(err).Msg("表情包拼图失败，使用首帧")
		} else if len(grid) > 0 {
			input.URL = dataURL("image/jpeg", grid)
		}
	}
	result, err := l.Model.Generate(ctx, group, prompts.JsonSystemPrompt, prompt, input)
	if err != nil {
		return "", nil, err
	}
	var keep *StickerInfo
	entry := captionCache{Caption: cleanCaption(result.Get("caption").Str)}
	if sticker {
		reaction := cleanCaption(result.Get("reaction").Str)
		subject := cleanCaption(result.Get("subject").Str)
		var tags []string
		for _, tag := range result.Get("tags").Array() {
			if prompts.StickerTag(tag.Str) && !slices.Contains(tags, tag.Str) {
				tags = append(tags, tag.Str)
			}
			if len(tags) == 3 {
				break
			}
		}
		if reaction != "" && result.Get("keep").Type == gjson.True && len(tags) > 0 {
			keep = &StickerInfo{reaction, subject, tags}
		}
		if reaction != "" {
			entry = captionCache{
				Caption:  stickerCaption(reaction, subject),
				Reaction: reaction,
				Subject:  subject,
			}
		} else {
			entry = captionCache{}
		}
	}
	if entry.Caption == "" {
		return "", nil, errors.New("图片描述为空")
	}
	if err := writeCaptionCache(path, entry); err != nil {
		log.Warn().Err(err).Msg("写入图片描述缓存失败")
	}
	return entry.Caption, keep, nil
}

// Collect 把通过筛选的表情包存入图库并计算向量；同描述条目会合并计数，已拉黑或已存在则跳过。
func (l *Library) Collect(ctx context.Context, group string, pic Picture, info StickerInfo, quoted bool) error {
	digest, ext, data := pic.Digest, pic.Ext, pic.Data
	caption, subject := info.Reaction, info.Subject
	encoded, err := json.Marshal(info.Tags)
	if err != nil {
		return err
	}
	var known bool
	if err := l.DB.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM nyabot_stickers WHERE digest=?)`, digest).Scan(&known); err != nil || known {
		return err
	}
	now := storage.Stamp(time.Now())
	file := filepath.Join(l.Settings.DataDir, "stickers", digest+"."+ext)

	vector, model := l.mediaVector(ctx, caption)
	l.mediaMu.Lock()
	defer l.mediaMu.Unlock()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return storage.Write(l.DB, func(tx *sql.Tx) error {
		// 并发计算向量期间可能已被其他群收录或拉黑。
		var twin string
		err := tx.QueryRow(`SELECT digest FROM nyabot_stickers WHERE blocked=0 AND reaction=? AND subject=? LIMIT 1`, caption, subject).Scan(&twin)
		if err == nil {
			if !quoted && twin != digest {
				_, err = tx.Exec(`UPDATE nyabot_stickers SET seen_count=seen_count+1,last_seen_at=? WHERE digest=?
				AND NOT EXISTS(SELECT 1 FROM nyabot_stickers WHERE digest=?)`, now, twin, digest)
			}
			return err
		}
		if !errors.Is(err, sql.ErrNoRows) {
			return err
		}
		seen := 1
		if quoted {
			seen = 0
		}
		res, err := tx.Exec(`INSERT OR IGNORE INTO nyabot_stickers(digest,ext,reaction,subject,tags,source_kind,source_id,
			embedding,embedding_model,blocked,created_at,seen_count,last_seen_at) VALUES(?,?,?,?,?,?,?,?,?,0,?,?,?)`,
			digest, ext, caption, subject, string(encoded), "group", group, vector, model, now, seen, now)
		if err != nil {
			return err
		}
		n, err := res.RowsAffected()
		if err != nil || n == 0 {
			return err
		}
		return writeAtomic(file, data)
	})
}
