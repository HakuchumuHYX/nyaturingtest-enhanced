package images

import (
	"bytes"
	"context"
	"crypto/sha1"
	"database/sql"
	"encoding/base64"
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
	"log"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/disintegration/imaging"
	"github.com/gen2brain/webp"
	"github.com/kettek/apng"
	"github.com/tidwall/gjson"

	"hakubot-autochat/plugins/nyaturingtest/config"
	"hakubot-autochat/plugins/nyaturingtest/llm"
	"hakubot-autochat/plugins/nyaturingtest/prompts"
	"hakubot-autochat/plugins/nyaturingtest/storage"
)

type Library struct {
	DB       *sql.DB
	HTTP     *http.Client
	Settings *config.Settings
	Model    *llm.Client
}

var downloads = make(chan struct{}, 3)
var captions = make(chan struct{}, 4)

const maxBytes = 16 << 20

func (l *Library) Fetch(ctx context.Context, url string) ([]byte, error) {
	select {
	case downloads <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	defer func() { <-downloads }()
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return nil, err
	}
	res, err := l.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode != 200 || res.ContentLength > maxBytes {
		return nil, fmt.Errorf("取图失败: HTTP %d 大小 %d", res.StatusCode, res.ContentLength)
	}
	data, err := io.ReadAll(io.LimitReader(res.Body, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxBytes {
		return nil, errors.New("图片超过 16 MiB")
	}
	return data, nil
}

func decode(data []byte) (image.Image, string, error) {
	cfg, format, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, "", err
	}
	if cfg.Width*cfg.Height > 4096*4096 {
		return nil, "", errors.New("图片像素超限")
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

func jpegBytes(img image.Image) ([]byte, error) {
	canvas := imaging.New(img.Bounds().Dx(), img.Bounds().Dy(), color.White)
	draw.Draw(canvas, canvas.Bounds(), img, img.Bounds().Min, draw.Over)
	var out bytes.Buffer
	err := jpeg.Encode(&out, canvas, &jpeg.Options{Quality: 90})
	return out.Bytes(), err
}

// Chat 只看原图首帧。描述请求可能比看群等待时间更长，先把原图交给会话。
func Prepare(data []byte) (llm.Image, string, error) {
	img, ext, err := decode(data)
	if err != nil {
		return llm.Image{}, "", err
	}
	img = imaging.Fit(img, 1280, 1280, imaging.Lanczos)
	var payload []byte
	mime := "jpeg"
	if ext == "png" {
		var out bytes.Buffer
		err = png.Encode(&out, img)
		payload = out.Bytes()
		mime = "png"
	} else {
		payload, err = jpegBytes(img)
	}
	if err != nil {
		return llm.Image{}, "", err
	}
	return llm.Image{URL: "data:image/" + mime + ";base64," + base64.StdEncoding.EncodeToString(payload)}, ext, nil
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
	frames, err := animation(data, ext)
	if err != nil || len(frames) < 2 {
		return nil, err
	}
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil {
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
	return jpegBytes(result)
}

func normalizeCaption(text string) string {
	text = strings.ReplaceAll(strings.ReplaceAll(text, "[", "【"), "]", "】")
	return strings.Join(strings.Fields(text), " ")
}

func cleanCaption(text string) string {
	return prompts.Prefix(normalizeCaption(text), 120)
}

func (l *Library) Describe(ctx context.Context, group string, data []byte, input llm.Image, ext string, sticker bool) (string, error) {
	select {
	case captions <- struct{}{}:
	case <-ctx.Done():
		return "", ctx.Err()
	}
	defer func() { <-captions }()
	digest := fmt.Sprintf("%x", sha1.Sum(data))
	path := filepath.Join(config.CacheDir, "caption", digest+".txt")
	if sticker {
		_, err := l.DB.Exec(`UPDATE nyabot_stickers SET seen_count=seen_count+1,last_seen_at=? WHERE digest=? AND blocked=0`, storage.Stamp(time.Now()), digest)
		if err != nil {
			log.Print(err)
		}
	}
	if cached, err := os.ReadFile(path); err == nil {
		now := time.Now()
		if err := os.Chtimes(path, now, now); err != nil {
			log.Print(err)
		}
		return string(cached), nil
	} else if !os.IsNotExist(err) {
		log.Print(err)
	}
	prompt := prompts.ImageCaption
	if sticker {
		prompt = prompts.StickerCaption
		if grid, err := stickerGrid(data, ext); err != nil {
			log.Printf("表情包拼图失败，使用首帧: %v", err)
		} else if len(grid) > 0 {
			input.URL = "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(grid)
		}
	}
	result, err := l.Model.Generate(ctx, group, prompts.JsonSystemPrompt, prompt, input)
	if err != nil {
		return "", err
	}
	caption := cleanCaption(result.Get("caption").Str)
	if sticker {
		caption = cleanCaption(result.Get("reaction").Str)
		subject := cleanCaption(result.Get("subject").Str)
		var tags []string
		if result.Get("tags").IsArray() {
			for _, tag := range result.Get("tags").Array() {
				if prompts.StickerTag(tag.Str) && !slices.Contains(tags, tag.Str) {
					tags = append(tags, tag.Str)
				}
				if len(tags) == 3 {
					break
				}
			}
		}
		if caption != "" && result.Get("keep").Type == gjson.True && len(tags) > 0 {
			encoded, err := json.Marshal(tags)
			if err != nil {
				return "", err
			}
			now := storage.Stamp(time.Now())
			file := filepath.Join(l.Settings.DataDir, "stickers", digest+"."+ext)
			if err := os.MkdirAll(filepath.Dir(file), 0750); err != nil {
				return "", err
			}
			vector, model := l.mediaVector(ctx, caption)
			if err := storage.Write(l.DB, func(tx *sql.Tx) error {
				// 同一描述的重压缩图片只增加原记录的出现次数。
				res, err := tx.Exec(`UPDATE nyabot_stickers SET seen_count=seen_count+1,last_seen_at=?
					WHERE digest=(SELECT digest FROM nyabot_stickers WHERE blocked=0 AND reaction=? AND subject=? LIMIT 1)
					AND NOT EXISTS(SELECT 1 FROM nyabot_stickers WHERE digest=?)`, now, caption, subject, digest)
				if err != nil {
					return err
				}
				if n, err := res.RowsAffected(); err != nil || n > 0 {
					return err
				}
				res, err = tx.Exec(`INSERT OR IGNORE INTO nyabot_stickers(digest,ext,reaction,subject,tags,source,
					embedding,embedding_model,blocked,created_at,seen_count,last_seen_at) VALUES(?,?,?,?,?,?,?,?,0,?,1,?)`,
					digest, ext, caption, subject, string(encoded), "group:"+group, vector, model, now, now)
				if err != nil {
					return err
				}
				n, err := res.RowsAffected()
				if err != nil || n == 0 {
					return err
				}
				return os.WriteFile(file, data, 0600)
			}); err != nil {
				log.Print(err)
			}
		}
		if caption != "" && subject != "" {
			caption += "；" + subject
		}
	}
	if caption == "" {
		return "", errors.New("图片描述为空")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0750); err != nil {
		log.Print(err)
	} else if err := os.WriteFile(path, []byte(caption), 0600); err != nil {
		log.Print(err)
	}
	return caption, nil
}
