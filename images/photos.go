package images

import (
	"bytes"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"maps"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/llm"
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

var Blocked = errors.New("生图被拒绝")
var MissingPortrait = errors.New("缺少定妆照")

type Media struct {
	Taken                          time.Time
	Data                           []byte
	Caption, Digest, Kind, Request string
	ID                             int64
}

var generationSlots = make(chan struct{}, 2)

func (l *Library) generate(ctx context.Context, prompt string, portrait []byte) ([]byte, error) {
	select {
	case generationSlots <- struct{}{}:
		defer func() { <-generationSlots }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	e := l.Settings.Image
	url := strings.TrimRight(e.URL, "/")
	var buf bytes.Buffer
	contentType := "application/json"
	encoded := base64.StdEncoding.EncodeToString(portrait)
	if e.Provider == "google" {
		url += "/models/" + e.Model + ":generateContent"
		parts := []map[string]any{{"text": prompt}}
		if len(portrait) > 0 {
			parts = append(parts, map[string]any{"inline_data": map[string]string{"mime_type": "image/jpeg", "data": encoded}})
		}
		options := map[string]any{"responseModalities": []string{"TEXT", "IMAGE"}}
		maps.Copy(options, e.Extra)
		imageConfig := map[string]any{}
		if e.Size != "" {
			imageConfig["imageSize"] = e.Size
		}
		if e.AspectRatio != "" {
			imageConfig["aspectRatio"] = e.AspectRatio
		}
		if extra, ok := options["imageConfig"].(map[string]any); ok {
			maps.Copy(imageConfig, extra)
		}
		if len(imageConfig) > 0 {
			options["imageConfig"] = imageConfig
		}
		body := map[string]any{"contents": []any{map[string]any{"role": "user", "parts": parts}}, "generationConfig": options}
		if err := json.NewEncoder(&buf).Encode(body); err != nil {
			return nil, err
		}
	} else {
		body := map[string]any{"prompt": prompt, "model": e.Model, "n": 1}
		if e.Size != "" {
			body["size"] = e.Size
		}
		if e.Quality != "" {
			body["quality"] = e.Quality
		}
		maps.Copy(body, e.Extra)
		if len(portrait) > 0 && e.Provider == "openai" {
			url += "/images/edits"
			writer := multipart.NewWriter(&buf)
			for k, v := range body {
				if err := writer.WriteField(k, fmt.Sprint(v)); err != nil {
					return nil, err
				}
			}
			file, err := writer.CreatePart(textproto.MIMEHeader{
				"Content-Disposition": {`form-data; name="image"; filename="portrait.jpg"`}, "Content-Type": {"image/jpeg"},
			})
			if err != nil {
				return nil, err
			}
			if _, err = file.Write(portrait); err != nil {
				return nil, err
			}
			if err := writer.Close(); err != nil {
				return nil, err
			}
			contentType = writer.FormDataContentType()
		} else {
			url += "/images/generations"
			if len(portrait) > 0 {
				body["image"] = "data:image/jpeg;base64," + encoded
			}
			if err := json.NewEncoder(&buf).Encode(body); err != nil {
				return nil, err
			}
		}
	}
	parent := ctx
	ctx, cancel := context.WithTimeout(ctx, e.Duration())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "POST", url, &buf)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", contentType)
	if e.Provider == "google" {
		req.Header.Set("x-goog-api-key", e.Key)
	} else {
		req.Header.Set("Authorization", "Bearer "+e.Key)
	}
	resp, err := l.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode == 400 {
		return nil, Blocked
	}
	if resp.StatusCode/100 != 2 {
		return nil, fmt.Errorf("生图 HTTP %d", resp.StatusCode)
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	result := gjson.ParseBytes(raw)
	if e.Provider == "google" {
		for _, candidate := range result.Get("candidates").Array() {
			for _, part := range candidate.Get("content.parts").Array() {
				for _, key := range []string{"inlineData.data", "inline_data.data"} {
					if text := part.Get(key).Str; text != "" {
						return base64.StdEncoding.DecodeString(text)
					}
				}
			}
		}
		return nil, Blocked
	}
	if text := result.Get("data.0.b64_json").Str; text != "" {
		return base64.StdEncoding.DecodeString(text)
	}
	download, stop := context.WithTimeout(parent, e.Duration())
	defer stop()
	return l.Fetch(download, result.Get("data.0.url").Str)
}

func (l *Library) Photo(ctx context.Context, group string, role config.Preset, kind, describe string) (Media, error) {
	now := time.Now()
	line := fmt.Sprintf("拍摄时间：%d 月 %s，光线、天色和季节按这个时间来。", now.Month(), now.Format("15:04"))
	var portrait []byte
	var images []llm.Image
	parts := []string{"一张用手机随手拍的照片：" + describe, line, prompts.PhotoSceneCamera, prompts.PhotoClean}
	reference := "没有人的照片，没有参考图"
	if kind == "selfie" {
		if !filepath.IsLocal(role.Portrait) {
			return Media{}, MissingPortrait
		}
		var err error
		portrait, err = os.ReadFile(filepath.Join(config.PresetDir, role.Portrait))
		if err != nil {
			return Media{}, errors.Join(MissingPortrait, err)
		}
		parts = []string{prompts.PhotoSelfieStyle, "一张她用手机自拍的照片：" + describe}
		if role.Appearance != "" {
			parts = append(parts, "她的样子："+role.Appearance)
		}
		parts = append(parts, line, prompts.PhotoSelfieCamera, prompts.PhotoClean)
		reference = "自拍，附图是她的参考图"
		images = append(images, llm.Image{Label: "她的参考图", URL: "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(portrait)})
	} else if kind != "scene" {
		return Media{}, errors.New("照片类型无效")
	}
	prompt := prompts.Render(prompts.PhotoRewrite, map[string]string{"request": strings.Join(parts, "\n\n"), "reference": reference})
	result, err := l.Model.Generate(ctx, group, prompts.JsonSystemPrompt, prompt, images...)
	if err != nil {
		return Media{}, err
	}
	rewrite := strings.TrimSpace(result.Get("prompt").Str)
	if rewrite == "" {
		return Media{}, errors.New("生图提示为空")
	}
	data, err := l.generate(ctx, rewrite, portrait)
	if err != nil {
		return Media{}, err
	}
	img, _, err := decode(data)
	if err != nil {
		return Media{}, err
	}
	jpeg, err := jpegBytes(img, 88)
	if err != nil {
		return Media{}, err
	}
	digest := fmt.Sprintf("%x", sha1.Sum(jpeg))
	input := llm.Image{Label: "她自己拍的这张", URL: "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpeg)}
	caption, _, err := l.Describe(ctx, group, Picture{jpeg, input, "jpg", digest}, false)
	if err != nil {
		log.Printf("照片描述失败，使用拍摄需求: %v", err)
		caption = normalizeCaption(describe)
	}
	return Media{Data: jpeg, Caption: caption, Kind: kind, Request: describe, Digest: digest, Taken: now}, nil
}

func (l *Library) OldPhoto(ctx context.Context, preset string, m Media) (Media, error) {
	l.mediaMu.Lock()
	defer l.mediaMu.Unlock()
	err := l.DB.QueryRowContext(ctx, `SELECT digest,caption FROM nyabot_photos WHERE id=? AND preset=?`, m.ID, preset).Scan(&m.Digest, &m.Caption)
	if err != nil {
		return Media{}, err
	}
	m.Data, err = os.ReadFile(filepath.Join(l.Settings.DataDir, "photos", m.Digest+".jpg"))
	if err == nil && len(m.Data) == 0 {
		err = errors.New("旧照文件为空")
	}
	return m, err
}

func (l *Library) Discard(m Media) {
	if m.Taken.IsZero() {
		return
	}
	l.mediaMu.Lock()
	defer l.mediaMu.Unlock()
	if err := l.cleanup(m.Digest, "jpg", false); err != nil {
		log.Print(err)
	}
}

func (l *Library) Sent(ctx context.Context, group, preset string, m Media) error {
	now := storage.Stamp(time.Now())
	if m.Kind == "sticker" {
		_, err := l.DB.Exec(`UPDATE nyabot_stickers SET last_sent_at=? WHERE digest=?`, now, m.Digest)
		return err
	}
	if m.ID != 0 {
		_, err := l.DB.Exec(`UPDATE nyabot_photos SET last_sent_at=? WHERE id=? AND preset=?`, now, m.ID, preset)
		return err
	}
	now = storage.Stamp(m.Taken)
	text, err := memory.PhotoText(m.Caption, now[:10])
	if err != nil {
		return err
	}
	vector, model := l.mediaVector(ctx, text)
	l.mediaMu.Lock()
	defer l.mediaMu.Unlock()
	if err := writeAtomic(filepath.Join(l.Settings.DataDir, "photos", m.Digest+".jpg"), m.Data); err != nil {
		return err
	}
	_, err = l.DB.Exec(`INSERT INTO nyabot_photos(session_id,preset,kind,request,caption,digest,embedding,embedding_model,created_at,last_sent_at)
		VALUES(?,?,?,?,?,?,?,?,?,?)`, group, preset, m.Kind, m.Request, m.Caption, m.Digest, vector, model, now, now)
	if err != nil {
		return errors.Join(err, l.cleanup(m.Digest, "jpg", false))
	}
	return nil
}
