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
	"maps"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/llm"
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
	"autochat/plugins/nyaturingtest/webconsole"
)

// Blocked 表示生图请求被上游拒绝（通常是内容安全策略）。
var Blocked = errors.New("生图被拒绝")

// MissingPortrait 表示自拍缺少可用的角色定妆照。
var MissingPortrait = errors.New("缺少定妆照")

// Media 是要发送或入库的图片/表情包数据及其描述信息。
type Media struct {
	Taken                          time.Time
	Data                           []byte
	Caption, Digest, Kind, Request string
	ID                             int64
}

var generationSlots = make(chan struct{}, 2)

// OpenAI SDK 用方括号编码数组和嵌套对象，省略空字段。
func writeField(writer *multipart.Writer, key string, value any) error {
	switch v := value.(type) {
	case map[string]any:
		for name, item := range v {
			if err := writeField(writer, key+"["+name+"]", item); err != nil {
				return err
			}
		}
	case []any:
		for _, item := range v {
			if err := writeField(writer, key+"[]", item); err != nil {
				return err
			}
		}
	default:
		if v != nil && v != "" {
			return writer.WriteField(key, fmt.Sprint(v))
		}
	}
	return nil
}

func (l *Library) generate(ctx context.Context, group, prompt string, portrait []byte) (image []byte, err error) {
	start := time.Now()
	defer func() {
		if errors.Is(err, Blocked) {
			err = &webconsole.CallError{Kind: "blocked", Err: err}
		}
		l.Model.Store.Call("image", l.Settings.Image.Model, group, start, err)
	}()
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
		if raw := options["imageConfig"]; raw != nil {
			extra, ok := raw.(map[string]any)
			if !ok {
				return nil, fmt.Errorf("imageConfig 必须是对象")
			}
			maps.Copy(imageConfig, extra)
		}
		delete(options, "imageConfig")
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
				if err := writeField(writer, k, v); err != nil {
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
		if e.Provider == "google" {
			raw, err := io.ReadAll(io.LimitReader(resp.Body, 4096))
			if err != nil {
				return nil, errors.Join(Blocked, err)
			}
			if reason := gjson.GetBytes(raw, "error.message").Str; reason != "" {
				return nil, fmt.Errorf("%w: %s", Blocked, prompts.Prefix(reason, 200))
			}
			if text := strings.TrimSpace(string(raw)); text != "" {
				return nil, fmt.Errorf("%w: %s", Blocked, prompts.Prefix(text, 200))
			}
		}
		return nil, Blocked
	}
	if resp.StatusCode/100 != 2 {
		raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, webconsole.HTTPError(resp.StatusCode, string(raw))
	}
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if !gjson.ValidBytes(raw) {
		return nil, errors.New("生图返回非法 JSON")
	}
	result := gjson.ParseBytes(raw)
	if !result.IsObject() {
		return nil, errors.New("生图响应不是对象")
	}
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
		reason := result.Get("promptFeedback.blockReason").Str
		finish := result.Get(`candidates.#(finishReason).finishReason`).Str
		return nil, fmt.Errorf("%w: blockReason=%s finishReason=%s", Blocked, prompts.Prefix(reason, 100), prompts.Prefix(finish, 100))
	}
	if text := result.Get("data.0.b64_json").Str; text != "" {
		return base64.StdEncoding.DecodeString(text)
	}
	download, stop := context.WithTimeout(parent, e.Duration())
	defer stop()
	address := result.Get("data.0.url").Str
	if address == "" {
		return nil, errors.New("生图返回缺少图片数据和地址")
	}
	// 生图下载与内联图片使用相同的大小策略，独立计算下载超时。
	req, err = http.NewRequestWithContext(download, http.MethodGet, address, nil)
	if err != nil {
		return nil, err
	}
	res, err := l.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode/100 != 2 {
		raw, _ := io.ReadAll(io.LimitReader(res.Body, 4096))
		return nil, webconsole.HTTPError(res.StatusCode, string(raw))
	}
	data, err := io.ReadAll(res.Body)
	if err == nil && len(data) == 0 {
		return nil, errors.New("生图下载为空")
	}
	return data, err
}

// Photo 生成一张新照片：自拍会附上定妆照，先用后台模型改写提示词，再调用生图接口并补充描述。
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
	data, err := l.generate(ctx, group, rewrite, portrait)
	if err != nil {
		return Media{}, err
	}
	img, _, err := decode(data, false)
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
		l.Model.Store.Warningf("照片描述失败，使用拍摄需求: %v", err)
		caption = normalizeCaption(describe)
	}
	return Media{Data: jpeg, Caption: caption, Kind: kind, Request: describe, Digest: digest, Taken: now}, nil
}

// OldPhoto 从相册读取一条旧照片记录的文件和数据。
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

// Discard 清理尚未发送的新照片文件或临时记录。
func (l *Library) Discard(m Media) {
	if m.Taken.IsZero() {
		return
	}
	l.mediaMu.Lock()
	defer l.mediaMu.Unlock()
	if err := l.cleanup(m.Digest, "jpg", false); err != nil {
		log.Warn().Err(err).Msg("清理旧照片文件失败")
	}
}

// Sent 在媒体发送成功后更新最近发送时间；新照片会同时落盘、建索引并计算向量。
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
