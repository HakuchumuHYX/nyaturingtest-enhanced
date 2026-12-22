// Package config 加载并校验插件配置与角色预设。
package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/rs/zerolog/log"
)

// PresetDir 是角色预设目录，相对进程工作目录解析。
const PresetDir = "config/nyaturingtest/nya_presets"

// BackupDir 是自动备份输出目录，相对进程工作目录解析。
const BackupDir = "data/nyaturingtest_backups"

// CacheDir 是图片缓存目录，相对进程工作目录解析。
const CacheDir = "cache/nyaturingtest/image_cache"

// Endpoint 描述一个模型或外部服务的地址、密钥和超时等参数。
type Endpoint struct {
	Key           string `json:"api_key"`
	URL           string `json:"base_url"`
	Model         string
	Reasoning     string `json:"reasoning_effort"`
	MaxTokens     int64  `json:"max_tokens"`
	ContextTokens int    `json:"context_tokens"`
	Timeout       float64
}

// Duration 返回端点配置的请求超时时间。
func (e Endpoint) Duration() time.Duration { return time.Duration(e.Timeout * float64(time.Second)) }

// Settings 是插件配置文件映射后的完整运行配置。
type Settings struct {
	Chat, Feedback, Background, Embedding Endpoint
	Search                                Endpoint `json:"web_search"`
	Rerank                                struct {
		Endpoint
		Threshold        float64
		SummaryThreshold float64 `json:"summary_threshold"`
	}
	Image struct {
		Endpoint
		Provider, Quality, Size string
		AspectRatio             string         `json:"aspect_ratio"`
		Extra                   map[string]any `json:"extra_body"`
	}
	BrowserPath   string `json:"playwright_browsers_path"`
	ConsoleDB     string `json:"webconsole_db"`
	ConsoleToken  string `json:"console_token"`
	ConsoleListen string `json:"console_listen"`
	DataDir       string `json:"-"`
}

func path(key, fallback string) string {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	if strings.HasPrefix(value, "~/") {
		return filepath.Join(os.Getenv("HOME"), value[2:])
	}
	return value
}

// Load 读取配置文件（可用 NYATURINGTEST_CONFIG_FILE 指定），填充默认值并校验必填项。
func Load() (*Settings, error) {
	file := path("NYATURINGTEST_CONFIG_FILE", "plugins/nyaturingtest/config.json")
	data, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	s := &Settings{DataDir: path("NYATURINGTEST_DATA_DIR", "data/nyaturingtest"), ConsoleListen: "127.0.0.1:12452"}
	s.Chat = Endpoint{MaxTokens: 4096, Timeout: 180, Reasoning: "low"}
	s.Feedback = Endpoint{MaxTokens: 2048, Timeout: 60}
	s.Background = s.Feedback
	s.Background.Timeout = 240
	s.Background.ContextTokens = 1_000_000
	s.Embedding = Endpoint{Model: "Qwen/Qwen3-Embedding-0.6B", URL: "https://api.siliconflow.cn/v1", Timeout: 30}
	s.Rerank.Endpoint = Endpoint{Model: "Qwen/Qwen3-Reranker-4B", URL: "https://api.siliconflow.cn/v1/rerank", Timeout: 30}
	s.Rerank.Threshold = .1
	s.Rerank.SummaryThreshold = .8
	s.Search = Endpoint{URL: "https://api.deepseek.com/v1/tools", Timeout: 5}
	s.Image.Provider = "openai"
	s.Image.Quality = "medium"
	s.Image.Timeout = 130
	if err = json.Unmarshal(data, s); err != nil {
		return nil, fmt.Errorf("%s: %w", file, err)
	}
	for _, e := range []*Endpoint{&s.Chat, &s.Feedback, &s.Background, &s.Embedding, &s.Rerank.Endpoint, &s.Search, &s.Image.Endpoint} {
		e.URL = strings.TrimRight(strings.TrimSpace(e.URL), "/")
	}
	for name, e := range map[string]*Endpoint{"chat": &s.Chat, "feedback": &s.Feedback, "background": &s.Background} {
		e.Key = strings.TrimSpace(e.Key)
		e.Model = strings.TrimSpace(e.Model)
		if e.Key == "" || e.URL == "" || e.Model == "" || e.Timeout <= 0 || e.MaxTokens <= 0 {
			return nil, fmt.Errorf("%s 的 api_key、base_url、model、timeout 或 max_tokens 无效", name)
		}
	}
	if int64(s.Background.ContextTokens) <= s.Background.MaxTokens {
		return nil, fmt.Errorf("background.context_tokens 必须大于 max_tokens")
	}
	s.Embedding.Key = strings.TrimSpace(s.Embedding.Key)
	if (s.Embedding.Key != "" || s.Embedding.URL != "") && s.Embedding.Timeout <= 0 {
		return nil, fmt.Errorf("embedding.timeout 必须大于 0")
	}
	s.Rerank.Key = strings.TrimSpace(s.Rerank.Key)
	if (s.Rerank.Key != "" || s.Rerank.URL != "") && s.Rerank.Timeout <= 0 {
		return nil, fmt.Errorf("rerank.timeout 必须大于 0")
	}
	s.Search.Key = strings.TrimSpace(s.Search.Key)
	if s.Search.URL == "" {
		return nil, fmt.Errorf("web_search.base_url 不能为空")
	}
	if s.Search.Key != "" && s.Search.Timeout <= 0 {
		return nil, fmt.Errorf("web_search.timeout 必须大于 0")
	}
	s.Image.Model = strings.TrimSpace(s.Image.Model)
	if s.Image.Model != "" && s.Image.Timeout <= 0 {
		return nil, fmt.Errorf("image.timeout 必须大于 0")
	}
	switch s.Image.Provider {
	case "openai", "ark", "google":
	default:
		return nil, fmt.Errorf("不支持的 image.provider %q", s.Image.Provider)
	}
	return s, nil
}

// Preset 是单个角色预设文件的内容，包括初始设定、外观和参考图。
type Preset struct {
	Name, Seed, Appearance, Portrait string
	AsOf                             string `json:"as_of"`
	Profile, Aliases, Knowledges     []string
	BottomLines                      []string `json:"bottom_lines"`
	Hidden                           bool
}

// Presets 扫描预设目录并加载所有合法预设，按文件名建立索引。
func Presets() map[string]Preset {
	result := make(map[string]Preset)
	files, err := filepath.Glob(filepath.Join(PresetDir, "*.json"))
	if err != nil {
		log.Error().Err(err).Msg("扫描预设目录失败")
		return result
	}
	for _, file := range files {
		var p struct {
			Preset
			Seed *string `json:"seed"`
		}
		data, err := os.ReadFile(file)
		if err == nil {
			err = json.Unmarshal(data, &p)
		}
		if err != nil {
			log.Warn().Err(err).Str("file", file).Msg("预设加载失败")
			continue
		}
		if p.Seed == nil || p.Name == "" || p.AsOf == "" || p.Profile == nil || p.BottomLines == nil {
			log.Warn().Str("file", file).Msg("预设缺少必填字段")
			continue
		}
		p.Preset.Seed = *p.Seed
		result[filepath.Base(file)] = p.Preset
	}
	return result
}
