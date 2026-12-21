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

const PresetDir = "config/nyaturingtest/nya_presets"
const BackupDir = "data/nyaturingtest_backups"
const CacheDir = "cache/nyaturingtest/image_cache"

type Endpoint struct {
	Key           string `json:"api_key"`
	URL           string `json:"base_url"`
	Model         string
	Reasoning     string `json:"reasoning_effort"`
	MaxTokens     int64  `json:"max_tokens"`
	ContextTokens int    `json:"context_tokens"`
	Timeout       float64
}

func (e Endpoint) Duration() time.Duration { return time.Duration(e.Timeout * float64(time.Second)) }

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
	for name, e := range map[string]*Endpoint{"chat": &s.Chat, "feedback": &s.Feedback, "background": &s.Background} {
		e.Key = strings.TrimSpace(e.Key)
		e.Model = strings.TrimSpace(e.Model)
		e.URL = strings.TrimSpace(e.URL)
		if e.Key == "" || e.URL == "" || e.Model == "" || e.Timeout <= 0 || e.MaxTokens <= 0 {
			return nil, fmt.Errorf("%s 的 api_key、base_url、model、timeout 或 max_tokens 无效", name)
		}
	}
	if int64(s.Background.ContextTokens) <= s.Background.MaxTokens {
		return nil, fmt.Errorf("background.context_tokens 必须大于 max_tokens")
	}
	s.Search.URL = strings.TrimSpace(s.Search.URL)
	s.Search.Key = strings.TrimSpace(s.Search.Key)
	if s.Search.URL == "" {
		return nil, fmt.Errorf("web_search.base_url 不能为空")
	}
	switch s.Image.Provider {
	case "openai", "ark", "google":
	default:
		return nil, fmt.Errorf("不支持的 image.provider %q", s.Image.Provider)
	}
	return s, nil
}

type Preset struct {
	Name, Seed, Appearance, Portrait string
	AsOf                             string `json:"as_of"`
	Profile, Aliases, Knowledges     []string
	BottomLines                      []string `json:"bottom_lines"`
	Hidden                           bool
}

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
