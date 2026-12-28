// Package nyaturingtest 实现 QQ 群聊角色插件：接收 ZeroBot 事件，管理各群会话、记忆与聊天，
// 定时整理人设和记忆，并可选提供 WebConsole 只读查询接口。
package nyaturingtest

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/robfig/cron/v3"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"
	zero "github.com/wdvxdr1123/ZeroBot"
	"github.com/wdvxdr1123/ZeroBot/message"

	"autochat/plugins/nyaturingtest/chat"
	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/images"
	"autochat/plugins/nyaturingtest/persona"
	"autochat/plugins/nyaturingtest/storage"
	"autochat/plugins/nyaturingtest/webconsole"
)

// ErrUnconfigured 表示找不到插件配置，宿主可以只运行基础功能而不启动聊天插件。
var ErrUnconfigured = errors.New("缺少 plugins/nyaturingtest/config.json，聊天插件未启动")

// Plugin 持有插件进程级状态：已启用群的会话、定时任务、配置和数据库。
type Plugin struct {
	*chat.Runtime
	ctx      context.Context
	cancel   context.CancelFunc
	client   *http.Client
	jobs     *cron.Cron
	mu       sync.RWMutex
	adminMu  sync.Mutex
	sessions map[string]*chat.Session
	api      *http.Server
	started  time.Time
	handlers sync.WaitGroup
	namesMu  sync.Mutex
	namesAt  time.Time
	names    map[string]string
}

// Start 加载配置和已启用群，注册事件处理与定时任务；缺少默认配置时返回 ErrUnconfigured。
func Start(parent context.Context) (*Plugin, error) {
	cfg, err := config.Load()
	if os.IsNotExist(err) && os.Getenv("NYATURINGTEST_CONFIG_FILE") == "" {
		return nil, ErrUnconfigured
	}
	if err != nil {
		return nil, err
	}
	db, err := storage.Open(cfg.DataDir)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(parent)
	// 不自动跟随重定向，交由调用方处理。
	client := &http.Client{
		Transport:     http.DefaultTransport.(*http.Transport).Clone(),
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	store := webconsole.Open(cfg.ConsoleDB)
	searcher := clients.NewSearcher(client, store, cfg.Search)
	rt := &chat.Runtime{
		Action:     action,
		Online:     onlineBot,
		Store:      store,
		DB:         db,
		Settings:   cfg,
		HTTP:       client,
		Searcher:   searcher,
		Chat:       clients.New(db, client, "chat", cfg.Chat),
		Feedback:   clients.New(db, client, "feedback", cfg.Feedback),
		Background: clients.New(db, client, "background", cfg.Background),
	}
	for _, model := range []*clients.Client{rt.Chat, rt.Feedback, rt.Background} {
		model.Store = store
	}
	rt.Timeline = &persona.Timeline{DB: db, Client: rt.Background, HTTP: client, Searcher: searcher}
	rt.Images = &images.Library{DB: db, HTTP: client, Model: rt.Background, Settings: cfg}
	p := &Plugin{
		Runtime: rt, ctx: ctx, cancel: cancel, client: client,
		jobs:     cron.New(cron.WithChain(cron.SkipIfStillRunning(cronLogger{}))),
		sessions: make(map[string]*chat.Session),
		started:  time.Now(),
	}
	rt.Send = p.send
	rt.Timeline.Wake = p.wakePreset
	rt.Timeline.Context = ctx
	if err := p.load(); err != nil {
		p.Close()
		return nil, err
	}
	_, err = p.jobs.AddFunc("0 4 * * *", func() {
		if err := storage.Backup(db, cfg.DataDir); err != nil {
			p.Store.Warningf("定时备份失败: %v", err)
		}
	})
	if err != nil {
		p.Close()
		return nil, err
	}
	for _, kind := range []string{"message", "message_sent", "notice"} {
		zero.On(kind).SetPriority(99).Handle(p.handle)
	}
	if _, err := p.jobs.AddFunc("@every 1m", p.tick); err != nil {
		p.Close()
		return nil, err
	}
	if err := p.serve(); err != nil {
		p.Store.Warningf("WebConsole API 启动失败: %v", err)
	}
	for spec, sticker := range map[string]bool{"15 3 * * *": true, "20 3 * * *": false} {
		if _, err := p.jobs.AddFunc(spec, func() {
			if err := p.Images.Prune(sticker); err != nil {
				p.Store.Warningf("定时清理媒体失败: %v", err)
			}
		}); err != nil {
			p.Close()
			return nil, err
		}
	}
	for spec, job := range map[string]func(){"0 3 * * *": p.pruneCache, "30 3 * * *": p.maintain} {
		if _, err := p.jobs.AddFunc(spec, job); err != nil {
			p.Close()
			return nil, err
		}
	}
	p.jobs.Start()
	p.handlers.Go(p.tick)
	p.handlers.Go(func() { p.Images.BackfillStickers(p.ctx) })
	log.Info().Msgf("nyaturingtest 已加载 %d 个启用群", len(p.sessions))
	return p, nil
}

type cronLogger struct{}

func (cronLogger) Info(msg string, keysAndValues ...any) {
	log.Info().Fields(keysAndValues).Msg(msg)
}

func (cronLogger) Error(err error, msg string, keysAndValues ...any) {
	log.Error().Err(err).Fields(keysAndValues).Msg(msg)
}

func getBot(self int64) *zero.Ctx {
	if self == 0 {
		self = onlineBot()
		if self == 0 {
			return nil
		}
	}
	return zero.GetBot(self)
}

func onlineBot() int64 {
	var self int64
	zero.RangeBot(func(id int64, ctx *zero.Ctx) bool {
		if id != 0 && ctx != nil {
			self = id
			return false
		}
		return true
	})
	return self
}

func action(ctx context.Context, self int64, name string, params map[string]any) (gjson.Result, error) {
	bot := getBot(self)
	if bot == nil {
		return gjson.Result{}, fmt.Errorf("OneBot 已离线")
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	resp := bot.CallActionWithContext(ctx, name, params)
	if resp.Status != "ok" || resp.RetCode != 0 {
		return gjson.Result{}, fmt.Errorf("%s 失败 retcode=%d", name, resp.RetCode)
	}
	return resp.Data, nil
}

func (p *Plugin) wakePreset(preset string) {
	p.mu.RLock()
	defer p.mu.RUnlock()
	for _, s := range p.sessions {
		if s.Snapshot().Preset == preset {
			s.Wake()
		}
	}
}

func (p *Plugin) tick() {
	p.mu.RLock()
	groups := map[string]*chat.Session{}
	for _, s := range p.sessions {
		if s.Role.Name != "" {
			groups[s.Snapshot().Preset] = s
		}
	}
	p.mu.RUnlock()
	var decisions sync.WaitGroup
	for preset, s := range groups {
		decisions.Go(func() {
			if err := p.Timeline.Decide(p.ctx, preset, s.Role, false); err != nil && !errors.Is(err, context.Canceled) {
				p.Store.Warningf("定时更新人设状态失败: %v", err)
			}
		})
	}
	decisions.Wait()
}

func (p *Plugin) load() error {
	rows, err := p.DB.Query(`SELECT group_id FROM nyabot_enabled_groups`)
	if err != nil {
		return err
	}
	defer rows.Close()
	var ids []string
	for rows.Next() {
		var id string
		if err := rows.Scan(&id); err != nil {
			return err
		}
		ids = append(ids, id)
	}
	if err := rows.Err(); err != nil {
		return err
	}
	for _, id := range ids {
		s, err := p.Runtime.Start(p.ctx, id)
		if err != nil {
			return err
		}
		p.sessions[id] = s
	}
	return nil
}

// Close 停止定时任务和事件处理，等待各群 worker 与后台整理退出，再关闭数据库。
func (p *Plugin) Close() {
	p.cancel()
	if p.api != nil {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := p.api.Shutdown(shutdownCtx); err != nil {
			log.Error().Err(err).Msg("关闭 WebConsole API 失败")
		}
	}
	<-p.jobs.Stop().Done()
	// 与 handle 中的上下文检查和 Add 同步，保证 Wait 后不会再有新任务。
	p.mu.Lock()
	p.mu.Unlock()
	p.handlers.Wait()
	for _, s := range p.sessions {
		s.Stop()
	}
	p.Timeline.Wait()
	p.client.CloseIdleConnections()
	p.Store.Close()
	if err := p.DB.Close(); err != nil {
		log.Error().Err(err).Msg("关闭数据库失败")
	}
}

func (p *Plugin) disableLocked(group string, s *chat.Session) error {
	if _, err := p.DB.Exec(`DELETE FROM nyabot_enabled_groups WHERE group_id=?`, group); err != nil {
		return err
	}
	p.mu.Lock()
	delete(p.sessions, group)
	p.mu.Unlock()
	s.Stop()
	return nil
}

func (p *Plugin) disableGroup(group, reason string) {
	p.adminMu.Lock()
	defer p.adminMu.Unlock()
	if p.ctx.Err() != nil {
		return
	}
	p.mu.RLock()
	s := p.sessions[group]
	p.mu.RUnlock()
	if s == nil {
		return
	}
	if err := p.disableLocked(group, s); err != nil {
		p.Store.Warningf("自动关闭群 %s Autochat 失败: %v", group, err)
		return
	}
	p.Store.Warningf("群 %s %s，已自动关闭该群 Autochat（历史数据已保留）", group, reason)
}

func (p *Plugin) disableGroupAsync(group, reason string) {
	p.mu.RLock()
	if p.ctx.Err() != nil {
		p.mu.RUnlock()
		return
	}
	s := p.sessions[group]
	if s == nil {
		p.mu.RUnlock()
		return
	}
	s.Cancel()
	p.handlers.Add(1)
	p.mu.RUnlock()
	go func() {
		defer p.handlers.Done()
		p.disableGroup(group, reason)
	}()
}

func removedFromGroup(response zero.APIResponse) bool {
	return strings.Contains(response.Message+" "+response.Wording, "已被移出该群")
}

func (p *Plugin) send(ctx context.Context, self int64, group, content, target string, media images.Media) (string, error) {
	bot := getBot(self)
	if bot == nil {
		return "", fmt.Errorf("OneBot 已离线")
	}
	id, err := strconv.ParseInt(group, 10, 64)
	if err != nil {
		return "", err
	}
	segments := message.Message{}
	if target != "" {
		segments = append(segments, message.Reply(target))
	}
	if content != "" {
		segments = append(segments, message.Text(content))
	}
	if len(media.Data) > 0 {
		image := message.ImageBytes(media.Data)
		if media.Kind == "sticker" {
			image.Data["sub_type"] = "1"
		}
		segments = append(segments, image)
	}
	deadline, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	response := bot.CallActionWithContext(deadline, "send_group_msg", zero.Params{"group_id": id, "message": segments})
	msgID := response.Data.Get("message_id").String()
	if response.RetCode != 0 || msgID == "" {
		if removedFromGroup(response) {
			p.disableGroupAsync(group, "发送消息被拒（已被移出该群）")
		}
		if detail := cmp.Or(strings.TrimSpace(response.Wording), strings.TrimSpace(response.Message)); detail != "" {
			return "", fmt.Errorf("send_group_msg 失败 retcode=%d: %s", response.RetCode, detail)
		}
		return "", fmt.Errorf("send_group_msg 失败 retcode=%d", response.RetCode)
	}
	return msgID, nil
}
