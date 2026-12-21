package chat

import (
	"context"
	"database/sql"
	"math"
	"net/http"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/images"
	"autochat/plugins/nyaturingtest/llm"
	"autochat/plugins/nyaturingtest/memory"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/persona"
	"autochat/plugins/nyaturingtest/storage"
	"autochat/plugins/nyaturingtest/webconsole"
)

type Runtime struct {
	// 配额属于群，禁用后重新启用也要沿用。
	limitsMu                   sync.Mutex
	limits                     map[string]*groupLimits
	Action                     func(context.Context, int64, string, map[string]any) (gjson.Result, error)
	faces                      sync.Mutex
	faceNames, faceIDs         map[string]string
	reactionPrompt             string
	Images                     *images.Library
	Store                      *webconsole.Store
	Timeline                   *persona.Timeline
	HTTP                       *http.Client
	DB                         *sql.DB
	Settings                   *config.Settings
	Feedback, Chat, Background *llm.Client
	Send                       func(context.Context, int64, string, string, string, images.Media) (string, error)
}

type groupLimits struct {
	queryMu     sync.Mutex
	queries     map[string]time.Time
	lastAttempt time.Time
	attempts    int
}

type Session struct {
	*Runtime
	*groupLimits
	photoReady  time.Time
	photoTimes  []time.Time
	background  sync.WaitGroup
	activeTasks atomic.Int64
	originals   map[string][]llm.Image
	recalled    map[string]string
	ID          string
	Role        config.Preset
	index       memory.Index
	ctx         context.Context
	cancel      context.CancelFunc
	done        chan struct{}
	wake        chan struct{}
	// 每次重置或换预设都停掉旧 Session，旧 worker 退出后再发布新实例。
	mu                           sync.Mutex
	sending                      sync.Mutex
	self                         int64
	state                        storage.State
	history, processing, pending []messages.Message
	partners                     map[string]bool
	lastLook, mutedUntil         time.Time
	groupInfoAt                  time.Time
	groupInfo                    string
}

func (rt *Runtime) Start(parent context.Context, id string) (*Session, error) {
	state, err := storage.Load(rt.DB, id)
	if err == sql.ErrNoRows {
		rt.Store.Warningf("已启用的群 %s 缺少会话，初始化为空预设", id)
		return rt.Reconfigure(parent, id, "", nil, false)
	}
	if err != nil {
		return nil, err
	}
	history, err := storage.History(rt.DB, id, time.Now(), 200)
	if err != nil {
		return nil, err
	}
	return rt.startWorker(parent, id, state, history, nil, false), nil
}

// 修改和重新读取在同一事务内完成。读取失败时仍能用旧快照恢复 worker。
func (rt *Runtime) Reconfigure(parent context.Context, id, preset string, previous *Session, reset bool) (*Session, error) {
	if previous != nil {
		previous.Stop()
	}
	var state storage.State
	var history []messages.Message
	err := storage.Write(rt.DB, func(tx *sql.Tx) error {
		var err error
		if reset {
			err = storage.Reset(tx, id)
		} else {
			err = storage.Enable(tx, id, preset)
		}
		if err != nil {
			return err
		}
		state, err = storage.Load(tx, id)
		if err != nil {
			return err
		}
		history, err = storage.History(tx, id, time.Now(), 200)
		return err
	})
	if err != nil {
		if previous == nil {
			return nil, err
		}
		previous.mu.Lock()
		state, history = previous.state, slices.Clone(previous.history)
		previous.mu.Unlock()
		reset = false
	}
	return rt.startWorker(parent, id, state, history, previous, reset), err
}

func (rt *Runtime) startWorker(parent context.Context, id string, state storage.State, history []messages.Message, previous *Session, reset bool) *Session {
	rt.limitsMu.Lock()
	if rt.limits == nil {
		rt.limits = make(map[string]*groupLimits)
	}
	limits := rt.limits[id]
	if limits == nil {
		limits = &groupLimits{queries: make(map[string]time.Time)}
		rt.limits[id] = limits
	}
	rt.limitsMu.Unlock()
	role, ok := config.Presets()[state.Preset]
	if !ok && state.Preset != "" {
		rt.Store.Warningf("群 %s 预设 %s 不存在，暂停发言", id, state.Preset)
	}
	if state.Life == "" {
		state.Life = role.Seed
	}
	ctx, cancel := context.WithCancel(parent)
	s := &Session{
		index:   memory.Index{Store: rt.Store, DB: rt.DB, HTTP: rt.HTTP, Config: rt.Settings, Group: id},
		Runtime: rt, groupLimits: limits, ID: id, Role: role, state: state, history: history,
		ctx: ctx, cancel: cancel, done: make(chan struct{}), wake: make(chan struct{}, 1),
	}
	if previous != nil {
		previous.mu.Lock()
		s.self = previous.self
		s.mutedUntil = previous.mutedUntil
		s.photoReady, s.photoTimes = previous.photoReady, previous.photoTimes
		s.groupInfo, s.groupInfoAt = previous.groupInfo, previous.groupInfoAt
		if !reset {
			s.lastLook, s.partners = previous.lastLook, previous.partners
		}
		previous.mu.Unlock()
	}
	go s.worker()
	s.background.Go(func() {
		ticker := time.NewTicker(5 * time.Minute)
		defer ticker.Stop()
		for {
			select {
			case <-s.ctx.Done():
				return
			case <-ticker.C:
				if s.Role.Name != "" {
					if err := s.index.Digest(s.ctx, s.Background, s.Role.Name, s.Snapshot().Notes); err != nil {
						s.Store.Warningf("分段整理失败: %v", err)
					}
				}
			}
		}
	})
	return s
}

func (s *Session) Stop() {
	s.cancel()
	<-s.done
	s.background.Wait()
}

func (s *Session) Context() context.Context { return s.ctx }

func (s *Session) Maintain() (memory.DigestStats, error) {
	return s.index.Maintain(s.ctx, s.Background, s.Role.Name)
}

func (s *Session) Refresh() error {
	s.index.Invalidate()
	state, err := storage.Load(s.DB, s.ID)
	if err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.state.Layer = state.Layer
	s.state.Notes = state.Notes
	s.state.Life = state.Life
	if s.state.Life == "" {
		s.state.Life = s.Role.Seed
	}
	return nil
}

func (s *Session) SetMute(subtype string, everyone bool, seconds int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	switch subtype {
	case "unban":
		s.mutedUntil = time.Time{}
	case "ban":
		if everyone {
			s.mutedUntil = time.Date(9999, 12, 31, 23, 59, 59, 0, time.Local)
		} else {
			s.mutedUntil = time.Now().Add(time.Duration(seconds) * time.Second)
		}
	}
}

func (s *Session) Wake() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

func (s *Session) Snapshot() storage.State {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state
}

func (s *Session) RecentMessages() []messages.Message {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.history[max(0, len(s.history)-20):])
}

func (s *Session) Overview() map[string]any {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := time.Now()
	ms := func(t time.Time) any {
		if t.IsZero() {
			return nil
		}
		return t.UnixMilli()
	}
	var last, muted any
	unread := unreadCount(s.history[unreadStart(s.history, s.state.Read):], s.Role.Name)
	if len(s.history) > 0 {
		last = ms(s.history[len(s.history)-1].Time)
	}
	if s.mutedUntil.After(now) {
		muted = ms(s.mutedUntil)
	}
	mood := settle(s.state, now)
	for i, v := range mood {
		mood[i] = math.RoundToEven(v*100) / 100
	}
	return map[string]any{
		"id": s.ID, "name": s.Role.Name, "preset": s.state.Preset, "worker_alive": s.ctx.Err() == nil,
		"background_tasks": s.activeTasks.Load(), "queue": len(s.pending), "unread": unread, "last_look_ms": ms(s.lastLook), "last_speak_ms": ms(s.state.Spoke),
		"last_message_ms": last, "muted_until_ms": muted, "summary": s.state.Summary, "mood": Mood(s.state, false),
		"emotion": map[string]float64{"valence": mood[0], "arousal": mood[1], "dominance": mood[2]},
	}
}

func (s *Session) spawn(task func()) {
	s.activeTasks.Add(1)
	s.background.Go(func() { defer s.activeTasks.Add(-1); task() })
}

// 调用方持有 mu。只有 history 中的改动需要同步到已保存的消息。
func (s *Session) messageBatches() [][]messages.Message {
	return [][]messages.Message{s.history, s.processing, s.pending}
}

func (s *Session) RecentContent(id string) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, m := range s.history[max(0, len(s.history)-20):] {
		if m.ID == id {
			return m.Content, true
		}
	}
	return "", false
}

func (s *Session) Enqueue(m messages.Message, self int64) error {
	if m.User == messages.GroupBot {
		s.sending.Lock()
		defer s.sending.Unlock()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ctx.Err() != nil {
		return s.ctx.Err()
	}
	m.EnsureID()
	for _, items := range s.messageBatches() {
		if slices.ContainsFunc(items, func(prev messages.Message) bool { return prev.ID == m.ID }) {
			return nil
		}
	}
	s.self = self
	if len(s.pending) == 200 {
		s.Store.Warningf("群 %s 收件箱已满，丢弃最旧消息", s.ID)
		delete(s.originals, s.pending[0].ID)
		s.pending = s.pending[1:]
	}
	if m.ForwardID != "" && s.Role.Name != "" {
		s.spawn(func() {
			if err := s.expand(self, m); err != nil {
				s.Store.Warningf("群 %s: %v", s.ID, err)
			}
		})
	}
	if len(m.Pictures) > 0 {
		m.CaptionDone = make(chan struct{})
		s.spawn(func() { s.describe(m) })
	}
	s.pending = append(s.pending, m)
	select {
	case s.wake <- struct{}{}:
	default:
	}
	return nil
}

func (s *Session) Recall(id, content string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.originals, id)
	// 本轮还可能含有已移出 200 条窗口的补看消息。
	if s.recalled != nil {
		s.recalled[id] = content
	}
	for _, items := range s.messageBatches() {
		for i := range items {
			if items[i].ID == id {
				items[i].Recall(content)
			}
		}
	}
	_, err := s.DB.Exec(`UPDATE nyabot_global_messages SET content=? WHERE session_id=? AND msg_id=?`, content, s.ID, id)
	return err
}

func (s *Session) remember(m messages.Message) error {
	m.EnsureID()
	err := storage.SaveMessage(s.DB, s.ID, m.WithoutMarkers())
	s.history = append(s.history, m)
	slices.SortStableFunc(s.history, func(a, b messages.Message) int { return a.Time.Compare(b.Time) })
	if len(s.history) > 200 {
		delete(s.originals, s.history[0].ID)
		s.history = s.history[len(s.history)-200:]
	}
	return err
}

func (s *Session) worker() {
	defer close(s.done)
	defer func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		for _, m := range append(s.processing, s.pending...) {
			if err := s.remember(m.WithoutMarkers()); err != nil {
				s.Store.Warningf("群 %s: %v", s.ID, err)
			}
		}
		s.processing, s.pending, s.originals = nil, nil, nil
	}()
	scan := time.NewTicker(10 * time.Minute)
	defer scan.Stop()
	var revisit <-chan time.Time
	for {
		select {
		case <-s.ctx.Done():
			return
		case now := <-scan.C:
			if err := s.initiate(now); err != nil {
				s.Store.Warningf("群 %s: %v", s.ID, err)
			}
			continue
		case <-s.wake:
			select {
			case <-s.ctx.Done():
				return
			case <-time.After(2 * time.Second):
			}
		case <-revisit:
		}
		s.mu.Lock()
		select {
		case <-s.wake:
		default:
		}
		s.processing, s.pending = s.pending, nil
		batch := slices.Clone(s.processing)
		s.mu.Unlock()
		s.waitPictures(batch)
		s.mu.Lock()
		batch = s.processing
		for _, m := range batch {
			if err := s.remember(m); err != nil {
				s.Store.Warningf("保存群消息失败: %v", err)
			}
		}
		s.processing = nil
		if s.Role.Name == "" || s.ctx.Err() != nil {
			s.mu.Unlock()
			continue
		}
		s.recalled = make(map[string]string)
		history := slices.Clone(s.history)
		self := s.self
		s.mu.Unlock()
		wait := s.process(history, batch, self)
		revisit = nil
		s.mu.Lock()
		s.recalled = nil
		if wait > 0 {
			revisit = time.After(wait)
		}
		for _, m := range history {
			if !m.Time.After(s.state.Read) {
				delete(s.originals, m.ID)
			}
		}
		s.mu.Unlock()
	}
}
