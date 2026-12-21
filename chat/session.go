package chat

import (
	"context"
	"database/sql"
	"log"
	"net/http"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tidwall/gjson"

	"hakubot-autochat/plugins/nyaturingtest/config"
	"hakubot-autochat/plugins/nyaturingtest/images"
	"hakubot-autochat/plugins/nyaturingtest/llm"
	"hakubot-autochat/plugins/nyaturingtest/memory"
	"hakubot-autochat/plugins/nyaturingtest/messages"
	"hakubot-autochat/plugins/nyaturingtest/persona"
	"hakubot-autochat/plugins/nyaturingtest/storage"
	"hakubot-autochat/plugins/nyaturingtest/webconsole"
)

type Runtime struct {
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

type Session struct {
	*Runtime
	lastAttempt time.Time
	attempts    int
	photoReady  time.Time
	photoTimes  []time.Time
	background  sync.WaitGroup
	activeTasks atomic.Int64
	queries     map[string]time.Time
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
	mu                   sync.Mutex
	sending              sync.Mutex
	self                 int64
	state                storage.State
	history, pending     []messages.Message
	partners             map[string]bool
	lastLook, mutedUntil time.Time
	groupInfoAt          time.Time
	groupInfo            string
}

func (rt *Runtime) Start(parent context.Context, id string) (*Session, error) {
	state, err := storage.Load(rt.DB, id)
	if err != nil {
		return nil, err
	}
	history, err := storage.History(rt.DB, id, time.Now(), 200)
	if err != nil {
		return nil, err
	}
	role := config.Presets()[state.Preset]
	if state.Life == "" {
		state.Life = role.Seed
	}
	ctx, cancel := context.WithCancel(parent)
	s := &Session{
		index:   memory.Index{DB: rt.DB, HTTP: rt.HTTP, Config: rt.Settings, Group: id},
		Runtime: rt, ID: id, Role: role, state: state, history: history,
		ctx: ctx, cancel: cancel, done: make(chan struct{}), wake: make(chan struct{}, 1),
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
	return s, nil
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

func (s *Session) Mute(duration time.Duration) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.mutedUntil = time.Now().Add(duration)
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
	unread := 0
	for _, m := range s.history {
		if m.Time.After(s.state.Read) && m.Name != s.Role.Name {
			unread++
		}
		last = ms(m.Time)
	}
	if s.mutedUntil.After(now) {
		muted = ms(s.mutedUntil)
	}
	mood := settle(s.state, now)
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
	if m.ID != "" {
		for _, items := range [][]messages.Message{s.pending, s.history} {
			if slices.ContainsFunc(items, func(prev messages.Message) bool { return prev.ID == m.ID }) {
				return nil
			}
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
				log.Print(err)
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
	for _, items := range [][]messages.Message{s.pending, s.history} {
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
	err := storage.SaveMessage(s.DB, s.ID, m)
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
		for _, m := range s.pending {
			if err := s.remember(m); err != nil {
				log.Print(err)
			}
		}
		s.pending = nil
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
				log.Print(err)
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
		batch := slices.Clone(s.pending)
		s.mu.Unlock()
		s.waitPictures(batch)
		s.mu.Lock()
		batch = s.pending
		for _, m := range batch {
			if err := s.remember(m); err != nil {
				s.Store.Warningf("保存群消息失败: %v", err)
			}
		}
		s.pending = nil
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
		} else {
			for _, m := range history {
				delete(s.originals, m.ID)
			}
		}
		s.mu.Unlock()
	}
}
