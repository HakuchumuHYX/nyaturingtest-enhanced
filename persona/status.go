package persona

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

// Status 是某个人设的日程与生活状态快照：时间线、睡眠、日记和每日动态。
type Status struct {
	Timeline, Nights, Diary, Feed gjson.Result
	Until                         time.Time
	Plan, DiaryUntil              string
}

// Current 返回时间线最后一段（当前正在进行的活动）。
func (s Status) Current() gjson.Result {
	segments := s.Timeline.Array()
	if len(segments) == 0 {
		return gjson.Result{}
	}
	return segments[len(segments)-1]
}

func moment(value string) time.Time {
	t, err := time.ParseInLocation("2006-01-02T15:04:05", value, time.Local)
	if err != nil {
		log.Warn().Err(err).Msg("解析状态时间失败")
	}
	return t
}

// SourceTag 把状态来源转换为展示给群友的标签，未知来源返回空串。
func SourceTag(source string) string {
	switch source {
	case "called":
		return "被叫起来"
	case "chat":
		return "临时决定"
	default:
		return ""
	}
}

func segmentLine(seg gjson.Result, end time.Time, previous gjson.Result, withFeeling bool) string {
	span := moment(seg.Get("start").Str).Format("01-02 15:04")
	if end.IsZero() {
		span += " 起"
	} else {
		span += "–" + end.Format("15:04")
	}
	city := ""
	if seg.Get("city").Str != previous.Get("city").Str {
		city = "[" + seg.Get("city").Str + "] "
	}
	text := span + " " + seg.Get("mode").Str + " " + city + seg.Get("doing").Str
	if tag := SourceTag(seg.Get("source").Str); tag != "" {
		text += "（" + tag + "）"
	}
	if withFeeling {
		if feeling := seg.Get("feeling").Str; feeling != "" {
			text += "｜" + feeling
		}
	}
	return text
}

// StatusText 生成供 status 命令展示的当前活动、打算、被叫次数和今天最近几段。
func (s Status) StatusText(calls int) string {
	if len(s.Timeline.Array()) == 0 {
		return "现在：还没定"
	}
	lines := []string{"现在：" + segmentLine(s.Current(), time.Time{}, gjson.Result{}, true) + "，到 " + s.Until.Format("15:04")}
	if calls > 0 {
		lines = append(lines, fmt.Sprintf("放下手机以来被叫了 %d 次", calls))
	}
	if s.Plan != "" {
		lines = append(lines, "打算："+s.Plan)
	}
	today, _ := s.Lines()
	const shown = 3
	if len(today) > shown {
		lines = append(lines, fmt.Sprintf("今天醒来以后 %d 段，最近 %d 段：", len(today), shown))
		today = today[len(today)-shown:]
	} else if len(today) > 0 {
		lines = append(lines, "今天：")
	}
	for _, line := range today {
		lines = append(lines, "- "+line)
	}
	return strings.Join(lines, "\n")
}

// DescribeNow 描述当前活动；如果上次看群后刚结束了一段离开状态，会一并说明。
func (s Status) DescribeNow(last time.Time) string {
	segments := s.Timeline.Array()
	if len(segments) == 0 {
		return ""
	}
	line := segmentLine(s.Current(), time.Time{}, gjson.Result{}, true) + "，大概到 " + s.Until.Format("15:04")
	for i := len(segments) - 2; i >= 0; i-- {
		end := moment(segments[i+1].Get("start").Str)
		if !end.After(last) {
			break
		}
		if segments[i].Get("mode").Str == "away" {
			return "刚结束：" + segmentLine(segments[i], end, gjson.Result{}, true) + "；现在：" + line
		}
	}
	return line
}

func datedLine(row gjson.Result) string {
	day := row.Get("day").Str
	if len(day) >= 5 {
		day = day[5:]
	}
	return day + " " + row.Get("text").Str
}

// Today 返回今天醒来（或零点）以后的时间线片段。
func (s Status) Today() []gjson.Result {
	now := time.Now()
	since := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.Local)
	for _, night := range s.Nights.Array() {
		if value := night.Get("wake").Str; value != "" {
			if wake := moment(value); wake.After(since) {
				since = wake
			}
		}
	}
	segments := s.Timeline.Array()
	for len(segments) > 1 && !moment(segments[1].Get("start").Str).After(since) {
		segments = segments[1:]
	}
	return segments
}

// ChatDiary 返回聊天时展示给模型的日记：最近两篇，以及 since 之后的新日记。
func (s Status) ChatDiary(since string) []string {
	entries := s.Diary.Array()
	lines := []string{}
	for i, entry := range entries {
		if i >= len(entries)-2 || since != "" && entry.Get("day").Str >= since {
			lines = append(lines, datedLine(entry))
		}
	}
	return lines
}

// DiaryEntries 返回结构化日记条目，供人设卡片直接渲染。
func (s Status) DiaryEntries() []storage.DatedEntry {
	rows := s.Diary.Array()
	entries := make([]storage.DatedEntry, 0, len(rows))
	for _, row := range rows {
		entries = append(entries, storage.DatedEntry{Day: row.Get("day").Str, Text: row.Get("text").Str})
	}
	return entries
}

// Lines 返回格式化后的今日时间线段落和全部日记行。
func (s Status) Lines() (today, diary []string) {
	today, diary = []string{}, []string{}
	segments := s.Today()
	var previous gjson.Result
	for i := 0; i+1 < len(segments); i++ {
		end := moment(segments[i+1].Get("start").Str)
		today = append(today, segmentLine(segments[i], end, previous, false))
		previous = segments[i]
	}
	for _, row := range s.Diary.Array() {
		diary = append(diary, datedLine(row))
	}
	return today, diary
}

func (s Status) timelineLines() string {
	segments := s.Timeline.Array()
	start := 0
	for i := 0; i+1 < len(segments); i++ {
		if segments[i].Get("sleep").Bool() {
			start = i
		}
	}
	var previous gjson.Result
	var lines []string
	for i := start; i < len(segments); i++ {
		if i+1 < len(segments) {
			end := moment(segments[i+1].Get("start").Str)
			lines = append(lines, segmentLine(segments[i], end, previous, false))
		} else {
			lines = append(lines, segmentLine(segments[i], time.Time{}, previous, true)+"（原定到 "+s.Until.Format("15:04")+"）")
		}
		previous = segments[i]
	}
	return cmp.Or(strings.Join(lines, "\n"), "(无)")
}

func (s Status) nightLines() string {
	nights := s.Nights.Array()
	recent := nights[max(0, len(nights)-3):]
	if len(recent) == 0 {
		return "(无)"
	}
	var lines []string
	for _, night := range recent {
		sleep := moment(night.Get("sleep").Str)
		rounded := sleep.Add(15 * time.Minute)
		rough := fmt.Sprintf("%d点", rounded.Hour())
		if rounded.Minute() >= 30 {
			rough += "半"
		}
		line := sleep.Format("01-02 ") + rough + "左右睡，"
		if night.Get("wake").Str == "" {
			lines = append(lines, line+"还在睡")
			continue
		}
		hours := math.RoundToEven(moment(night.Get("wake").Str).Sub(sleep).Hours()*2) / 2
		if sleep.Hour() < 6 || hours < 7 {
			lines = append(lines, fmt.Sprintf("%s睡了约 %g 小时", line, hours))
		}
	}
	if len(lines) == 0 {
		return fmt.Sprintf("近 %d 晚睡眠充足", len(recent))
	}
	if len(lines) < len(recent) {
		lines = append(lines, "其余几晚睡眠充足")
	}
	return strings.Join(lines, "\n")
}

// Load 读取指定预设的状态记录；尚未初始化时返回零值 Status。
func Load(db *sql.DB, preset string) (Status, error) {
	var s Status
	var timeline, until, nights, diary, feed string
	err := db.QueryRow(`SELECT timeline,coalesce(until,''),nights,diary,coalesce(diary_until,''),plan,feed
		FROM nyabot_persona_status WHERE preset=?`, preset).Scan(&timeline, &until, &nights, &diary, &s.DiaryUntil, &s.Plan, &feed)
	if err == sql.ErrNoRows {
		return s, nil
	}
	if err != nil {
		return s, err
	}
	s.Timeline = gjson.Parse(timeline)
	s.Nights = gjson.Parse(nights)
	s.Diary = gjson.Parse(diary)
	s.Feed = gjson.Parse(feed)
	s.Until, err = storage.ParseTime(until)
	return s, err
}

// Timeline 负责按预设推进日程状态，并串行化同一预设的模型决策。
type Timeline struct {
	HTTP         *http.Client
	Searcher     *clients.Searcher
	DB           *sql.DB
	Client       *clients.Client
	mu           sync.Mutex
	weatherCache sync.Map
	Context      context.Context
	Wake         func(string)
	tasks        sync.WaitGroup
	calls        map[string]*callsState
}

func (t *Timeline) activity(ctx context.Context, preset, bot string, now time.Time) (string, error) {
	var last string
	var recent, earlier int
	err := t.DB.QueryRowContext(ctx, `SELECT coalesce(max(m.time),''),
		count(DISTINCT substr(m.time,1,16)) FILTER (WHERE m.time>=?),
		count(DISTINCT substr(m.time,1,16)) FILTER (WHERE m.time<?)
		FROM nyabot_global_messages m JOIN nyabot_sessions s ON s.id=m.session_id
		JOIN nyabot_enabled_groups g ON g.group_id=s.id
		WHERE s.preset=? AND m.user_name=? AND m.time>=? AND m.kind='message'`,
		storage.Stamp(now.Add(-30*time.Minute)), storage.Stamp(now.Add(-30*time.Minute)), preset, bot, storage.Stamp(now.Add(-time.Hour))).Scan(&last, &recent, &earlier)
	if err != nil {
		return "", err
	}
	if last == "" {
		return "这一小时没在群里说话", nil
	}
	stamp, err := storage.ParseTime(last)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("上一句 %d 分钟前；最近 30 分钟里有 %d 分钟在说话，再往前 30 分钟里有 %d 分钟", max(0, int(now.Sub(stamp).Minutes())), recent, earlier), nil
}

type callsState struct {
	decision sync.Mutex
	lines    []string
	asked    int
	running  bool
	last     time.Time
}

// Wait 等待所有后台状态刷新任务结束。
func (t *Timeline) Wait() { t.tasks.Wait() }

// CallCount 返回该预设放下手机以来累计记录的被叫次数。
func (t *Timeline) CallCount(preset string) int {
	t.mu.Lock()
	defer t.mu.Unlock()
	if calls := t.calls[preset]; calls != nil {
		return len(calls.lines)
	}
	return 0
}

// 同一预设的状态决策串行化，网络等待期间仍可登记新的呼叫。
func (t *Timeline) callsFor(preset string) *callsState {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.calls == nil {
		t.calls = map[string]*callsState{}
	}
	if t.calls[preset] == nil {
		t.calls[preset] = &callsState{}
	}
	return t.calls[preset]
}

// NoteCalls 登记角色离开时收到的呼叫，并按 10 分钟间隔在后台尝试叫醒。
func (t *Timeline) NoteCalls(preset string, role config.Preset, lines []string) {
	c := t.callsFor(preset)
	t.mu.Lock()
	defer t.mu.Unlock()
	c.lines = append(c.lines, lines...)
	if c.running {
		return
	}
	c.running = true
	t.tasks.Go(func() {
		for {
			t.mu.Lock()
			if c.asked >= len(c.lines) {
				c.running = false
				t.mu.Unlock()
				return
			}
			wait := time.Until(c.last.Add(10 * time.Minute))
			t.mu.Unlock()
			if wait > 0 {
				select {
				case <-t.Context.Done():
					return
				case <-time.After(wait):
				}
			}
			if err := t.Decide(t.Context, preset, role, true); err != nil && !errors.Is(err, context.Canceled) {
				t.Client.Store.Warningf("时间线决策失败: %v", err)
			}
			if t.Context.Err() != nil {
				return
			}
		}
	})
}

// Decide 在时段到期（called 为假）或有人呼叫（called 为真）时向模型请求下一段状态并保存。
func (t *Timeline) Decide(ctx context.Context, preset string, role config.Preset, called bool) error {
	c := t.callsFor(preset)
	c.decision.Lock()
	defer c.decision.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	status, err := Load(t.DB, preset)
	if err != nil {
		return err
	}
	var calls []string
	source, template := "due", prompts.Status
	if called {
		if status.Current().Get("mode").Str != "away" {
			t.mu.Lock()
			c.lines = nil
			c.asked = 0
			t.mu.Unlock()
			return nil
		}
		t.mu.Lock()
		calls = append(calls, c.lines...)
		c.asked = len(c.lines)
		if len(calls) > 0 {
			c.last = time.Now()
		}
		t.mu.Unlock()
		if len(calls) == 0 {
			return nil
		}
		source, template = "called", prompts.StatusCalled
	} else if status.Until.After(time.Now()) {
		return nil
	}
	var rawLife string
	err = t.DB.QueryRowContext(ctx, `SELECT text FROM nyabot_persona_life WHERE preset=?`, preset).Scan(&rawLife)
	if err != nil && err != sql.ErrNoRows {
		return err
	}
	lifeDoc, err := storage.ParsePersonaLife(rawLife)
	if err != nil {
		return err
	}
	_, diary := status.Lines()
	activity, err := t.activity(ctx, preset, role.Name, time.Now())
	if err != nil {
		return err
	}
	args := map[string]string{
		"name": role.Name, "profile": bullets(role.Profile), "bottom_lines": bullets(role.BottomLines),
		"life": cmp.Or(lifeDoc.Render(), role.Seed), "time_info": prompts.TimeInfo(time.Now()),
		"diary": cmp.Or(strings.Join(diary[max(0, len(diary)-3):], "\n"), "(无)"), "plan": cmp.Or(status.Plan, "(无)"),
		"timeline": status.timelineLines(), "nights": status.nightLines(), "chat_activity": activity,
		"feed": cmp.Or(strings.Join(status.RecentFeed(), "\n"), "(无)"), "calls": strings.Join(calls, "\n"), "weather": "(不知道)",
		"task": "时间线最后一段到点了。接着往下走，定ta接下来这一段在做什么。",
	}
	if elapsed := time.Since(status.Until); !called && status.Current().Exists() && elapsed > 30*time.Minute {
		gap := int(elapsed.Minutes())
		source = "start"
		args["task"] = fmt.Sprintf("时间线最后一段到点后，中间有 %d 分钟没有记录。按时间推算ta这段时间大概做了什么，定ta现在在做什么；中间这段写进 reason 就好。", gap)
	}
	if !status.Current().Exists() {
		source = "start"
		args["task"] += "时间线还是空的：这次一定要写上ta现在在哪个城市（city、lat、lon），按人生线里ta住在哪。"
	}
	args["weather"] = cmp.Or(t.Weather(ctx, status.Current()), "(不知道)")
	args["status_background"] = prompts.Render(prompts.StatusBackground, args)
	result, err := t.Client.Generate(ctx, "status:"+preset, prompts.JsonSystemPrompt, prompts.Render(template, args))
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if err != nil {
		t.Client.Store.Warningf("时间线决策失败: %v", err)
	}
	if source == "called" && (!result.Get("pick_up").Bool() || result.Get("mode").Str == "away") {
		return nil
	}
	return t.Apply(ctx, preset, status, result, source)
}

type timelineSegment struct {
	Start   string  `json:"start"`
	Source  string  `json:"source"`
	Doing   string  `json:"doing"`
	Mode    string  `json:"mode"`
	Sleep   bool    `json:"sleep"`
	City    string  `json:"city"`
	Lat     float64 `json:"lat"`
	Lon     float64 `json:"lon"`
	Feeling string  `json:"feeling,omitempty"`
}

type nightRecord struct {
	Sleep string  `json:"sleep"`
	Wake  *string `json:"wake"`
}

// Apply 校验并追加一段新状态，更新睡眠记录；若共享状态在模型请求期间已变化则放弃写入，离开状态切换时唤醒群会话。
func (t *Timeline) Apply(ctx context.Context, preset string, old Status, data gjson.Result, source string) error {
	wake := false
	defer func() {
		if wake {
			t.tasks.Go(func() { t.Wake(preset) })
		}
	}()
	t.mu.Lock()
	defer t.mu.Unlock()
	current, err := Load(t.DB, preset)
	if err != nil {
		return err
	}
	// 共享预设在模型请求期间可能已被另一个群更新。
	if !current.Until.Equal(old.Until) || current.Timeline.Raw != old.Timeline.Raw {
		return nil
	}
	mode := data.Get("mode").Str
	sleep := data.Get("sleep").Type == gjson.True
	doing := strings.TrimSpace(data.Get("doing").Str)
	place := data
	if strings.TrimSpace(data.Get("city").Str) == "" {
		place = current.Current()
	}
	duration := data.Get("minutes")
	minutes, parseErr := strconv.ParseInt(strings.TrimSpace(duration.String()), 10, 64)
	if duration.Type == gjson.Number {
		minutes, parseErr = duration.Int(), nil
	}
	lat, latErr := strconv.ParseFloat(place.Get("lat").String(), 64)
	lon, lonErr := strconv.ParseFloat(place.Get("lon").String(), 64)
	city := strings.TrimSpace(place.Get("city").Str)
	valid := (mode == "free" || mode == "busy" || mode == "away") && (!sleep || mode == "away") && doing != "" && parseErr == nil &&
		city != "" && utf8.RuneCountInString(city) <= 20 && latErr == nil && lonErr == nil && math.Abs(lat) <= 90 && math.Abs(lon) <= 180
	now := time.Now()
	start := now.Format("2006-01-02T15:04:05.000000")
	segments := current.Timeline.Array()
	nights := current.Nights.Array()
	timeline := []json.RawMessage{}
	nightRows := []json.RawMessage{}
	for i, row := range segments {
		if valid && current.DiaryUntil != "" && i < len(segments)-1 {
			stamp := moment(row.Get("start").Str)
			if stamp.Before(now.Add(-18*time.Hour)) && stamp.Format(time.DateOnly) <= current.DiaryUntil {
				continue
			}
		}
		timeline = append(timeline, json.RawMessage(row.Raw))
	}
	for _, row := range nights {
		nightRows = append(nightRows, json.RawMessage(row.Raw))
	}
	if !valid {
		if source == "chat" || source == "called" {
			return fmt.Errorf("无效状态 %s", source)
		}
		minutes = 10
		t.Client.Store.Warningf("状态无效，10 分钟后重新安排")
	} else {
		segment := timelineSegment{
			Start:  start,
			Source: source,
			Doing:  prompts.Prefix(doing, 40),
			Mode:   mode,
			Sleep:  sleep,
			City:   city,
			Lat:    lat,
			Lon:    lon,
		}
		if feeling := strings.TrimSpace(data.Get("feeling").Str); feeling != "" {
			segment.Feeling = prompts.Prefix(feeling, 20)
		}
		encoded, err := json.Marshal(segment)
		if err != nil {
			return err
		}
		timeline = append(timeline, encoded)
		asleep := len(nights) > 0 && nights[len(nights)-1].Get("wake").Str == ""
		if sleep && !asleep {
			encodedNight, err := json.Marshal(nightRecord{Sleep: start})
			if err != nil {
				return err
			}
			nightRows = append(nightRows, encodedNight)
		} else if !sleep && asleep && source != "called" {
			wake := start
			if current.Current().Get("source").Str == "called" {
				wake = current.Current().Get("start").Str
			}
			encodedNight, err := json.Marshal(nightRecord{
				Sleep: nights[len(nights)-1].Get("sleep").Str,
				Wake:  &wake,
			})
			if err != nil {
				return err
			}
			nightRows[len(nights)-1] = encodedNight
		}
	}
	until := now.Add(time.Duration(max(10, min(720, minutes))) * time.Minute)
	lines, err := json.Marshal(timeline)
	if err != nil {
		return err
	}
	nightData, err := json.Marshal(nightRows[max(0, len(nightRows)-7):])
	if err != nil {
		return err
	}
	_, err = t.DB.ExecContext(ctx, `INSERT INTO nyabot_persona_status(preset,timeline,until,nights,diary,plan,feed)
		VALUES(?,?,?,?,'[]','','[]') ON CONFLICT(preset) DO UPDATE SET timeline=excluded.timeline,
		until=excluded.until,nights=excluded.nights`, preset, string(lines), storage.Stamp(until), string(nightData))
	if err == nil && valid {
		wasAway := current.Current().Get("mode").Str == "away"
		if wasAway != (mode == "away") {
			if c := t.calls[preset]; c != nil {
				c.lines = nil
				c.asked = 0
			}
			wake = wasAway
		}
	}
	return err
}
