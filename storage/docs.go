package storage

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/tidwall/gjson"
)

// DatedEntry 是按日期记录的条目，供日记、观察日记和每日动态共用。
type DatedEntry struct {
	Day  string `json:"day"`
	Text string `json:"text"`
}

// FormatLine 返回供提示词阅读的 "MM-DD 内容" 单行文本。
func (e DatedEntry) FormatLine() string {
	day := e.Day
	if len(day) >= 5 {
		day = day[5:]
	}
	return day + " " + e.Text
}

// GroupTerm 是群志【称呼与梗】中的一条词条。
type GroupTerm struct {
	Aliases []string `json:"aliases"`
	Meaning string   `json:"meaning"`
}

// GroupEvent 是群志【近期】中的一条按月事件。
type GroupEvent struct {
	Month string `json:"month"`
	Text  string `json:"text"`
}

// GroupNotes 是本群群志的结构化表示（存入 nyabot_sessions.group_notes）。
type GroupNotes struct {
	Overview string       `json:"overview"`
	Daily    []string     `json:"daily"`
	Terms    []GroupTerm  `json:"terms"`
	Recent   []GroupEvent `json:"recent"`
}

// Empty 判断群志是否为空。
func (n GroupNotes) Empty() bool {
	return n.Overview == "" && len(n.Daily) == 0 && len(n.Terms) == 0 && len(n.Recent) == 0
}

// Marshal 将群志序列化为紧凑、不转义 HTML 的 JSON 字符串；空群志返回空串。
func (n GroupNotes) Marshal() (string, error) {
	if n.Empty() {
		return "", nil
	}
	if n.Daily == nil {
		n.Daily = []string{}
	}
	if n.Terms == nil {
		n.Terms = []GroupTerm{}
	}
	if n.Recent == nil {
		n.Recent = []GroupEvent{}
	}
	return marshalCompact(n)
}

// Render 将群志渲染为供模型提示词、纯文本回退和控制台展示的标准中文文本。
func (n GroupNotes) Render() string {
	if n.Empty() {
		return ""
	}
	var sections []string
	sections = append(sections, "【群像】\n"+cmp.Or(n.Overview, "暂无"))
	if len(n.Daily) == 0 {
		sections = append(sections, "【日常】\n暂无")
	} else {
		sections = append(sections, "【日常】\n"+strings.Join(n.Daily, "\n"))
	}
	if len(n.Terms) == 0 {
		sections = append(sections, "【称呼与梗】\n暂无")
	} else {
		lines := make([]string, 0, len(n.Terms))
		for _, t := range n.Terms {
			term := strings.Join(t.Aliases, "／")
			if t.Meaning != "" {
				lines = append(lines, term+"："+t.Meaning)
			} else {
				lines = append(lines, term)
			}
		}
		sections = append(sections, "【称呼与梗】\n"+strings.Join(lines, "\n"))
	}
	if len(n.Recent) == 0 {
		sections = append(sections, "【近期】\n暂无")
	} else {
		lines := make([]string, 0, len(n.Recent))
		for _, ev := range n.Recent {
			lines = append(lines, strings.TrimSpace(ev.Month+" "+ev.Text))
		}
		sections = append(sections, "【近期】\n"+strings.Join(lines, "\n"))
	}
	return strings.Join(sections, "\n\n")
}

// ParseGroupNotes 从数据库 JSON 字符串解析群志；空串返回零值。
func ParseGroupNotes(raw string) (GroupNotes, error) {
	var n GroupNotes
	if strings.TrimSpace(raw) == "" {
		return n, nil
	}
	if err := json.Unmarshal([]byte(raw), &n); err != nil {
		return n, err
	}
	return n, nil
}

// ParseGroupNotesResult 校验并解析模型输出的结构化群志对象。
func ParseGroupNotesResult(res gjson.Result) (GroupNotes, error) {
	if !res.IsObject() {
		return GroupNotes{}, fmt.Errorf("group_notes 不是对象")
	}
	n := GroupNotes{
		Overview: cleanNone(res.Get("overview").Str),
		Daily:    []string{},
		Terms:    []GroupTerm{},
		Recent:   []GroupEvent{},
	}
	for _, item := range res.Get("daily").Array() {
		if text := cleanNone(item.Str); text != "" {
			n.Daily = append(n.Daily, text)
		}
	}
	for _, item := range res.Get("terms").Array() {
		if !item.IsObject() {
			return GroupNotes{}, fmt.Errorf("terms 条目不是对象")
		}
		var aliases []string
		for _, a := range item.Get("aliases").Array() {
			if name := strings.TrimSpace(a.Str); name != "" {
				aliases = append(aliases, name)
			}
		}
		meaning := strings.TrimSpace(item.Get("meaning").Str)
		if len(aliases) == 0 || meaning == "" {
			continue
		}
		n.Terms = append(n.Terms, GroupTerm{Aliases: aliases, Meaning: meaning})
	}
	for _, item := range res.Get("recent").Array() {
		if !item.IsObject() {
			return GroupNotes{}, fmt.Errorf("recent 条目不是对象")
		}
		month := strings.TrimSpace(item.Get("month").Str)
		text := strings.TrimSpace(item.Get("text").Str)
		if month == "" && text == "" {
			continue
		}
		if _, err := time.Parse("2006-01", month); err != nil {
			return GroupNotes{}, fmt.Errorf("群志近期月份格式无效: %q", month)
		}
		if text == "" {
			continue
		}
		n.Recent = append(n.Recent, GroupEvent{Month: month, Text: text})
	}
	if n.Overview == "" {
		return GroupNotes{}, fmt.Errorf("群志缺少 overview")
	}
	return n, nil
}

// GroupStyle 是角色在某群沾上的一条表达方式。
type GroupStyle struct {
	Text  string `json:"text"`
	Since string `json:"since"`
}

// GroupCommitment 是角色在某群说过的话或答应的事。
type GroupCommitment struct {
	Date string `json:"date"`
	Text string `json:"text"`
}

// PersonaGroup 是角色在单群档案的结构化表示（存入 nyabot_persona_group.text）。
type PersonaGroup struct {
	Styles      []GroupStyle      `json:"styles"`
	Relation    string            `json:"relation"`
	Commitments []GroupCommitment `json:"commitments"`
}

// Empty 判断群层档案是否为空。
func (g PersonaGroup) Empty() bool {
	return len(g.Styles) == 0 && g.Relation == "" && len(g.Commitments) == 0
}

// Marshal 将群层档案序列化为紧凑 JSON 字符串；空档案返回空串。
func (g PersonaGroup) Marshal() (string, error) {
	if g.Empty() {
		return "", nil
	}
	if g.Styles == nil {
		g.Styles = []GroupStyle{}
	}
	if g.Commitments == nil {
		g.Commitments = []GroupCommitment{}
	}
	return marshalCompact(g)
}

// RenderStyles 仅渲染【在这个群的样子】小节，供人生线整理跨群汇总风格；无内容时返回空串。
func (g PersonaGroup) RenderStyles() string {
	if len(g.Styles) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("【在这个群的样子】")
	for _, s := range g.Styles {
		b.WriteString(s.Text)
		if s.Since != "" {
			b.WriteString("（自 ")
			b.WriteString(s.Since)
			b.WriteString("）")
		}
	}
	return b.String()
}

// Render 将群层档案渲染为供模型提示词、纯文本回退和控制台展示的标准中文文本。
func (g PersonaGroup) Render() string {
	if g.Empty() {
		return ""
	}
	styles := g.RenderStyles()
	if styles == "" {
		styles = "【在这个群的样子】暂无"
	}
	relation := "【和这个群】" + cmp.Or(g.Relation, "暂无")
	var commit strings.Builder
	commit.WriteString("【说过的话、答应的事】")
	if len(g.Commitments) == 0 {
		commit.WriteString("暂无")
	} else {
		for i, c := range g.Commitments {
			if i > 0 {
				commit.WriteByte('\n')
			}
			if c.Date != "" {
				commit.WriteString(c.Date)
				commit.WriteByte(' ')
			}
			commit.WriteString(c.Text)
		}
	}
	return styles + "\n" + relation + "\n" + commit.String()
}

// ParsePersonaGroup 从数据库 JSON 字符串解析群层档案；空串返回零值。
func ParsePersonaGroup(raw string) (PersonaGroup, error) {
	var g PersonaGroup
	if strings.TrimSpace(raw) == "" {
		return g, nil
	}
	if err := json.Unmarshal([]byte(raw), &g); err != nil {
		return g, err
	}
	return g, nil
}

// ParsePersonaGroupResult 校验并解析模型输出的结构化群层档案对象。
func ParsePersonaGroupResult(res gjson.Result) (PersonaGroup, error) {
	if !res.IsObject() {
		return PersonaGroup{}, fmt.Errorf("group_self 不是对象")
	}
	g := PersonaGroup{
		Styles:      []GroupStyle{},
		Relation:    cleanNone(res.Get("relation").Str),
		Commitments: []GroupCommitment{},
	}
	for _, item := range res.Get("styles").Array() {
		if !item.IsObject() {
			return PersonaGroup{}, fmt.Errorf("styles 条目不是对象")
		}
		text := cleanNone(item.Get("text").Str)
		since := strings.TrimSpace(item.Get("since").Str)
		if text == "" {
			continue
		}
		if since != "" {
			if _, err := time.Parse(time.DateOnly, since); err != nil {
				return PersonaGroup{}, fmt.Errorf("风格起始日期格式无效: %q", since)
			}
		}
		g.Styles = append(g.Styles, GroupStyle{Text: text, Since: since})
	}
	for _, item := range res.Get("commitments").Array() {
		if !item.IsObject() {
			return PersonaGroup{}, fmt.Errorf("commitments 条目不是对象")
		}
		date := strings.TrimSpace(item.Get("date").Str)
		text := cleanNone(item.Get("text").Str)
		if text == "" {
			continue
		}
		if date != "" {
			// 用闰年校验 MM-DD，兼容 02-29。
			if _, err := time.Parse(time.DateOnly, "2024-"+date); err != nil {
				return PersonaGroup{}, fmt.Errorf("承诺日期格式无效: %q", date)
			}
		}
		g.Commitments = append(g.Commitments, GroupCommitment{Date: date, Text: text})
	}
	if g.Empty() {
		return PersonaGroup{}, fmt.Errorf("group_self 内容为空")
	}
	return g, nil
}

// PersonaLife 是角色人生线的结构化表示（存入 nyabot_persona_life.text）。
type PersonaLife struct {
	Status      string `json:"status"`
	Schedule    string `json:"schedule"`
	Recent      string `json:"recent"`
	People      string `json:"people"`
	Personality string `json:"personality"`
	Habits      string `json:"habits"`
	Events      string `json:"events"`
}

// Empty 判断人生线是否尚未生成。
func (l PersonaLife) Empty() bool {
	return l.Status == "" && l.Schedule == "" && l.Recent == "" &&
		l.People == "" && l.Personality == "" && l.Habits == "" && l.Events == ""
}

// Marshal 将人生线序列化为紧凑 JSON 字符串；空人生线返回空串。
func (l PersonaLife) Marshal() (string, error) {
	if l.Empty() {
		return "", nil
	}
	return marshalCompact(l)
}

// LifeSection 是人生线的一节标题与正文，供渲染与卡片共用。
type LifeSection struct {
	Title string
	Body  string
}

// Sections 返回按固定顺序排列的七个人生线小节。
func (l PersonaLife) Sections() []LifeSection {
	return []LifeSection{
		{"现状", l.Status},
		{"每周安排", l.Schedule},
		{"近况", l.Recent},
		{"身边的人", l.People},
		{"性格与说话", l.Personality},
		{"喜好与习惯", l.Habits},
		{"生活里的事", l.Events},
	}
}

// Render 将人生线渲染为供模型提示词、纯文本回退和控制台展示的标准中文文本。
func (l PersonaLife) Render() string {
	if l.Empty() {
		return ""
	}
	var lines []string
	for _, s := range l.Sections() {
		if s.Body == "" {
			continue
		}
		lines = append(lines, "【"+s.Title+"】"+s.Body)
	}
	return strings.Join(lines, "\n")
}

// ParsePersonaLife 从数据库 JSON 字符串解析人生线；空串返回零值。
func ParsePersonaLife(raw string) (PersonaLife, error) {
	var l PersonaLife
	if strings.TrimSpace(raw) == "" {
		return l, nil
	}
	if err := json.Unmarshal([]byte(raw), &l); err != nil {
		return l, err
	}
	return l, nil
}

// ParsePersonaLifeResult 校验并解析模型输出的结构化人生线对象。
func ParsePersonaLifeResult(res gjson.Result) (PersonaLife, error) {
	if !res.IsObject() {
		return PersonaLife{}, fmt.Errorf("life 不是对象")
	}
	l := PersonaLife{
		Status:      cleanNone(res.Get("status").Str),
		Schedule:    cleanNone(res.Get("schedule").Str),
		Recent:      cleanNone(res.Get("recent").Str),
		People:      cleanNone(res.Get("people").Str),
		Personality: cleanNone(res.Get("personality").Str),
		Habits:      cleanNone(res.Get("habits").Str),
		Events:      cleanNone(res.Get("events").Str),
	}
	if l.Status == "" || l.Personality == "" {
		return PersonaLife{}, fmt.Errorf("人生线缺少 status 或 personality")
	}
	return l, nil
}

func cleanNone(s string) string {
	s = strings.TrimSpace(s)
	if s == "暂无" || s == "无" {
		return ""
	}
	return s
}

func marshalCompact(v any) (string, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "", err
	}
	return strings.TrimSuffix(buf.String(), "\n"), nil
}
