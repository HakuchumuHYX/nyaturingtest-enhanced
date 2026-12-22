// Package cards 生成聊天和命令用到的图片卡片：填充内嵌 HTML 模板，再由无头 Chromium 截图。
package cards

import (
	"bytes"
	"cmp"
	"context"
	"embed"
	"encoding/base64"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"math"
	"net/http"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/chromedp/cdproto/cdp"
	"github.com/chromedp/cdproto/page"
	"github.com/chromedp/chromedp"
	"github.com/disintegration/imaging"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"
	"golang.org/x/text/language"
	"golang.org/x/text/message"

	"autochat/plugins/nyaturingtest/persona"
)

//go:embed *.html
var pages embed.FS

var field = regexp.MustCompile(`\{\{[a-z_]+\}\}`)

// Usage 是某个模型在一段时间内的 Token 用量。
type Usage struct {
	Model                    string
	Input, Output, Reasoning int64
}

func (u Usage) total() int64 { return u.Input + u.Output }

var escape = strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&quot;", "'", "&#x27;").Replace

func dataURL(mime string, data []byte) string {
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data)
}

func amount(n int64) (string, string) {
	switch {
	case n >= 1e9:
		return fmt.Sprintf("%.2f", float64(n)/1e9), "B"
	case n >= 1e6:
		return fmt.Sprintf("%.2f", float64(n)/1e6), "M"
	case n >= 1000:
		return fmt.Sprintf("%.1f", float64(n)/1000), "K"
	default:
		return strconv.FormatInt(n, 10), ""
	}
}

func compact(n int64) string {
	number, unit := amount(n)
	return number + unit
}

// TokenStats 生成 Token 统计卡片的 HTML 区块和渲染失败时的纯文本摘要。
func TokenStats(views map[string][]Usage) (string, string) {
	var body strings.Builder
	var summary []string
	printer := message.NewPrinter(language.English)
	for _, period := range []string{"今日", "近七日", "累计"} {
		fmt.Fprintf(&body, "<section><h2>%s</h2><div>", period)
		var global int64
		for _, u := range views[period+"全部"] {
			global += u.total()
		}
		for _, scope := range []string{"本群", "全部"} {
			if period == "累计" && scope == "本群" {
				continue
			}
			rows := views[period+scope]
			var total int64
			for _, u := range rows {
				total += u.total()
				if period == "今日" {
					summary = append(summary, printer.Sprintf("%s%s %s: %d", period, scope, u.Model, u.total()))
				}
			}
			note := "所有群"
			if scope == "本群" {
				note = ""
				if global != 0 {
					note = fmt.Sprintf("占 %.0f%%", float64(total)/float64(global)*100)
				}
			}
			slices.SortStableFunc(rows, func(a, b Usage) int { return cmp.Compare(b.total(), a.total()) })
			fmt.Fprintf(&body, `<div class="scope"><div class="scope-label"><b>%s</b><small>%s</small></div><div class="models">`, scope, note)
			if len(rows) == 0 {
				body.WriteString(`<p class="empty">暂无</p>`)
			}
			for _, u := range rows {
				number, unit := amount(u.total())
				denom := float64(max(1, u.total()))
				fmt.Fprintf(&body, `<div class="model"><div class="headline"><span class="name">%s</span><span class="total">%s<small>%s</small></span></div>`, escape(u.Model), number, unit)
				fmt.Fprintf(&body, `<div class="split"><i style="width:%.1f%%"></i><i style="width:%.1f%%"></i></div>`, float64(u.Input)/denom*100, float64(u.Output)/denom*100)
				fmt.Fprintf(&body, `<p class="detail"><span class="in">输入 %s</span><span class="out">输出 %s</span>`, compact(u.Input), compact(u.Output))
				if u.Reasoning != 0 {
					fmt.Fprintf(&body, "<span>推理 %s</span>", compact(u.Reasoning))
				}
				body.WriteString("</p></div>")
			}
			body.WriteString("</div></div>")
		}
		body.WriteString("</div></section>")
	}
	return body.String(), "Token 统计\n" + cmp.Or(strings.Join(summary, "\n"), "今日暂无")
}

// Impression 是记忆查询生成印象卡片所需的数据。
type Impression struct {
	Name, Bot, Headline, Text, Recent, Relation string
	Tags, Memories                              []string
	Interactions, Affinity                      int
	First                                       time.Time
}

// Fallback 返回印象卡片无法渲染截图时发送的文本版。
func (p Impression) Fallback() string {
	lines := []string{"=== " + p.Name + " 的印象档案 ===", "", "「" + p.Headline + "」", p.Text}
	if len(p.Memories) > 0 {
		lines = append(lines, "", "记得的事：")
		for _, item := range p.Memories {
			lines = append(lines, "・"+item)
		}
	}
	if p.Recent != "" {
		lines = append(lines, "", "最近："+p.Recent)
	}
	lines = append(lines, "", "标签: "+cmp.Or(strings.Join(p.Tags, " "), "未知"), "------------------", fmt.Sprintf("记忆深度: %d | 好感度: %d（%s）", p.Interactions, p.Affinity, p.Relation))
	return strings.Join(lines, "\n")
}

// Fields 把印象数据转换为 HTML 模板字段，按关系设置高亮色并内嵌头像。
func (p Impression) Fields(now time.Time, avatar []byte) map[string]string {
	colors := map[string]string{
		"很讨厌":     "#cfcfd4",
		"有点反感":    "#b9d3ea",
		"普通群友":    "#c8e6c1",
		"比较熟、有好感": "#f6e7a1",
		"关系很好":    "#f8cda5",
		"非常亲近":    "#f6c1cf",
	}
	fields := map[string]string{
		"highlight":  colors[p.Relation],
		"name":       escape(p.Name),
		"bot_name":   escape(p.Bot),
		"headline":   escape(p.Headline),
		"impression": escape(p.Text),
		"year":       now.Format("2006"),
		"date":       now.Format("1.2"),
		"weekday":    "周" + weekday(now),
	}
	if len(avatar) > 0 {
		fields["page_class"] = "has-photo"
		fields["photo"] = `<div class="photo"><img src="` + dataURL(http.DetectContentType(avatar), avatar) + `" alt=""></div>`
	}
	status := fmt.Sprintf("<span>%s（%d）</span>", escape(p.Relation), p.Affinity)
	if !p.First.IsZero() {
		status += fmt.Sprintf("<span>认识 %d 天</span>", int(math.Floor(now.Sub(p.First).Hours()/24))+1)
	}
	fields["status"] = status + fmt.Sprintf("<span>见过 %d 条发言</span>", p.Interactions)
	if len(p.Memories) > 0 {
		var b strings.Builder
		b.WriteString(`<div class="gap"></div><section class="memories"><h2>记得的事</h2><ul>`)
		for _, m := range p.Memories {
			fmt.Fprintf(&b, "<li><span>%s</span></li>", escape(m))
		}
		fields["memories"] = b.String() + `</ul></section>`
	}
	for _, tag := range p.Tags {
		fields["tags"] += "<span>#" + escape(tag) + "</span>"
	}
	if p.Recent != "" {
		fields["memo"] = `<div class="memo"><p><b>最近</b>　` + escape(p.Recent) + `</p></div>`
	}
	return fields
}

func weekday(t time.Time) string { return string([]rune("日一二三四五六")[t.Weekday()]) }

var eventDate = regexp.MustCompile(`^(\d{4})-(\d\d)\S*\s+(.+)$`)
var aliases = regexp.MustCompile(`[^／/、]*[／/、]|[^／/、]+$`)
var sinceDate = regexp.MustCompile(`（自\s*\d{4}-(\d\d)-(\d\d)）`)
var dated = regexp.MustCompile(`(?s)^(\d\d)-(\d\d)\s*(.*)`)
var datedBreak = regexp.MustCompile(`([。；])\s*(\d\d-\d\d)`)

func recentEvents(lines []string) (string, error) {
	var b strings.Builder
	months := []string{"", "一月", "二月", "三月", "四月", "五月", "六月", "七月", "八月", "九月", "十月", "十一月", "十二月"}
	var previous string
	for i, line := range lines {
		year, month := "", ""
		if m := eventDate.FindStringSubmatch(line); m != nil {
			n, _ := strconv.Atoi(m[2])
			if n == 0 || n >= len(months) {
				return "", fmt.Errorf("群志月份无效: %d", n)
			}
			year, month, line = m[1], months[n], m[3]
		}
		if i == 0 || previous != year+month {
			if i > 0 {
				b.WriteString("</ul></div>")
			}
			fmt.Fprintf(&b, `<div class="month"><div class="month-label"><b>%s</b><small>%s</small></div><ul>`, month, year)
			previous = year + month
		}
		fmt.Fprintf(&b, "<li>%s</li>", escape(line))
	}
	if len(lines) > 0 {
		b.WriteString("</ul></div>")
	}
	return b.String(), nil
}

// Notes 把群志原文按小节解析为群志卡片的模板字段。
func Notes(name, text string, updated time.Time) (map[string]string, error) {
	date := ""
	if !updated.IsZero() {
		date = updated.Format("整理至 2006 年 1 月 2 日 15:04")
	}
	var b strings.Builder
	for _, s := range sections(text) {
		fmt.Fprintf(&b, `<section><h2>%s</h2><div class="body">`, escape(s.title))
		switch {
		case s.empty():
			b.WriteString(`<p class="empty">暂无</p>`)
		case s.title == "近期":
			events, err := recentEvents(s.lines)
			if err != nil {
				return nil, err
			}
			b.WriteString(events)
		case s.title == "称呼与梗":
			b.WriteString(`<dl class="terms">`)
			for _, line := range s.lines {
				term, meaning := line, ""
				if i := strings.IndexAny(line, "：:"); i >= 0 {
					_, size := utf8.DecodeRuneInString(line[i:])
					term, meaning = line[:i], line[i+size:]
				}
				b.WriteString("<dt>")
				for _, alias := range aliases.FindAllString(strings.TrimSpace(term), -1) {
					fmt.Fprintf(&b, "<span>%s</span>", escape(alias))
				}
				fmt.Fprintf(&b, "</dt><dd>%s</dd>", escape(strings.TrimSpace(meaning)))
			}
			b.WriteString("</dl>")
		default:
			class := "text"
			if s.title == "群像" {
				class = "lead"
			}
			for _, line := range s.lines {
				fmt.Fprintf(&b, `<p class="%s">%s</p>`, class, escape(line))
			}
		}
		b.WriteString("</div></section>")
	}
	return map[string]string{"title": escape(name), "date": date, "sections": b.String()}, nil
}

type section struct {
	title string
	lines []string
}

func (s section) empty() bool { return len(s.lines) == 1 && s.lines[0] == "暂无" }
func sections(text string) []section {
	var result []section
	for raw := range strings.SplitSeq(text, "\n") {
		line := strings.TrimSpace(raw)
		if line == "" {
			continue
		}
		if rest, ok := strings.CutPrefix(line, "【"); ok {
			if title, tail, found := strings.Cut(rest, "】"); found && title != "" {
				result = append(result, section{title: title})
				line = strings.TrimSpace(tail)
				if line == "" {
					continue
				}
			}
		}
		if len(result) == 0 {
			result = append(result, section{})
		}
		last := &result[len(result)-1]
		first, n := utf8.DecodeRuneInString(line)
		if strings.ContainsRune("-•·*", first) {
			line = strings.TrimLeftFunc(line[n:], unicode.IsSpace)
		}
		last.lines = append(last.lines, line)
	}
	return result
}

func short(month, day string) string {
	return strings.TrimPrefix(month, "0") + "." + strings.TrimPrefix(day, "0")
}

func datedList(title, class string, items []string) string {
	var b strings.Builder
	fmt.Fprintf(&b, `<span class="list-title">%s</span><ul class="list %s">`, escape(title), class)
	for _, item := range items {
		when := ""
		if m := dated.FindStringSubmatch(item); m != nil {
			when, item = short(m[1], m[2]), m[3]
		}
		fmt.Fprintf(&b, "<li><time>%s</time><span>%s</span></li>", when, escape(item))
	}
	return b.String() + "</ul>"
}

func personaText(text string, group bool) string {
	if group && text == "" {
		return `<p class="para empty">还没整理过，每天 03:30 整理一次</p>`
	}
	var b strings.Builder
	for _, s := range sections(text) {
		raw := strings.Join(s.lines, "")
		title := s.title
		if !group && title == "现状" {
			fmt.Fprintf(&b, `<p class="lead">%s</p>`, escape(raw))
			continue
		}
		if group && title == "在这个群的样子" {
			title = "沾上的说法"
			matches := sinceDate.FindAllStringSubmatchIndex(raw, -1)
			if len(matches) > 0 {
				b.WriteString(`<span class="list-title">沾上的说法</span><ul class="list styles">`)
				start := 0
				for _, m := range matches {
					phrase := strings.Trim(raw[start:m[0]], " 。；")
					if phrase != "" {
						fmt.Fprintf(&b, "<li>%s<time>%s 起</time></li>", escape(phrase), short(raw[m[2]:m[3]], raw[m[4]:m[5]]))
					}
					start = m[1]
				}
				if tail := strings.Trim(raw[start:], " 。；"); tail != "" {
					fmt.Fprintf(&b, "<li>%s</li>", escape(tail))
				}
				b.WriteString("</ul>")
				continue
			}
		}
		if group && title == "说过的话、答应的事" && !s.empty() {
			var items []string
			for _, line := range s.lines {
				for item := range strings.SplitSeq(datedBreak.ReplaceAllString(line, "$1\n$2"), "\n") {
					if item = strings.TrimSpace(item); item != "" {
						items = append(items, item)
					}
				}
			}
			b.WriteString(datedList(title, "dated", items))
			continue
		}
		body := escape(raw)
		if s.empty() {
			body = `<span class="empty">暂无</span>`
		}
		fmt.Fprintf(&b, `<p class="para"><b>%s</b>%s</p>`, escape(title), body)
	}
	return b.String()
}

// Change 是人生线或群层的一次成长改动记录。
type Change struct {
	Day         time.Time
	Scope, Text string
}

func (c Change) label() string {
	if c.Scope == "life" {
		return "人生线"
	}
	return "本群"
}

// Persona 生成人设卡片字段和纯文本备用内容，包含人生线、群层、日记、改动和成长尺。
func Persona(name, since, life, group, groupName string, history []Change, diary []string, now time.Time) (map[string]string, string, error) {
	recent := history[:min(4, len(history))]
	diary = diary[max(0, len(diary)-3):]
	fields := map[string]string{
		"name":       escape(name),
		"since":      escape(since),
		"life":       personaText(life, false),
		"group":      personaText(group, true),
		"group_name": escape(groupName),
	}
	if len(diary) > 0 {
		fields["life"] += datedList("最近的日记", "dated diary", diary)
	}
	var lines []string
	if len(recent) > 0 {
		var b strings.Builder
		b.WriteString(`<div class="changes"><span class="list-title">最近的改动</span><ul class="log">`)
		for _, c := range recent {
			fmt.Fprintf(&b, `<li><time>%s</time><span class="scope scope-%s">%s</span><span>%s</span></li>`, c.Day.Format("1.2"), escape(c.Scope), c.label(), escape(c.Text))
			lines = append(lines, fmt.Sprintf("- %s %s：%s", c.Day.Format("01-02"), c.label(), c.Text))
		}
		fields["changes"] = b.String() + "</ul></div>"
	}
	start, err := time.Parse("2006-01", since)
	if err == nil {
		fields["ruler"] = ruler(fields, history, start, now)
	}
	fallback := fmt.Sprintf("[人生线]\n%s\n\n[最近的日记]\n%s\n\n[在这个群]\n%s\n\n[最近的改动]\n%s", life, cmp.Or(strings.Join(diary, "\n"), "还没有"), cmp.Or(group, "还没整理过（每天 03:30 整理）"), cmp.Or(strings.Join(lines, "\n"), "无"))
	return fields, fallback, err
}

func ruler(values map[string]string, history []Change, start, now time.Time) string {
	today := time.Date(now.Year(), now.Month(), now.Day(), 0, 0, 0, 0, time.UTC)
	months := 12*(now.Year()-start.Year()) + int(now.Month()-start.Month()) + 1
	values["since"] = fmt.Sprintf("从 %d 年 %d 月出发，现在是第 %d 个月", start.Year(), start.Month(), months)
	position := func(t time.Time) float64 {
		return max(0, min(1, float64(t.Sub(start))/float64(max(24*time.Hour, today.Sub(start)))))
	}
	var b strings.Builder
	b.WriteString(`<div class="marks">`)
	for _, c := range history {
		fmt.Fprintf(&b, `<i class="mark %s" style="left:%.3f%%"></i>`, escape(c.Scope), position(c.Day)*100)
	}
	b.WriteString(`</div><div class="line"></div>`)
	for month := start; !month.After(today); month = month.AddDate(0, 1, 0) {
		class := "tick"
		if month.Month() == time.January {
			class += " year"
		}
		pos := position(month)
		fmt.Fprintf(&b, `<i class="%s" style="left:%.3f%%"></i>`, class, pos*100)
		if month.Month() == time.January && pos > 0.12 && pos < 0.82 {
			fmt.Fprintf(&b, `<span class="label" style="left:%.3f%%">%d</span>`, pos*100, month.Year())
		}
	}
	fmt.Fprintf(&b, `<i class="now" style="left:100%%"></i><span class="label start" style="left:0">%d.%d</span><span class="label now-label">今天</span>`, start.Year(), start.Month())
	return b.String()
}

// GroupView 是状态卡片中本群视角的信息。
type GroupView struct {
	Name, Mood, Summary string
	Unread              int
	Look, Muted         time.Time
}

func (g GroupView) notes(plan string) string {
	seen := "还没看过"
	if !g.Look.IsZero() {
		seen = g.Look.Format("15:04 看过")
	}
	unread := "没有新消息"
	if g.Unread > 0 {
		unread = fmt.Sprintf("%d 条新消息", g.Unread)
	}
	var summary, muted string
	if g.Summary != "" {
		summary = `<p class="body">` + escape(g.Summary) + `</p>`
	}
	if !g.Muted.IsZero() {
		muted = `<p class="muted">被禁言到 ` + g.Muted.Format("01-02 15:04") + `</p>`
	}
	text := fmt.Sprintf(`<section class="note">
  <p class="meta"><b>%s</b><time>%s</time></p>
  <p class="count">%s</p>
  %s
  <p class="mood">%s</p>
  %s
</section>`, escape(g.Name), seen, unread, summary, escape(g.Mood), muted)
	if plan != "" {
		text += `<section class="note memo">
  <p class="meta"><b>这几天的打算</b></p>
  <p class="body">` + escape(plan) + `</p>
</section>`
	}
	return text
}

func nowHTML(activity string, start, until, now time.Time) string {
	progress := 1.
	if until.After(start) {
		progress = max(0, min(1, float64(now.Sub(start))/float64(until.Sub(start))))
	}
	left := int(until.Sub(now).Minutes())
	label := "到点了"
	if left >= 60 {
		label = fmt.Sprintf("还有 %d 小时 %d 分", left/60, left%60)
	} else if left > 0 {
		label = fmt.Sprintf("还有 %d 分钟", left)
	}
	end := until.Format("15:04")
	if now.Format(time.DateOnly) != until.Format(time.DateOnly) {
		end = until.Format("01-02 15:04")
	}
	return fmt.Sprintf(`<section class="now">
  <p class="doing">%s</p>
  <div class="bar"><span style="width: %.1f%%"></span></div>
  <p class="span"><span>%s 开始</span><span>%s，到 %s</span></p>
</section>`, activity, progress*100, start.Format("15:04"), label, end)
}

// Status 生成状态卡片的模板字段，包括今天的时间线、当前活动进度和本群信息。
func Status(name string, group GroupView, segments []gjson.Result, until time.Time, calls int, plan string, now time.Time) map[string]string {
	fields := map[string]string{
		"owner":        escape(name + " 的手机"),
		"base":         "#1f2433",
		"photo_class":  "no-photo",
		"photo_height": "0",
		"date":         now.Format("1月2日 星期") + weekday(now),
		"clock":        now.Format("15:04"),
		"notes":        group.notes(plan),
		"now":          `<section class="now"><p class="doing">还没定在做什么</p></section>`,
	}
	if len(segments) == 0 {
		return fields
	}
	modes := map[string]string{"free": "有空", "busy": "在忙", "away": "放下手机", "sleep": "睡觉"}
	var b strings.Builder
	var prevMode, prevCity string
	for i, seg := range segments {
		mode := seg.Get("mode").Str
		if seg.Get("sleep").Bool() {
			mode = "sleep"
		}
		city := seg.Get("city").Str
		start, err := time.ParseInLocation("2006-01-02T15:04:05", seg.Get("start").Str, time.Local)
		if err != nil {
			log.Warn().Err(err).Msg("解析日程开始时间失败")
			continue
		}
		activity := escape(seg.Get("doing").Str)
		if tag := persona.SourceTag(seg.Get("source").Str); tag != "" {
			activity += `<span class="tag">` + escape(tag) + `</span>`
		}
		current := i == len(segments)-1
		class := "m-" + escape(mode)
		if current {
			class += " is-now"
			focus := modes[mode]
			switch mode {
			case "away":
				focus = "放下手机了"
			case "sleep":
				focus = "在睡觉"
			}
			if calls > 0 {
				focus += fmt.Sprintf("，被叫了 %d 次", calls)
			}
			fields["focus"] = `<p class="focus">` + focus + `</p>`
			fields["city"] = escape(city)
			fields["now"] = nowHTML(activity, start, until, now)
		}
		fmt.Fprintf(&b, `<li class="%s"><time>%s</time><p>`, class, start.Format("15:04"))
		if current || mode != prevMode {
			fmt.Fprintf(&b, `<span class="mode">%s</span>`, modes[mode])
		}
		if i > 0 && city != prevCity {
			fmt.Fprintf(&b, `<span class="city">到%s</span>`, escape(city))
		}
		b.WriteString(activity)
		b.WriteString("</p></li>")
		prevMode, prevCity = mode, city
	}
	fields["today"] = `<section class="today">
  <p class="head">今天</p>
  <ol>` + b.String() + `</ol>
</section>`
	return fields
}

// 在淡出带按通道跨度做中位切分，从占比足够的颜色中取彩度最高的一组。
func baseColor(img *image.NRGBA) string {
	h := float64(img.Bounds().Dy())
	band := imaging.Crop(img, image.Rect(0, int(math.RoundToEven(h*.45)), img.Bounds().Dx(), int(math.RoundToEven(h*.85))))
	sample := imaging.Resize(band, 64, 32, imaging.CatmullRom)
	pixels := make([][3]int, 0, 64*32)
	for i := 0; i < len(sample.Pix); i += 4 {
		pixels = append(pixels, [3]int{int(sample.Pix[i]), int(sample.Pix[i+1]), int(sample.Pix[i+2])})
	}
	groups := [][][3]int{pixels}
	for len(groups) < 6 {
		best, axis, size := -1, 0, 0
		for i, group := range groups {
			if len(group) <= size {
				continue
			}
			lo, hi := group[0], group[0]
			for _, pixel := range group {
				for k, v := range pixel {
					lo[k] = min(lo[k], v)
					hi[k] = max(hi[k], v)
				}
			}
			span := 0
			for k, weight := range []int{77, 150, 29} {
				if diff := (hi[k] - lo[k]) * weight; diff > span {
					best, axis, size, span = i, k, len(group), diff
				}
			}
		}
		if best < 0 {
			break
		}
		group := groups[best]
		slices.SortFunc(group, func(a, b [3]int) int { return cmp.Compare(b[axis], a[axis]) })
		mid := len(group) / 2
		for mid < len(group) && group[mid][axis] == group[mid-1][axis] {
			mid++
		}
		if mid == len(group) {
			for group[mid-1][axis] == group[len(group)-1][axis] {
				mid--
			}
		}
		groups[best] = group[:mid]
		groups = append(groups, group[mid:])
	}
	var result [3]int
	best := -1
	for _, group := range groups {
		if float64(len(group)) < .12*float64(len(pixels)) {
			continue
		}
		var rgb [3]int
		for _, p := range group {
			for i, v := range p {
				rgb[i] += v
			}
		}
		for i, v := range rgb {
			rgb[i] = (v + len(group)/2) / len(group)
		}
		high, low := slices.Max(rgb[:]), slices.Min(rgb[:])
		span := high - low
		if span <= best {
			continue
		}
		best = span
		// 固定 HSV 亮度，按原通道的相对距离保留色相。
		saturation := min(1.5*float64(span)/float64(max(1, high)), .45)
		for k, v := range rgb {
			result[k] = int(math.RoundToEven(.17 * 255 * (1 - saturation*float64(high-v)/float64(max(1, span)))))
		}
	}
	return fmt.Sprintf("#%02x%02x%02x", result[0], result[1], result[2])
}

// Wallpaper 把相册照片裁切缩放到状态卡片背景，计算底色并把图片内嵌到字段中。
func Wallpaper(path string, fields map[string]string) error {
	img, err := imaging.Open(path)
	if err != nil {
		return err
	}
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	shown := max(520, min(760, int(math.RoundToEven(600*float64(h)/float64(w)))))
	ratio := 600 / float64(shown)
	var box image.Rectangle
	if float64(w)/float64(h) > ratio {
		kept := max(1, int(math.RoundToEven(float64(h)*ratio)))
		left := (w - kept) / 2
		box = image.Rect(left, 0, left+kept, h)
	} else {
		kept := max(1, int(math.RoundToEven(float64(w)/ratio)))
		top := int(math.RoundToEven(float64(h-kept) * .3))
		box = image.Rect(0, top, w, top+kept)
	}
	fitted := imaging.Resize(imaging.Crop(img, box), 1200, shown*2, imaging.Lanczos)
	var data bytes.Buffer
	if err := jpeg.Encode(&data, fitted, &jpeg.Options{Quality: 88}); err != nil {
		return err
	}
	fields["base"] = baseColor(fitted)
	fields["photo_height"] = strconv.Itoa(shown)
	fields["photo_class"] = "has-photo"
	fields["photo"] = `<img class="photo" src="` + dataURL("image/jpeg", data.Bytes()) + `">`
	return nil
}

// 同时有多张卡片在渲染时共用一个 Chromium，最后一个渲染结束后关闭，空闲时不保留浏览器进程。
type sharedBrowser struct {
	root      context.Context
	closeRoot context.CancelFunc
	stop      context.CancelFunc
	users     int
}

var (
	renderMu      sync.Mutex
	renderBrowser *sharedBrowser
	renderSlots   = make(chan struct{}, 2)
)

func (b *sharedBrowser) alive() bool {
	if b.root.Err() != nil {
		return false
	}
	c := chromedp.FromContext(b.root)
	if c == nil || c.Browser == nil {
		return false
	}
	select {
	case <-c.Browser.LostConnection:
		return false
	default:
		return true
	}
}

func (b *sharedBrowser) invalidate() {
	renderMu.Lock()
	if renderBrowser == b {
		renderBrowser = nil
	}
	renderMu.Unlock()
}

func acquireBrowser(ctx context.Context, browserPath string) (*sharedBrowser, error) {
	renderMu.Lock()
	defer renderMu.Unlock()
	if renderBrowser != nil {
		if renderBrowser.alive() {
			renderBrowser.users++
			return renderBrowser, nil
		}
		renderBrowser = nil
	}
	opts := append([]chromedp.ExecAllocatorOption{}, chromedp.DefaultExecAllocatorOptions[:]...)
	if browserPath != "" {
		paths, err := filepath.Glob(filepath.Join(browserPath, "chromium-*", "chrome-linux*", "chrome"))
		if err != nil {
			return nil, err
		}
		if len(paths) > 0 {
			opts = append(opts, chromedp.ExecPath(paths[len(paths)-1]))
		}
	}
	allocator, stop := chromedp.NewExecAllocator(ctx, opts...)
	root, closeRoot := chromedp.NewContext(allocator)
	// 首次 chromedp.Run 绑定浏览器生命周期，不能直接给 root 设超时；用独立看门狗限制启动耗时。
	watchdog := time.AfterFunc(15*time.Second, func() {
		closeRoot()
		stop()
	})
	_, err := chromedp.Run(root, chromedp.Title())
	timedOut := !watchdog.Stop()
	if err != nil || timedOut || root.Err() != nil {
		closeRoot()
		stop()
		if err != nil {
			if timedOut {
				return nil, fmt.Errorf("启动 Chromium 超时: %w", err)
			}
			return nil, err
		}
		if timedOut {
			return nil, errors.New("启动 Chromium 超时")
		}
		return nil, root.Err()
	}
	renderBrowser = &sharedBrowser{root: root, closeRoot: closeRoot, stop: stop, users: 1}
	return renderBrowser, nil
}

func (b *sharedBrowser) release() {
	renderMu.Lock()
	b.users--
	last := b.users == 0
	if last && renderBrowser == b {
		renderBrowser = nil
	}
	renderMu.Unlock()
	if last {
		b.closeRoot()
		b.stop()
	}
}

// Render 用内嵌模板和字段生成 HTML，并截图为图片返回；同一时刻的并发渲染共用一个 Chromium。
func Render(ctx context.Context, browserPath, name string, values map[string]string) ([]byte, error) {
	source, err := pages.ReadFile(name + ".html")
	if err != nil {
		return nil, err
	}
	text := field.ReplaceAllStringFunc(string(source), func(key string) string { return values[key[2:len(key)-2]] })
	select {
	case renderSlots <- struct{}{}:
		defer func() { <-renderSlots }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	browser, err := acquireBrowser(ctx, browserPath)
	if err != nil {
		return nil, err
	}
	defer browser.release()
	tab, closeTab := chromedp.NewContext(browser.root)
	defer closeTab()
	deadline, cancel := context.WithTimeout(tab, 30*time.Second)
	defer cancel()
	width := map[string]int64{"impression": 680, "status": 600, "persona": 600, "token_stats": 520, "notes": 520}[name]
	scale := 2.
	if name == "impression" {
		scale = 3
	}
	check := func(err error) error {
		if err != nil && !browser.alive() {
			browser.invalidate()
		}
		return err
	}
	viewport := chromedp.EmulateViewport(width, 200, chromedp.EmulateScale(scale))
	if _, err := chromedp.Run(deadline, viewport); err != nil {
		return nil, check(err)
	}
	if _, err := chromedp.Run(deadline, chromedp.Navigate("about:blank")); err != nil {
		return nil, check(err)
	}
	setContent := chromedp.Func(func(ctx context.Context, t *chromedp.Target) error {
		tree, err := cdp.Call(ctx, t, page.GetFrameTree, cdp.Empty{})
		if err != nil {
			return err
		}
		_, err = cdp.Call(ctx, t, page.SetDocumentContent, page.SetDocumentContentParams{
			FrameID: tree.FrameTree.Frame.ID,
			HTML:    text,
		})
		return err
	})
	if _, err := chromedp.Run(deadline, setContent); err != nil {
		return nil, check(err)
	}
	ready := `document.readyState === 'complete' && document.fonts.status === 'loaded' && Array.from(document.images).every(i => i.complete)`
	if _, err := chromedp.Run(deadline, chromedp.Poll[bool](ready)); err != nil {
		return nil, check(err)
	}
	out, err := chromedp.Run(deadline, chromedp.FullScreenshot(100))
	if err != nil {
		return nil, check(err)
	}
	return out, nil
}
