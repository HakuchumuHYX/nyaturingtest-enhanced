package prompts

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"
	"unicode"

	"github.com/6tail/lunar-go/HolidayUtil"
)

// RestDay 判断日期是否为休息日（含法定节假日和调休），并返回中文说明。
func RestDay(t time.Time) (bool, string) {
	if h := HolidayUtil.GetHoliday(t.Format(time.DateOnly)); h != nil {
		if h.IsWork() {
			return false, h.GetName() + "调休上班"
		}
		return true, "节假日(" + h.GetName() + ")"
	}
	if t.Weekday() == time.Sunday || t.Weekday() == time.Saturday {
		return true, "周末休息"
	}
	return false, "工作日"
}

var slot = regexp.MustCompile(`\{\{\.([a-z_.]+)\}\}`)

// Render 把模板中的 {{.key}} 占位符替换为 args 中的值，只替换一次。
func Render(text string, args map[string]string) string {
	// 替换一次，群消息内出现的模板语法按原文保留。
	return slot.ReplaceAllStringFunc(text, func(s string) string { return args[s[3:len(s)-2]] })
}

// Dynamic 按指定键顺序把 fields 序列化为 payload 并渲染模板，避免 map 排序影响缓存前缀。
func Dynamic(text string, keys []string, fields map[string]any, args map[string]string) (string, error) {
	// Go map 序列化按键名排序，会改变缓存前缀。
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	buf.WriteByte('{')
	for i, key := range keys {
		value, ok := fields[key]
		if !ok {
			return "", fmt.Errorf("缺少提示词输入 %s", key)
		}
		if i > 0 {
			buf.WriteByte(',')
		}
		fmt.Fprintf(&buf, `"%s":`, key)
		if err := enc.Encode(value); err != nil {
			return "", err
		}
		buf.Truncate(buf.Len() - 1)
	}
	buf.WriteByte('}')
	args["payload"] = buf.String()
	return Render(text, args), nil
}

// Prefix 按字符数截断文本，不加省略号。
func Prefix(s string, limit int) string {
	if limit <= 0 {
		return ""
	}
	count := 0
	for i := range s {
		if count == limit {
			return s[:i]
		}
		count++
	}
	return s
}

var stickerTags = strings.Split(StickerTags, "、")

// StickerTag 判断标签是否属于允许的表情包分类。
func StickerTag(tag string) bool {
	return slices.Contains(stickerTags, tag)
}

// Limit 把文本限制在 limit 个字符内，超长时截断并追加省略号。
func Limit(s string, limit int) string {
	if limit <= 0 {
		return ""
	}
	count := 0
	cut := -1
	for i := range s {
		if count == limit-1 {
			cut = i
		}
		if count == limit {
			return strings.TrimRightFunc(s[:cut], unicode.IsSpace) + "…"
		}
		count++
	}
	return s
}

// TimeInfo 生成带日期、星期、时段和节假日/工作日说明的时间文本。
func TimeInfo(t time.Time) string {
	period := "深夜"
	switch h := t.Hour(); {
	case h < 6 || h >= 23:
	case h < 9:
		period = "清晨"
	case h < 12:
		period = "上午"
	case h < 14:
		period = "中午"
	case h < 18:
		period = "下午"
	default:
		period = "晚上"
	}
	_, day := RestDay(t)
	return fmt.Sprintf("%s 周%c [%s] [%s]", t.Format("2006年01月02日 15:04"), []rune("日一二三四五六")[t.Weekday()], period, day)
}

// NextDays 返回从明天起六天的日期、星期及休息/调休标注，并在未来 7～30 天有新节假日时补充最近一个。
func NextDays(day time.Time) string {
	var days, seen []string
	for i := 1; i <= 6; i++ {
		d := day.AddDate(0, 0, i)
		rest, description := RestDay(d)
		label := ""
		switch {
		case description == "周末休息":
			label = "（休息日）"
		case rest:
			name := strings.TrimSuffix(strings.TrimPrefix(description, "节假日("), ")")
			label = "（" + name + "）"
			seen = append(seen, name)
		case description != "工作日":
			label = "（" + description + "）"
		}
		days = append(days, fmt.Sprintf("%s 周%c%s", d.Format("01-02"), []rune("日一二三四五六")[d.Weekday()], label))
	}
	result := strings.Join(days, "、")
	for i := 7; i <= 30; i++ {
		d := day.AddDate(0, 0, i)
		h := HolidayUtil.GetHoliday(d.Format(time.DateOnly))
		if h == nil || h.IsWork() {
			continue
		}
		name := h.GetName()
		if slices.Contains(seen, name) {
			continue
		}
		span := 1
		for j := i + 1; j <= i+14; j++ {
			nh := HolidayUtil.GetHoliday(day.AddDate(0, 0, j).Format(time.DateOnly))
			if nh == nil || nh.IsWork() || nh.GetName() != name {
				break
			}
			span++
		}
		if span > 1 {
			return result + fmt.Sprintf("\n更往后：%s 起%s放假%d天（%d天后）", d.Format("01-02"), name, span, i)
		}
		return result + fmt.Sprintf("\n更往后：%s %s放假（%d天后）", d.Format("01-02"), name, i)
	}
	return result
}
