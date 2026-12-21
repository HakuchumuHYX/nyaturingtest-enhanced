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
	"unicode/utf8"

	"github.com/6tail/lunar-go/HolidayUtil"
)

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

func Render(text string, args map[string]string) string {
	// 替换一次，群消息内出现的模板语法按原文保留。
	return slot.ReplaceAllStringFunc(text, func(s string) string { return args[s[3:len(s)-2]] })
}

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

func Prefix(text string, limit int) string {
	if utf8.RuneCountInString(text) <= limit {
		return text
	}
	return string([]rune(text)[:limit])
}

var stickerTags = strings.Split(StickerTags, "、")

func StickerTag(tag string) bool {
	return slices.Contains(stickerTags, tag)
}

func Limit(s string, n int) string {
	if n <= 0 {
		return ""
	}
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	return strings.TrimRightFunc(string([]rune(s)[:n-1]), unicode.IsSpace) + "…"
}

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

func NextDays(day time.Time) string {
	var days []string
	for i := 1; i <= 6; i++ {
		d := day.AddDate(0, 0, i)
		rest, description := RestDay(d)
		label := ""
		switch {
		case description == "周末休息":
			label = "（休息日）"
		case rest:
			label = "（" + strings.TrimSuffix(strings.TrimPrefix(description, "节假日("), ")") + "）"
		case description != "工作日":
			label = "（" + description + "）"
		}
		days = append(days, fmt.Sprintf("%s 周%c%s", d.Format("01-02"), []rune("日一二三四五六")[d.Weekday()], label))
	}
	return strings.Join(days, "、")
}
