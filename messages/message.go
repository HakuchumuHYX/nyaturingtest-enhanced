package messages

import (
	"cmp"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"
	"github.com/wdvxdr1123/ZeroBot/message"

	"autochat/plugins/nyaturingtest/prompts"
)

const GroupBot = "group_bot"

type Picture struct {
	URL, Unique, Marker string
	Sticker, Quoted     bool
}

func (p Picture) Kind() string {
	if p.Sticker {
		return "表情包"
	}
	return "图片"
}

func (m *Message) AddPicture(data gjson.Result, quoted bool, source string) string {
	pic := Picture{URL: data.Get("url").Str, Unique: data.Get("file_unique").String(), Sticker: data.Get("sub_type").Int() == 1, Quoted: quoted}
	for {
		pic.Marker = "[" + pic.Kind() + "#" + uuid.NewString()[:8] + "]"
		if !strings.Contains(source, pic.Marker) && !slices.ContainsFunc(m.Pictures, func(old Picture) bool { return old.Marker == pic.Marker }) {
			break
		}
	}
	m.Pictures = append(m.Pictures, pic)
	return pic.Marker
}

func (m *Message) ReplacePicture(pic Picture, text string) {
	m.Content = strings.Replace(m.Content, pic.Marker, text, 1)
	if !pic.Quoted {
		m.OwnText = strings.Replace(m.OwnText, pic.Marker, text, 1)
	}
}

// 临时标识只用于在线回填，重启后没有对应的描述任务。
func (m Message) WithoutMarkers() Message {
	for _, pic := range m.Pictures {
		m.ReplacePicture(pic, "["+pic.Kind()+"]")
	}
	return m
}

type Message struct {
	ForwardID, ReactionID, ReactionEmoji     string
	Reactors                                 []string
	Pictures                                 []Picture
	CaptionDone                              chan struct{}
	ID, User, Name                           string
	Content, OwnText                         string
	Time                                     time.Time
	ToMe, Poke, Notice, Forward, Substantive bool
	Mentions                                 map[string]string
	ReplyID                                  string
}

// 与 Python message_final_id 一致，首次入队后即使内容被补写也沿用同一个 ID。
func (m *Message) EnsureID() {
	if m.ID != "" {
		return
	}
	stamp := strconv.FormatFloat(float64(m.Time.UnixMicro())/1e6, 'f', -1, 64)
	if !strings.Contains(stamp, ".") {
		stamp += ".0"
	}
	key := strings.Join([]string{strings.ToValidUTF8(m.Content, ""), stamp, m.User, strings.ToValidUTF8(m.Name, "")}, "_")
	m.ID = uuid.NewSHA1(uuid.NameSpaceDNS, []byte(key)).String()
}

func (m Message) PlatformID() string {
	id, err := strconv.ParseInt(m.ID, 10, 64)
	if err != nil || id == 0 || m.Action() {
		return ""
	}
	return m.ID
}

func (m *Message) Recall(content string) {
	m.Content = content
	m.OwnText = ""
	m.Substantive = false
	m.Pictures = nil
}

func (m Message) Action() bool {
	// SQLite 只保存消息正文，照片失败通知重载后仍应排除在真实发言之外。
	photoNote := m.User == "" && (m.Content == prompts.PhotoFailedNote || m.Content == prompts.PhotoBlockedNote)
	return m.Notice || m.Poke || m.ReactionID != "" || photoNote
}

func (m Message) Addresses(name string, aliases []string) bool {
	if m.Name == name || m.User == GroupBot || m.Action() || m.Forward {
		return false
	}
	if m.ToMe {
		return true
	}
	for _, word := range append([]string{name}, aliases...) {
		word = strings.ToLower(strings.TrimSpace(word))
		if utf8.RuneCountInString(word) >= 2 && strings.Contains(strings.ToLower(m.OwnText), word) {
			return true
		}
	}
	return false
}

func DistinctName(name, id, bot string) string {
	if name == bot || name == "群里的bot" {
		return name + "（" + id + "）"
	}
	return name
}

func FaceName(id string, faces map[string]string) string {
	if len(id) > 3 {
		if code, err := strconv.ParseUint(id, 10, 32); err == nil && code <= utf8.MaxRune {
			return string(rune(code))
		}
	}
	return faces[id]
}

func cardText(card gjson.Result) string {
	if card.Type == gjson.String {
		if !gjson.Valid(card.Str) {
			log.Warn().Msg("卡片 JSON 解析失败")
			return "[卡片]"
		}
		card = gjson.Parse(card.Str)
	}
	prompt := strings.TrimSpace(card.Get("prompt").String())
	parts := []string{prompt}
	seen := map[string]bool{}
	if meta := card.Get("meta"); meta.IsObject() {
		meta.ForEach(func(_, item gjson.Result) bool {
			for _, key := range []string{"title", "desc"} {
				value := strings.TrimSpace(item.Get(key).String())
				if value != "" && !strings.Contains(prompt, value) && !seen[value] {
					parts = append(parts, value)
					seen[value] = true
				}
			}
			return true
		})
	}
	text := strings.TrimSpace(strings.Join(parts, " "))
	if text == "" {
		return "[卡片]"
	}
	return "[卡片: " + prompts.Limit(text, 120) + "]"
}

func SegmentText(kind string, data gjson.Result, faces map[string]string) string {
	switch kind {
	case "text":
		return data.Get("text").String()
	case "json":
		return cardText(data.Get("data"))
	case "file":
		return "[文件: " + cmp.Or(data.Get("name").Str, data.Get("file").Str, "未知") + "]"
	case "forward":
		return "[合并转发]"
	case "record":
		return "[语音]"
	case "video":
		return "[视频]"
	case "face":
		if name := FaceName(data.Get("id").String(), faces); name != "" {
			return "[表情:" + name + "]"
		}
		return "[表情]"
	case "dice":
		return "[表情:骰子]"
	case "rps":
		return "[表情:包剪锤]"
	case "image", "mface":
		if data.Get("emoji_id").String() != "" {
			if name := strings.Trim(data.Get("summary").Str, "[] "); name != "" {
				return "[表情:" + name + "]"
			}
		}
	}
	return ""
}

func Segments(event gjson.Result) []gjson.Result {
	segments := event.Get("message")
	if segments.Type == gjson.String {
		data, err := json.Marshal(message.ParseMessageFromString(segments.Str))
		if err != nil {
			log.Error().Err(err).Msg("序列化消息失败")
			return nil
		}
		segments = gjson.ParseBytes(data)
	}
	return segments.Array()
}

// QQ 自动附带的 @ 只消去紧挨回复段的一个，保留用户手动添加的 @。
func autoAt(segments []gjson.Result, reply int, self string) int {
	for _, step := range []int{1, -1} {
		for i := reply + step; i >= 0 && i < len(segments); i += step {
			seg := segments[i]
			if seg.Get("type").Str == "text" && strings.TrimSpace(seg.Get("data.text").Str) == "" {
				continue
			}
			if seg.Get("type").Str == "at" && seg.Get("data.qq").String() == self {
				return i
			}
			break
		}
	}
	return -1
}

func Read(event gjson.Result, botName string, segments []gjson.Result, faces, names map[string]string, original Message) Message {
	m := Message{ID: event.Get("message_id").String(), User: event.Get("user_id").String(), Time: time.Now(), Mentions: map[string]string{}}
	self := event.Get("self_id").String()
	if event.Get("post_type").Str == "message_sent" {
		m.User, m.Name = GroupBot, "群里的bot"
	} else {
		name := cmp.Or(strings.TrimSpace(event.Get("sender.card").Str), strings.TrimSpace(event.Get("sender.nickname").Str), m.User)
		m.Name = DistinctName(name, m.User, botName)
	}
	ignored := -1
	if original.User == GroupBot && m.User != GroupBot {
		for i, seg := range segments {
			if seg.Get("type").Str == "reply" {
				ignored = autoAt(segments, i, self)
				break
			}
		}
	}
	var body, own, words strings.Builder
	for i, seg := range segments {
		if i == ignored {
			continue
		}
		data := seg.Get("data")
		kind := seg.Get("type").Str
		text := SegmentText(kind, data, faces)
		switch kind {
		case "reply":
			m.ReplyID = data.Get("id").String()
			if original.User == self {
				m.ToMe = m.User != GroupBot
			} else if original.User != "" && original.User != GroupBot {
				m.Mentions[original.User] = original.Name
			}
			if original.Name == "" {
				body.WriteString(" [回复] ")
				continue
			}
			content := original.Content
			if utf8.RuneCountInString(content) > 800 {
				content = string([]rune(content)[:800])
				for _, pic := range original.Pictures {
					if start := strings.Index(original.Content, pic.Marker); start >= 0 && start < len(content) && start+len(pic.Marker) > len(content) {
						content = content[:start]
					}
				}
				content += "..."
			}
			fmt.Fprintf(&body, ` [回复 %s: "%s"] `, original.Name, content)
			m.Pictures = append(m.Pictures, original.Pictures...)
			continue
		case "at":
			id := data.Get("qq").String()
			if id == "" {
				continue
			}
			name := id
			if id == self {
				m.ToMe = m.User != GroupBot
				name = botName
			} else if names[id] != "" {
				name = names[id]
				m.Mentions[id] = name
			}
			text = " @" + name + " "
		case "image":
			if text == "" {
				text = m.AddPicture(data, false, event.Raw+original.Content)
				if data.Get("sub_type").Int() != 1 {
					words.WriteString(text)
				}
			}
		case "forward":
			if !m.Forward {
				m.ForwardID = data.Get("id").String()
				m.Forward = m.ForwardID != ""
			}
			words.WriteString(text)
		case "text", "json", "file":
			words.WriteString(text)
		}
		body.WriteString(text)
		own.WriteString(text)
	}
	m.Content = strings.TrimSpace(body.String())
	m.OwnText = strings.TrimSpace(own.String())
	text := strings.TrimSpace(words.String())
	m.Substantive = m.User != GroupBot && utf8.RuneCountInString(text) >= 4 && strings.IndexFunc(text, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }) >= 0
	return m
}
