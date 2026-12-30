// Package messages 解析 OneBot 事件消息，统一处理文本段落、引用、@、图片占位和消息标识。
package messages

import (
	"cmp"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/google/uuid"
	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"
	"github.com/wdvxdr1123/ZeroBot/message"
)

// GroupBot 是同一账号上其他插件发出的消息使用的虚拟发送者 ID。
const GroupBot = "group_bot"

// PhotoFailedNote 与 PhotoBlockedNote 是发图失败或被拦截时写入消息记录的占位通知。
const (
	PhotoFailedNote  = `[想发一张照片，没发出去]`
	PhotoBlockedNote = `[这张照片发不出去]`
)

// Picture 记录消息中一张图片或表情包的地址、占位标记和是否为引用内容。
type Picture struct {
	URL, Unique, Marker string
	Sticker, Quoted     bool
}

// Kind 返回图片类别对应的中文标签。
func (p Picture) Kind() string {
	if p.Sticker {
		return "表情包"
	}
	return "图片"
}

// AddPicture 为图片生成占位标记并登记，返回插入正文的标记。
func (m *Message) AddPicture(data gjson.Result, quoted bool) string {
	pic := Picture{URL: data.Get("url").Str, Unique: data.Get("file_unique").String(), Sticker: data.Get("sub_type").Int() == 1, Quoted: quoted}
	pic.Marker = "[" + pic.Kind() + "#" + uuid.NewString()[:8] + "]"
	m.Pictures = append(m.Pictures, pic)
	return pic.Marker
}

// ReplacePicture 把正文中的图片占位标记替换为最终描述；引用图片只更新完整正文。
func (m *Message) ReplacePicture(pic Picture, text string) {
	m.Content = strings.Replace(m.Content, pic.Marker, text, 1)
	if !pic.Quoted {
		m.OwnText = strings.Replace(m.OwnText, pic.Marker, text, 1)
	}
}

// WithoutMarkers 返回去掉图片临时标记、改用类别占位的副本，供持久化和历史展示。
// 临时标识只用于在线回填，重启后没有对应的描述任务。
func (m Message) WithoutMarkers() Message {
	for _, pic := range m.Pictures {
		m.ReplacePicture(pic, "["+pic.Kind()+"]")
	}
	return m
}

// Message 是插件内部流转和入库的统一消息结构。
type Message struct {
	ForwardID, ReactionID, ReactionEmoji                  string
	Reactors                                              []string
	Pictures                                              []Picture
	CaptionDone                                           chan struct{}
	ID, User, Name                                        string
	Content, OwnText                                      string
	Time                                                  time.Time
	ToMe, Poke, Notice, Forward, Substantive, OnlySticker bool
	ReactionOwn                                           bool
	Mentions                                              map[string]string
	ReplyID                                               string
}

// EnsureID 在缺少消息 ID 时生成随机 UUID。
func (m *Message) EnsureID() {
	if m.ID != "" {
		return
	}
	m.ID = uuid.NewString()
}

// PlatformID 返回可用于 OneBot 接口的原始数字消息 ID；本地生成 ID 和动作消息返回空串。
func (m Message) PlatformID() string {
	id, err := strconv.ParseInt(m.ID, 10, 64)
	if err != nil || id == 0 || m.Action() {
		return ""
	}
	return m.ID
}

// Recall 在消息正文末尾附加撤回标注，保留原文以便知晓原内容与撤回操作人。
func (m *Message) Recall(note string) {
	if strings.HasSuffix(m.Content, note) {
		return
	}
	if m.Content == "" {
		m.Content = note
		return
	}
	m.Content += " " + note
}

// Action 判断消息是否为通知、戳一戳、贴表情或照片提示等非真实发言。
func (m Message) Action() bool {
	return m.Notice || m.Poke || m.ReactionID != ""
}

// Addresses 判断消息是否 @、回复或按名字/别名提到了角色。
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

// DistinctName 给与角色或“群里的bot”重名的成员附加用户 ID，避免提示词混淆。
func DistinctName(name, id, bot string) string {
	if name == bot || name == "群里的bot" {
		return name + "（" + id + "）"
	}
	return name
}

// FaceName 把 QQ 表情 ID 解析为名称；数字 ID 优先按 Unicode 码点还原，其余查表。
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
	return "[卡片: " + limitText(text, 120) + "]"
}

func limitText(s string, limit int) string {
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

// SegmentText 把单个 OneBot 消息段转换为提示词中展示的文本占位。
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

// Segments 读取事件的段数组；字符串格式（CQ 码）会先解析为段结构。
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

// Read 把 OneBot 消息事件解析为 Message，处理引用原文、@、图片占位、合并转发和发言实质判定。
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
	hasSticker, hasOther := false, false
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
			pictures := original.Pictures
			if utf8.RuneCountInString(content) > 800 {
				content = string([]rune(content)[:800])
				for _, pic := range original.Pictures {
					if start := strings.Index(original.Content, pic.Marker); start >= 0 && start < len(content) && start+len(pic.Marker) > len(content) {
						content = content[:start]
					}
				}
				pictures = make([]Picture, 0, len(original.Pictures))
				for _, pic := range original.Pictures {
					if strings.Contains(content, pic.Marker) {
						pictures = append(pictures, pic)
					}
				}
				content += "..."
			}
			fmt.Fprintf(&body, ` [回复 %s: "%s"] `, original.Name, content)
			m.Pictures = append(m.Pictures, pictures...)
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
			hasOther = true
		case "image":
			if text == "" {
				text = m.AddPicture(data, false)
				if data.Get("sub_type").Int() == 1 {
					hasSticker = true
				} else {
					words.WriteString(text)
					hasOther = true
				}
			} else {
				hasOther = true
			}
		case "forward":
			if !m.Forward {
				m.ForwardID = data.Get("id").String()
				m.Forward = m.ForwardID != ""
			}
			words.WriteString(text)
			hasOther = true
		case "text", "json", "file":
			words.WriteString(text)
			if strings.TrimSpace(text) != "" {
				hasOther = true
			}
		default:
			if strings.TrimSpace(text) != "" {
				hasOther = true
			}
		}
		body.WriteString(text)
		own.WriteString(text)
	}
	m.Content = strings.TrimSpace(body.String())
	m.OwnText = strings.TrimSpace(own.String())
	m.OnlySticker = hasSticker && !hasOther
	text := strings.TrimSpace(words.String())
	m.Substantive = m.User != GroupBot && utf8.RuneCountInString(text) >= 4 && strings.IndexFunc(text, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }) >= 0
	return m
}

// ReplyMode 控制 StripMarkers 对 `[回复 某人: "…"]` 标记的处理方式。
type ReplyMode int

const (
	ReplyDrop  ReplyMode = iota // 剔除引用，避免重复计词频
	ReplyBody                   // 展开引用原文，供看群命中黑话注入
	ReplyQuote                  // 保留简短「回复某人「…」」，供黑话推断保留因果语境
)

var (
	unwrapPrefixes = []string{"[图片: ", "[表情包: ", "[卡片: "}
	dropExact      = map[string]bool{
		"[图片]": true, "[表情包]": true, "[表情]": true, "[语音]": true,
		"[视频]": true, "[卡片]": true, "[合并转发]": true, "[回复]": true,
	}
	dropPrefixes = []string{"[图片#", "[表情包#", "[表情:", "[文件: "}
)

// HasReply 判断消息正文是否包含引用标记。
func HasReply(content string) bool {
	return strings.Contains(content, "[回复 ") || strings.Contains(content, "[回复]")
}

// ParseLeadingReply 解析位于消息开头的 `[回复 某人: "原文"] 其余内容`，返回被回复人、原文与剩余正文。
func ParseLeadingReply(content string) (who, quoted, rest string, ok bool) {
	if !strings.HasPrefix(content, "[回复 ") {
		return "", "", "", false
	}
	sep := strings.Index(content, `: "`)
	if sep <= len("[回复 ") {
		return "", "", "", false
	}
	bodyStart := sep + len(`: "`)
	closeIdx := findReplyEnd(content, bodyStart)
	if closeIdx < bodyStart {
		return "", "", "", false
	}
	who = strings.TrimSpace(content[len("[回复 "):sep])
	quoted = content[bodyStart:closeIdx]
	rest = strings.TrimSpace(content[closeIdx+len(`"]`):])
	return who, quoted, rest, true
}

// ImageCaption 提取整条 `[图片: 描述]` 消息里的纯图片描述；不匹配或含额外括号时返回 false。
func ImageCaption(content string) (string, bool) {
	caption, ok := strings.CutPrefix(content, "[图片: ")
	if !ok {
		return "", false
	}
	caption, ok = strings.CutSuffix(caption, "]")
	if !ok || caption == "" || strings.ContainsAny(caption, "[]") {
		return "", false
	}
	return caption, true
}

// IsVisualOnlySticker 判断消息是否为纯视觉、无配字的单张表情包描述。
func IsVisualOnlySticker(content string) bool {
	trimmed := strings.TrimSpace(content)
	return strings.HasPrefix(trimmed, "[表情包:") && strings.HasSuffix(trimmed, "]") &&
		strings.Count(trimmed, "[") == 1 && !strings.Contains(trimmed, "配字")
}

// findBracketEnd 返回从 start（指向 '['）开始的配对 ']' 下标；允许内部嵌套 '[...]'。
func findBracketEnd(s string, start int) int {
	depth := 0
	for i := start; i < len(s); i++ {
		switch s[i] {
		case '[':
			depth++
		case ']':
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

// findReplyEnd 返回从 bodyStart（紧跟 `: "`）开始、与外层 `[回复 ` 配对的 `"]` 下标。
// 遇到嵌套引用时按深度匹配；若内层引用被截断导致深度未归零，退回到最后一次出现的 `"]`。
func findReplyEnd(s string, bodyStart int) int {
	depth, lastClose := 1, -1
	for i := bodyStart; i < len(s); i++ {
		if strings.HasPrefix(s[i:], "[回复 ") {
			depth++
			i += len("[回复 ") - 1
			continue
		}
		if strings.HasPrefix(s[i:], `"]`) {
			lastClose = i
			depth--
			if depth == 0 {
				return i
			}
			i++
		}
	}
	return lastClose
}

// StripMarkers 去掉系统方括号占位标记，展开图片/表情包/卡片/转发摘要，
// 并按 mode 控制 `[回复 某人: "…"]` 的保留方式；不识别的方括号（如群名片）原样保留。
func StripMarkers(text string, mode ReplyMode) string {
	var out strings.Builder
	out.Grow(len(text))
	for i := 0; i < len(text); {
		if text[i] != '[' {
			out.WriteByte(text[i])
			i++
			continue
		}
		rest := text[i:]
		// 先处理引用标记，避免群名片自带方括号时被拆碎。
		if strings.HasPrefix(rest, "[回复 ") {
			if sep := strings.Index(rest, `: "`); sep > len("[回复 ") {
				bodyStart := i + sep + len(`: "`)
				if closeIdx := findReplyEnd(text, bodyStart); closeIdx >= bodyStart {
					who := strings.TrimSpace(rest[len("[回复 "):sep])
					body := text[bodyStart:closeIdx]
					switch mode {
					case ReplyBody:
						out.WriteByte(' ')
						out.WriteString(StripMarkers(body, ReplyBody))
						out.WriteByte(' ')
					case ReplyQuote:
						cleaned := strings.Join(strings.Fields(StripMarkers(body, ReplyDrop)), " ")
						if cleaned == "" {
							cleaned = strings.Join(strings.Fields(StripMarkers(body, ReplyBody)), " ")
						}
						if cleaned == "" {
							out.WriteByte(' ')
						} else {
							out.WriteString(" 回复")
							out.WriteString(who)
							out.WriteString("「")
							out.WriteString(limitText(cleaned, 35))
							out.WriteString("」 ")
						}
					default:
						out.WriteByte(' ')
					}
					i = closeIdx + len(`"]`)
					continue
				}
			}
		}
		// 展开图片/表情包/卡片描述（若因 800 字截断缺失右括号，仍剥掉头部前缀保留正文）。
		unwrapped := false
		for _, prefix := range unwrapPrefixes {
			if !strings.HasPrefix(rest, prefix) {
				continue
			}
			end := findBracketEnd(text, i)
			if end < 0 {
				out.WriteByte(' ')
				out.WriteString(StripMarkers(text[i+len(prefix):], mode))
				i = len(text)
			} else {
				out.WriteByte(' ')
				out.WriteString(StripMarkers(text[i+len(prefix):end], mode))
				out.WriteByte(' ')
				i = end + 1
			}
			unwrapped = true
			break
		}
		if unwrapped {
			continue
		}
		// 展开合并转发摘要：[合并转发 N条（…）: 摘要]
		if strings.HasPrefix(rest, "[合并转发 ") {
			end := findBracketEnd(text, i)
			innerEnd := end
			if innerEnd < 0 {
				innerEnd = len(text)
			}
			if _, body, ok := strings.Cut(text[i+1:innerEnd], ": "); ok {
				out.WriteByte(' ')
				out.WriteString(StripMarkers(body, mode))
				out.WriteByte(' ')
				if end < 0 {
					i = len(text)
				} else {
					i = end + 1
				}
				continue
			}
		}
		// 删除已知无正文占位标记与撤回后缀。
		if end := findBracketEnd(text, i); end > i {
			token := text[i : end+1]
			drop := dropExact[token] || (strings.HasPrefix(token, "[该消息已被") && strings.HasSuffix(token, "撤回]"))
			if !drop {
				for _, prefix := range dropPrefixes {
					if strings.HasPrefix(token, prefix) {
						drop = true
						break
					}
				}
			}
			if drop {
				out.WriteByte(' ')
				i = end + 1
				continue
			}
		}
		out.WriteByte(text[i])
		i++
	}
	return out.String()
}
