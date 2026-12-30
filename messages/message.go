// Package messages 解析 OneBot 事件消息，统一处理文本段落、引用、@、图片占位和消息标识。
package messages

import (
	"bytes"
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
)

// GroupBot 是同一账号上其他插件发出的消息使用的虚拟发送者 ID。
const GroupBot = "group_bot"

// PhotoFailedNote 与 PhotoBlockedNote 是发图失败或被拦截时写入消息记录的占位通知。
const (
	PhotoFailedNote  = `[想发一张照片，没发出去]`
	PhotoBlockedNote = `[这张照片发不出去]`
)

// Kind 区分普通发言与各类群动作/系统通知。
const (
	KindMessage  = "message"
	KindReaction = "reaction"
	KindPoke     = "poke"
	KindNotice   = "notice"
)

// Part.Type 的固定取值，与入库 JSON 分段一一对应。
const (
	PartText    = "text"
	PartAt      = "at"
	PartReply   = "reply"
	PartImage   = "image"
	PartSticker = "sticker"
	PartFace    = "face"
	PartForward = "forward"
	PartCard    = "card"
	PartFile    = "file"
	PartRecord  = "record"
	PartVideo   = "video"
	PartAction  = "action"
)

// ReplyMode 控制 PlainText 对引用分段的处理方式。
type ReplyMode int

const (
	ReplyDrop  ReplyMode = iota // 跳过引用，避免重复计词频
	ReplyBody                   // 展开引用原文，供看群命中黑话注入
	ReplyQuote                  // 格式化为「回复某人「…」」，供黑话推断保留因果语境
)

// Part 是消息正文中的一个结构化分段。
type Part struct {
	Type   string `json:"type"`
	Text   string `json:"text,omitempty"`
	ID     string `json:"id,omitempty"`
	Name   string `json:"name,omitempty"`
	Digest string `json:"digest,omitempty"`
	Count  int    `json:"count,omitempty"`
	Parts  []Part `json:"parts,omitempty"`
}

// MarshalParts 把分段列表序列化为紧凑、不转义 HTML 的 JSON 数组。
func MarshalParts(parts []Part) (string, error) {
	if len(parts) == 0 {
		return "[]", nil
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(parts); err != nil {
		return "", err
	}
	return strings.TrimSuffix(buf.String(), "\n"), nil
}

// UnmarshalParts 把数据库里的 JSON 字符串反序列化为分段列表。
func UnmarshalParts(raw string) ([]Part, error) {
	if strings.TrimSpace(raw) == "" {
		return nil, nil
	}
	var parts []Part
	if err := json.Unmarshal([]byte(raw), &parts); err != nil {
		return nil, err
	}
	return parts, nil
}

// CloneParts 深拷贝分段切片（包含 reply 内嵌分段），避免异步回填时跨消息共享底层数组。
func CloneParts(parts []Part) []Part {
	if len(parts) == 0 {
		return nil
	}
	out := slices.Clone(parts)
	for i := range out {
		if len(out[i].Parts) > 0 {
			out[i].Parts = CloneParts(out[i].Parts)
		}
	}
	return out
}

// ActionParts 构造单段动作消息的分段列表。
func ActionParts(text string) []Part {
	if text == "" {
		return nil
	}
	return []Part{{Type: PartAction, Text: text}}
}

// Picture 记录待异步识别的图片或表情包地址及其在 Message.Parts 中的位置。
type Picture struct {
	URL, Unique string
	Sticker     bool
	Quoted      bool
	PartIndex   int
	QuoteIndex  int
}

// Kind 返回图片类别对应的中文标签。
func (p Picture) Kind() string {
	if p.Sticker {
		return "表情包"
	}
	return "图片"
}

// AddPicture 追加一条图片或表情包占位分段并登记异步描述任务。
func (m *Message) AddPicture(data gjson.Result, quoted bool) {
	sticker := data.Get("sub_type").Int() == 1
	partType := PartImage
	if sticker {
		partType = PartSticker
	}
	idx := len(m.Parts)
	m.Parts = append(m.Parts, Part{Type: partType})
	pic := Picture{
		URL:     data.Get("url").Str,
		Unique:  data.Get("file_unique").String(),
		Sticker: sticker,
		Quoted:  quoted,
	}
	if quoted {
		pic.QuoteIndex = idx
	} else {
		pic.PartIndex = idx
	}
	m.Pictures = append(m.Pictures, pic)
}

// SetPicture 按段下标回填图片/表情包描述与摘要；定位失败时返回 false。
func (m *Message) SetPicture(pic Picture, text, digest string) bool {
	var target *Part
	if pic.Quoted {
		if pic.PartIndex < 0 || pic.PartIndex >= len(m.Parts) {
			return false
		}
		nested := m.Parts[pic.PartIndex].Parts
		if pic.QuoteIndex < 0 || pic.QuoteIndex >= len(nested) {
			return false
		}
		target = &nested[pic.QuoteIndex]
	} else {
		if pic.PartIndex < 0 || pic.PartIndex >= len(m.Parts) {
			return false
		}
		target = &m.Parts[pic.PartIndex]
	}
	target.Text = text
	if digest != "" {
		target.Digest = digest
	}
	return true
}

// SetForward 回填第一条未展开合并转发分段的条数与摘要。
func (m *Message) SetForward(count int, summary string) bool {
	for i := range m.Parts {
		if m.Parts[i].Type == PartForward && m.Parts[i].Text == "" {
			m.Parts[i].Count = count
			m.Parts[i].Text = summary
			return true
		}
	}
	return false
}

// Message 是插件内部流转和入库的统一消息结构。
type Message struct {
	ID, User, Name        string
	Kind                  string
	ReplyID               string
	Parts                 []Part
	RecallNote            string
	Time                  time.Time
	ToMe                  bool
	ForwardID, ReactionID string
	ReactionEmoji         string
	Reactors              []string
	Pictures              []Picture
	CaptionDone           chan struct{}
	Forward, Substantive  bool
	ReactionOwn           bool
	Mentions              map[string]string
}

// MessageKind 返回规范化后的消息类型，空值默认为普通发言。
func (m Message) MessageKind() string {
	return cmp.Or(m.Kind, KindMessage)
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

// Recall 记录消息撤回标注，保留原分段内容不改写。
func (m *Message) Recall(note string) {
	m.RecallNote = note
}

// Action 判断消息是否为通知、戳一戳或贴表情等非普通发言。
func (m Message) Action() bool {
	return m.Kind != "" && m.Kind != KindMessage
}

// HasReply 判断消息是否包含引用回复。
func (m Message) HasReply() bool {
	if m.ReplyID != "" {
		return true
	}
	return slices.ContainsFunc(m.Parts, func(p Part) bool { return p.Type == PartReply })
}

// OnlySticker 判断消息是否仅包含表情包分段（忽略引用段）。
func (m Message) OnlySticker() bool {
	hasSticker := false
	for _, p := range m.Parts {
		switch p.Type {
		case PartReply:
			continue
		case PartSticker:
			hasSticker = true
		case PartText:
			if strings.TrimSpace(p.Text) != "" {
				return false
			}
		default:
			return false
		}
	}
	return hasSticker
}

// IsVisualOnlySticker 判断消息是否为单张纯视觉、无配字的表情包。
func (m Message) IsVisualOnlySticker() bool {
	return len(m.Parts) == 1 && m.Parts[0].Type == PartSticker && !strings.Contains(m.Parts[0].Text, "配字")
}

// IsPlainText 判断消息是否为无媒体、无引用、未撤回的纯文本/@发言，供每日语料复读折叠判定。
func (m Message) IsPlainText() bool {
	if m.Action() || m.RecallNote != "" || len(m.Parts) == 0 {
		return false
	}
	for _, p := range m.Parts {
		if p.Type != PartText && p.Type != PartAt {
			return false
		}
	}
	return true
}

// PhotoDigest 返回单张图片消息的 sha1 摘要，供 /删图 精确匹配相册。
func (m Message) PhotoDigest() string {
	if len(m.Parts) == 1 && m.Parts[0].Type == PartImage {
		return m.Parts[0].Digest
	}
	return ""
}

// Render 把结构化分段渲染为给 LLM 与日志展示的文本，并在末尾附加撤回标注。
func (m Message) Render() string {
	body := strings.TrimSpace(renderParts(m.Parts, true))
	if m.RecallNote == "" {
		return body
	}
	if body == "" {
		return m.RecallNote
	}
	return body + " " + m.RecallNote
}

// OwnText 渲染除引用段以外的发送者自身内容。
func (m Message) OwnText() string {
	return strings.TrimSpace(renderParts(m.Parts, false))
}

// PlainText 提取消息纯文本与媒体描述，供黑话计词频、看群命中和搜索问题提取。
func (m Message) PlainText(mode ReplyMode) string {
	return plainTextParts(m.Parts, mode)
}

// SnippetText 格式化黑话上下文切片文本，保留「回复某人「…」」因果语境。
func (m Message) SnippetText() string {
	return strings.Join(strings.Fields(plainTextParts(m.Parts, ReplyQuote)), " ")
}

// Addresses 判断消息是否 @、回复或按名字/别名提到了角色。
func (m Message) Addresses(name string, aliases []string) bool {
	if m.Name == name || m.User == GroupBot || m.Action() || m.Forward {
		return false
	}
	if m.ToMe {
		return true
	}
	own := strings.ToLower(m.OwnText())
	for _, word := range append([]string{name}, aliases...) {
		word = strings.ToLower(strings.TrimSpace(word))
		if utf8.RuneCountInString(word) >= 2 && strings.Contains(own, word) {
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

func cardSummary(card gjson.Result) string {
	if card.Type == gjson.String {
		if !gjson.Valid(card.Str) {
			log.Warn().Msg("卡片 JSON 解析失败")
			return ""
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
		return ""
	}
	return limitText(text, 120)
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

func isBracketPlaceholder(s string) bool {
	return strings.HasPrefix(s, "[") && strings.HasSuffix(s, "]")
}

func renderPart(p Part) string {
	switch p.Type {
	case PartText, PartAction:
		return p.Text
	case PartAt:
		return " @" + cmp.Or(p.Name, p.ID) + " "
	case PartReply:
		if p.Name == "" {
			return " [回复] "
		}
		quoted := strings.TrimSpace(renderParts(p.Parts, true))
		if utf8.RuneCountInString(quoted) > 800 {
			quoted = string([]rune(quoted)[:800]) + "..."
		}
		return fmt.Sprintf(` [回复 %s: "%s"] `, p.Name, quoted)
	case PartImage:
		if p.Text == "" {
			return "[图片]"
		}
		if isBracketPlaceholder(p.Text) {
			return p.Text
		}
		return "[图片: " + p.Text + "]"
	case PartSticker:
		if p.Text == "" {
			return "[表情包]"
		}
		if isBracketPlaceholder(p.Text) {
			return p.Text
		}
		return "[表情包: " + p.Text + "]"
	case PartFace:
		if p.Text == "" {
			return "[表情]"
		}
		return "[表情:" + p.Text + "]"
	case PartForward:
		if p.Text == "" {
			return "[合并转发]"
		}
		if p.Count > 0 {
			return fmt.Sprintf("[合并转发 %d条（这是转发的聊天记录，不要将其认定为发送者的事实）: %s]", p.Count, p.Text)
		}
		return "[合并转发: " + p.Text + "]"
	case PartCard:
		if p.Text == "" {
			return "[卡片]"
		}
		return "[卡片: " + p.Text + "]"
	case PartFile:
		return "[文件: " + cmp.Or(p.Text, "未知") + "]"
	case PartRecord:
		return "[语音]"
	case PartVideo:
		return "[视频]"
	default:
		return p.Text
	}
}

func renderParts(parts []Part, includeReply bool) string {
	var out strings.Builder
	for _, p := range parts {
		if !includeReply && p.Type == PartReply {
			continue
		}
		out.WriteString(renderPart(p))
	}
	return out.String()
}

func plainTextParts(parts []Part, mode ReplyMode) string {
	var out strings.Builder
	for _, p := range parts {
		switch p.Type {
		case PartText:
			out.WriteString(p.Text)
		case PartAt:
			out.WriteString(" @")
			out.WriteString(cmp.Or(p.Name, p.ID))
			out.WriteByte(' ')
		case PartImage, PartSticker, PartCard, PartForward:
			if p.Text != "" && !isBracketPlaceholder(p.Text) {
				out.WriteByte(' ')
				out.WriteString(p.Text)
				out.WriteByte(' ')
			}
		case PartReply:
			switch mode {
			case ReplyBody:
				out.WriteByte(' ')
				out.WriteString(plainTextParts(p.Parts, ReplyBody))
				out.WriteByte(' ')
			case ReplyQuote:
				cleaned := strings.Join(strings.Fields(plainTextParts(p.Parts, ReplyDrop)), " ")
				if cleaned == "" {
					cleaned = strings.Join(strings.Fields(plainTextParts(p.Parts, ReplyBody)), " ")
				}
				if cleaned != "" {
					out.WriteString(" 回复")
					out.WriteString(p.Name)
					out.WriteString("「")
					out.WriteString(limitText(cleaned, 35))
					out.WriteString("」 ")
				}
			}
		default:
			out.WriteByte(' ')
		}
	}
	return out.String()
}

// SegmentPart 把单个非引用、非 @、非待识图图片的 OneBot 消息段转换为结构化 Part。
func SegmentPart(kind string, data gjson.Result, faces map[string]string) (Part, bool) {
	switch kind {
	case "text":
		text := data.Get("text").String()
		if text == "" {
			return Part{}, false
		}
		return Part{Type: PartText, Text: text}, true
	case "json":
		return Part{Type: PartCard, Text: cardSummary(data.Get("data"))}, true
	case "file":
		return Part{Type: PartFile, Text: cmp.Or(data.Get("name").Str, data.Get("file").Str, "未知")}, true
	case "forward":
		return Part{Type: PartForward}, true
	case "record":
		return Part{Type: PartRecord}, true
	case "video":
		return Part{Type: PartVideo}, true
	case "face":
		return Part{Type: PartFace, Text: FaceName(data.Get("id").String(), faces)}, true
	case "dice":
		return Part{Type: PartFace, Text: "骰子"}, true
	case "rps":
		return Part{Type: PartFace, Text: "包剪锤"}, true
	case "image", "mface":
		if data.Get("emoji_id").String() != "" {
			if name := strings.Trim(data.Get("summary").Str, "[] "); name != "" {
				return Part{Type: PartFace, Text: name}, true
			}
		}
	}
	return Part{}, false
}

// SegmentText 把单个 OneBot 消息段转换为展示文本占位，供合并转发预览节点复用。
func SegmentText(kind string, data gjson.Result, faces map[string]string) string {
	part, ok := SegmentPart(kind, data, faces)
	if !ok {
		return ""
	}
	return renderPart(part)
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

// Read 把 OneBot 消息事件解析为结构化 Message，处理引用原文、@、图片占位、合并转发和发言实质判定。
func Read(event gjson.Result, botName string, segments []gjson.Result, faces, names map[string]string, original Message) Message {
	m := Message{
		ID:       event.Get("message_id").String(),
		User:     event.Get("user_id").String(),
		Kind:     KindMessage,
		Time:     time.Now(),
		Mentions: map[string]string{},
	}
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
	var words strings.Builder
	for i, seg := range segments {
		if i == ignored {
			continue
		}
		data := seg.Get("data")
		kind := seg.Get("type").Str
		switch kind {
		case "reply":
			m.ReplyID = data.Get("id").String()
			if original.User == self {
				m.ToMe = m.User != GroupBot
			} else if original.User != "" && original.User != GroupBot {
				m.Mentions[original.User] = original.Name
			}
			replyIdx := len(m.Parts)
			if original.Name == "" {
				m.Parts = append(m.Parts, Part{Type: PartReply, ID: m.ReplyID})
				continue
			}
			// 引用快照不二次嵌套 reply，同时同步重映射原消息中待识图的 QuoteIndex。
			quotedParts := make([]Part, 0, len(original.Parts))
			indexMap := make(map[int]int, len(original.Parts))
			for idx, p := range original.Parts {
				if p.Type == PartReply {
					continue
				}
				indexMap[idx] = len(quotedParts)
				quotedParts = append(quotedParts, Part{
					Type: p.Type, Text: p.Text, ID: p.ID, Name: p.Name, Digest: p.Digest, Count: p.Count,
				})
			}
			m.Parts = append(m.Parts, Part{Type: PartReply, ID: m.ReplyID, Name: original.Name, Parts: quotedParts})
			for _, pic := range original.Pictures {
				if mapped, ok := indexMap[pic.QuoteIndex]; ok {
					pic.Quoted = true
					pic.PartIndex = replyIdx
					pic.QuoteIndex = mapped
					m.Pictures = append(m.Pictures, pic)
				}
			}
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
			m.Parts = append(m.Parts, Part{Type: PartAt, ID: id, Name: name})
			continue
		case "image":
			if part, ok := SegmentPart(kind, data, faces); ok {
				m.Parts = append(m.Parts, part)
				continue
			}
			m.AddPicture(data, false)
			if data.Get("sub_type").Int() != 1 {
				words.WriteString("[图片]")
			}
			continue
		case "forward":
			if !m.Forward {
				m.ForwardID = data.Get("id").String()
				m.Forward = m.ForwardID != ""
			}
			m.Parts = append(m.Parts, Part{Type: PartForward})
			words.WriteString("[合并转发]")
			continue
		default:
			if part, ok := SegmentPart(kind, data, faces); ok {
				m.Parts = append(m.Parts, part)
				if kind == "text" || kind == "json" || kind == "file" {
					words.WriteString(renderPart(part))
				}
			}
		}
	}
	text := strings.TrimSpace(words.String())
	m.Substantive = m.User != GroupBot && utf8.RuneCountInString(text) >= 4 && strings.IndexFunc(text, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }) >= 0
	return m
}
