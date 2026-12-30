package nyaturingtest

import (
	"cmp"
	"context"
	"database/sql"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"
	zero "github.com/wdvxdr1123/ZeroBot"
	"github.com/wdvxdr1123/ZeroBot/message"
	"golang.org/x/text/cases"
	"golang.org/x/text/unicode/norm"

	"autochat/plugins/nyaturingtest/cards"
	"autochat/plugins/nyaturingtest/chat"
	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/persona"
	"autochat/plugins/nyaturingtest/storage"
)

// 在首个文本段上取最长命令前缀，只有前缀之后的段属于参数。
func parseCommand(e *zero.Event) (cmd, rest, reply, target string) {
	parts := e.Message
	self := strconv.FormatInt(e.SelfID, 10)
	addressed := false
	for len(parts) > 0 {
		seg := parts[0]
		if seg.Type == "reply" && reply == "" {
			reply = seg.Data["id"]
			parts = parts[1:]
			// QQ 在引用段后自动附带原作者的 @。
			if len(parts) > 0 && parts[0].Type == "at" {
				parts = parts[1:]
			}
			continue
		}
		if seg.Type == "at" && seg.Data["qq"] == self {
			addressed = true
		} else if seg.Type != "text" || strings.TrimSpace(seg.Data["text"]) != "" {
			break
		}
		parts = parts[1:]
	}
	if len(parts) == 0 || parts[0].Type != "text" {
		return
	}
	first := strings.TrimLeftFunc(parts[0].Data["text"], unicode.IsSpace)
	prefix := ""
	for key, name := range commands {
		if len(key) > len(prefix) && strings.HasPrefix(first, key) {
			prefix, cmd = key, name
		}
	}
	if cmd == "" {
		return
	}
	args := parts[1:]
	rest = strings.TrimSpace(first[len(prefix):] + args.ExtractPlainText())
	for i, arg := range args {
		if arg.Type == "reply" && reply == "" {
			reply = arg.Data["id"]
		}
		if cmd != "memory" || arg.Type != "at" || target != "" {
			continue
		}
		id := arg.Data["qq"]
		trailing := i == len(args)-1 || i == len(args)-2 && args[i+1].Type == "text" && strings.TrimSpace(args[i+1].Data["text"]) == ""
		if id == self && !addressed && trailing {
			continue
		}
		target = id
	}
	return
}

func (p *Plugin) deleteStickers(self int64, group, id string) string {
	original, err := p.Action(p.ctx, self, "get_msg", map[string]any{"message_id": id})
	if err != nil {
		p.Store.Warningf("%v", err)
		return "获取原消息失败"
	}
	if source := original.Get("group_id").String(); source != "" && source != group {
		return "获取原消息失败"
	}
	var removed, blocked, failed, dbFailed int
	for _, seg := range messages.Segments(original) {
		if seg.Get("type").Str != "image" {
			continue
		}
		pic, _, err := p.Images.ReadPicture(p.ctx, seg.Get("data.url").Str, seg.Get("data.file_unique").String())
		if err != nil {
			p.Store.Warningf("%v", err)
			failed++
			continue
		}
		existed, err := p.Images.Block(pic.Digest)
		if err != nil {
			p.Store.Warningf("%v", err)
			dbFailed++
			continue
		}
		if existed {
			removed++
		} else {
			blocked++
		}
	}
	var parts []string
	for _, item := range []struct {
		label string
		count int
	}{
		{"已从库里删掉并拉黑", removed}, {"库里没有、已拉黑", blocked}, {"下载失败", failed}, {"删除失败", dbFailed},
	} {
		if item.count > 0 {
			parts = append(parts, fmt.Sprintf("%s %d 张", item.label, item.count))
		}
	}
	if len(parts) == 0 {
		return "用法：回复一条带图的消息，发 stickerdel"
	}
	return strings.Join(parts, "，")
}

func (p *Plugin) deletePhoto(group, id string) string {
	p.mu.RLock()
	s := p.sessions[group]
	p.mu.RUnlock()
	var msg messages.Message
	var found bool
	if s != nil {
		msg, found = s.RecentMessage(id)
	}
	if !found {
		var err error
		msg, _, err = storage.Original(p.DB, group, id)
		if err != nil {
			p.Store.Warningf("%v", err)
			return "未能删除图片"
		}
	}
	removed, err := p.Images.DeletePhoto(group, msg.PhotoDigest())
	if err != nil {
		p.Store.Warningf("%v", err)
		return "未能删除图片"
	}
	if removed {
		return "已从相册删掉"
	}
	return "相册里没有这张"
}

func (p *Plugin) handle(ctx *zero.Ctx) {
	e := ctx.Event
	p.mu.RLock()
	if p.ctx.Err() != nil {
		p.mu.RUnlock()
		return
	}
	p.handlers.Add(1)
	p.mu.RUnlock()
	defer p.handlers.Done()
	group := strconv.FormatInt(e.GroupID, 10)
	var cmd, rest, id, target string
	if e.PostType == "message" {
		cmd, rest, id, target = parseCommand(e)
		if e.MessageType == "group" && cmd == "memory" {
			p.query(ctx, group, target)
			return
		}
	}
	if cmd != "" && zero.SuperUserPermission(ctx) {
		if group != "0" && (cmd == "stickerdel" || cmd == "photodel") {
			if id == "" {
				if cmd == "photodel" {
					ctx.Send("用法：回复她发的照片，发 photodel")
				} else {
					ctx.Send("用法：回复一条带图的消息，发 stickerdel")
				}
				return
			}
			if cmd == "stickerdel" {
				ctx.Send(p.deleteStickers(e.SelfID, group, id))
			} else {
				ctx.Send(p.deletePhoto(group, id))
			}
			return
		}
		if group != "0" && cmd == "token统计" {
			views, err := p.tokens(group)
			if err != nil {
				p.Store.Warningf("统计读取失败: %v", err)
				ctx.Send("统计读取失败")
				return
			}
			sections, fallback := cards.TokenStats(views)
			p.card(ctx, "token_stats", map[string]string{"sections": sections, "date": time.Now().Format("统计至 1 月 2 日 15:04")}, fallback)
			return
		}
		if group == "0" && slices.Contains([]string{"status", "persona", "group_notes", "reset", "presets", "set_preset"}, cmd) {
			group, rest, _ = strings.Cut(rest, " ")
			if group == "" {
				ctx.Send("请提供<群号>")
				return
			}
			id, err := strconv.ParseInt(group, 10, 64)
			if err != nil {
				p.Store.Warningf("%v", err)
				ctx.Send("群号必须是数字")
				return
			}
			group = strconv.FormatInt(id, 10)
			rest = strings.TrimSpace(rest)
		}
		if cmd == "backup_data" {
			ctx.Send("开始手动备份 NyaTuringTest 数据，请稍候...")
			if err := storage.Backup(p.DB, p.Settings.DataDir); err != nil {
				log.Error().Err(err).Msg("手动备份失败")
				p.Store.Diagnostic("ERROR", err.Error())
				ctx.Send("备份失败，请检查日志和数据目录。")
			} else {
				ctx.Send("备份完成！")
			}
			return
		}
		if cmd == "status" || cmd == "persona" || cmd == "group_notes" {
			p.showGroup(ctx, group, cmd)
			return
		}
		response, err := p.command(ctx, group, cmd, rest)
		if err != nil {
			log.Error().Err(err).Msg("执行管理命令失败")
			p.Store.Diagnostic("ERROR", err.Error())
			response = "操作失败，请检查日志。"
		}
		if response != "" {
			ctx.Send(message.Message{message.Text(response)})
			return
		}
	}
	p.mu.RLock()
	s := p.sessions[group]
	stopped := p.ctx.Err() != nil
	p.mu.RUnlock()
	if s == nil || stopped {
		return
	}
	raw := e.RawEvent
	var m messages.Message
	if e.PostType == "notice" {
		user := raw.Get("user_id").String()
		m = messages.Message{User: user, Name: user, Kind: messages.KindNotice, Time: time.Now()}
		if e.UserID == e.SelfID {
			m.Name = s.Role.Name
		}
		switch e.NoticeType {
		case "group_msg_emoji_like":
			if raw.Get("sub_type").Str != "add" || !raw.Get("likes.0").Exists() {
				return
			}
			if e.UserID != e.SelfID {
				m.Name = cmp.Or(s.MemberName(e.SelfID, user, false), user)
			}
			m.Kind = messages.KindReaction
			m.ReactionID = raw.Get("message_id").String()
			if err := s.Reaction(e.SelfID, m, raw.Get("likes.0.emoji_id").String(), max(1, raw.Get("likes.0.count").Int())); err != nil {
				p.Store.Warningf("%v", err)
			}
			return
		case "group_recall":
			op := raw.Get("operator_id").String()
			note := "[该消息已被本人撤回]"
			if op != user {
				who := cmp.Or(s.MemberName(e.SelfID, op, true), "管理员")
				note = "[该消息已被 " + who + " 撤回]"
			}
			if err := s.Recall(raw.Get("message_id").String(), note); err != nil {
				p.Store.Warningf("%v", err)
			}
			return
		case "notify":
			if raw.Get("sub_type").Str != "poke" {
				return
			}
			m.Kind = messages.KindPoke
			if e.UserID != e.SelfID {
				m.Name = cmp.Or(s.MemberName(e.SelfID, user, false), user)
			}
			target := raw.Get("target_id").String()
			name := cmp.Or(s.MemberName(e.SelfID, target, false), target)
			m.ToMe = raw.Get("target_id").Int() == e.SelfID
			if !m.ToMe {
				m.Mentions = map[string]string{target: name}
			}
			m.Parts = messages.ActionParts("[戳一戳: " + cmp.Or(raw.Get("action").Str, "戳了戳") + " " + name + raw.Get("suffix").Str + "]")
		case "group_ban", "group_increase", "group_decrease":
			op, sub := raw.Get("operator_id").String(), raw.Get("sub_type").Str
			name := func(id string) string { return cmp.Or(s.MemberName(e.SelfID, id, true), id) }
			if e.NoticeType != "group_ban" {
				s.InvalidateGroupInfo()
			}
			var note string
			switch e.NoticeType {
			case "group_increase":
				if e.UserID == e.SelfID {
					return
				}
				note = "[加入了群聊]"
				if sub == "invite" && op != "0" && op != user {
					m.Mentions = map[string]string{op: name(op)}
					note = "[被 " + m.Mentions[op] + " 邀请进群]"
				}
			case "group_decrease":
				if sub == "kick_me" {
					p.disableGroup(group, "收到被移出群聊通知")
					return
				}
				note = "[退群了]"
				if sub == "kick" {
					m.User = op
					m.Mentions = map[string]string{user: name(user)}
					target := m.Mentions[user]
					if e.UserID == e.SelfID {
						target = "你"
					}
					note = "[把 " + target + " 移出了群聊]"
				}
			case "group_ban":
				m.User = op
				seconds := raw.Get("duration").Int()
				if e.UserID == e.SelfID || e.UserID == 0 {
					s.SetMute(sub, e.UserID == 0, seconds)
				}
				if user == "0" {
					note = "[关闭了全员禁言]"
					if sub == "ban" {
						note = "[开启了全员禁言]"
					}
					break
				}
				target := "你"
				if e.UserID != e.SelfID {
					target = name(user)
					m.Mentions = map[string]string{user: target}
				}
				note = "[解除了 " + target + " 的禁言]"
				if sub == "ban" {
					note = fmt.Sprintf("[禁言了 %s %s]", target, banDuration(seconds))
				}
			}
			m.Parts = messages.ActionParts(note)
			m.Name = name(m.User)
		default:
			return
		}
		if m.Kind != messages.KindPoke || e.UserID == e.SelfID {
			if err := s.RecordAction(m); err != nil {
				p.Store.Warningf("%v", err)
			}
			return
		}
	} else {
		if e.MessageType != "group" {
			return
		}
		if e.PostType == "message_sent" && s.HasSent(raw.Get("message_id").String()) {
			return
		}
		if s.Context().Err() != nil {
			return
		}
		m = s.ReadMessage(e.SelfID, raw)
	}
	if m.Render() != "" {
		if err := s.Enqueue(m, e.SelfID); err != nil && !errors.Is(err, context.Canceled) {
			p.Store.Warningf("%v", err)
		}
	}
}

func banDuration(seconds int64) string {
	minutes := max(1, seconds/60)
	if minutes < 60 {
		return fmt.Sprintf("%d 分钟", minutes)
	}
	if minutes < 1440 {
		return fmt.Sprintf("%d 小时", minutes/60)
	}
	return fmt.Sprintf("%d 天", minutes/1440)
}

func (p *Plugin) card(ctx *zero.Ctx, page string, fields map[string]string, fallback string) {
	image, err := cards.Render(p.ctx, p.Settings.BrowserPath, page, fields)
	if err != nil {
		p.Store.Warningf("卡片 %s 渲染失败: %v", page, err)
		ctx.Send(message.Message{message.Text(fallback)})
		return
	}
	ctx.Send(message.Message{message.ImageBytes(image)})
}

func (p *Plugin) query(ctx *zero.Ctx, group, target string) {
	p.mu.RLock()
	s := p.sessions[group]
	p.mu.RUnlock()
	if s == nil {
		ctx.Send("本群尚未启用 AI 功能。")
		return
	}
	if s.Role.Name == "" {
		ctx.Send("本群还没设人设，先 set_preset 吧。")
		return
	}
	user := strconv.FormatInt(ctx.Event.UserID, 10)
	target = cmp.Or(target, user)
	name := cmp.Or(s.MemberName(ctx.Event.SelfID, target, false), target)
	if wait := s.QuerySlot(user); wait > 0 {
		ctx.Send(fmt.Sprintf("记忆回溯正在冷却，请约 %d 秒后再试。", max(1, int(wait.Seconds()+.5))))
		return
	}
	ctx.Send("正在回溯记忆深处...")

	page, err := s.Impression(target, name)
	if err != nil {
		p.Store.Warningf("%v", err)
		ctx.Send("大脑处理过载，记忆读取失败，请稍后再试。")
		return
	}
	if page == nil {
		if target == user {
			ctx.Send("我对你还没有形成具体的印象呢，多和我聊聊天吧！")
		} else {
			ctx.Send("我的记忆中暂时没有关于 " + name + " 的印象。")
		}
		return
	}
	avatarCtx, cancel := context.WithTimeout(p.ctx, 5*time.Second)
	defer cancel()
	avatar, err := p.Images.Fetch(avatarCtx, "https://q1.qlogo.cn/g?b=qq&nk="+target+"&s=640")
	if err != nil {
		p.Store.Warningf("印象卡片头像获取失败: %v", err)
	}
	p.card(ctx, "impression", page.Fields(time.Now(), avatar), page.Fallback())
}

func (p *Plugin) showGroup(ctx *zero.Ctx, group, cmd string) {
	p.mu.RLock()
	s := p.sessions[group]
	p.mu.RUnlock()
	if s == nil {
		ctx.Send(disabledGroup)
		return
	}
	state := s.Snapshot()
	var info gjson.Result
	if gid, err := strconv.ParseInt(group, 10, 64); err != nil {
		p.Store.Warningf("获取群名失败: %v", err)
	} else if info, err = p.Action(p.ctx, ctx.Event.SelfID, "get_group_info", map[string]any{"group_id": gid}); err != nil {
		p.Store.Warningf("获取群名失败: %v", err)
	}
	name := cmp.Or(info.Get("group_name").Str, "群 "+group)
	if cmd == "group_notes" {
		var rawNotes, date string
		err := p.DB.QueryRow(`SELECT group_notes,coalesce(notes_summarized_until,'') FROM nyabot_sessions WHERE id=?`, group).Scan(&rawNotes, &date)
		if err != nil {
			p.Store.Warningf("%v", err)
			ctx.Send("读取群志失败")
			return
		}
		notes, err := storage.ParseGroupNotes(rawNotes)
		if err != nil {
			p.Store.Warningf("解析群志失败: %v", err)
			ctx.Send("读取群志失败")
			return
		}
		if notes.Empty() {
			ctx.Send("本群还没有群志（每天 03:30 整理）")
			return
		}
		updated, err := storage.ParseTime(date)
		if err != nil {
			p.Store.Warningf("群志整理时间无效: %v", err)
		}
		fields, err := cards.Notes(name, notes, updated)
		fallback := "群志：\n" + notes.Render()
		if err != nil {
			p.Store.Warningf("群志渲染失败: %v", err)
			ctx.Send(message.Message{message.Text(fallback)})
			return
		}
		p.card(ctx, "notes", fields, fallback)
		return
	}
	status, err := persona.Load(p.DB, state.Preset)
	if err != nil {
		p.Store.Warningf("%v", err)
		ctx.Send("读取人设状态失败")
		return
	}
	if cmd == "status" {
		view := s.Overview()
		groupView := cards.GroupView{Name: name, Summary: view.Summary, Mood: chat.Mood(state, true), Unread: view.Unread}
		look := "本次启动还没看过群"
		if view.LastLookMs != nil {
			groupView.Look = time.UnixMilli(*view.LastLookMs)
			look = "上次看群 " + groupView.Look.Format("15:04")
		}
		groupState := fmt.Sprintf("未读 %d 条，%s；%s", groupView.Unread, look, groupView.Mood)
		var muted string
		if view.MutedUntilMs != nil {
			groupView.Muted = time.UnixMilli(*view.MutedUntilMs)
			muted = "，禁言到 " + groupView.Muted.Format("01-02 15:04")
		}
		summary := "\n摘要：" + cmp.Or(view.Summary, "无")

		calls := p.Timeline.CallCount(view.Preset)
		fallback := "\n人设：" + cmp.Or(view.Preset, "未设（不说话）") + muted + "\n" +
			status.StatusText(calls) + "\n本群：" + groupState + summary
		if s.Role.Name == "" {
			ctx.Send(message.Message{message.Text(fallback)})
			return
		}
		fields := cards.Status(s.Role.Name, groupView, status.Today(), status.Until, calls, status.Plan, time.Now())
		var digest string
		err := p.DB.QueryRow(`SELECT digest FROM nyabot_photos WHERE preset=? ORDER BY kind='selfie' DESC,created_at DESC LIMIT 1`, view.Preset).Scan(&digest)
		if err == nil {
			if err := cards.Wallpaper(filepath.Join(p.Settings.DataDir, "photos", digest+".jpg"), fields); err != nil {
				p.Store.Warningf("读取壁纸失败: %v", err)
			}
		} else if err != sql.ErrNoRows {
			p.Store.Warningf("读取壁纸失败: %v", err)
		}
		p.card(ctx, "status", fields, fallback)
		return
	}
	if s.Role.Name == "" {
		ctx.Send("本群还没设人设（或预设文件不在），先 set_preset")
		return
	}
	rows, err := p.DB.Query(`SELECT cast(date AS text),scope,changes FROM nyabot_persona_history
		WHERE ((scope='life' AND preset=?) OR (scope='group' AND session_id=? AND preset=?)) AND changes NOT IN ('','无')
		ORDER BY date DESC,id DESC`, state.Preset, group, state.Preset)
	if err != nil {
		p.Store.Warningf("%v", err)
		ctx.Send("读取人设改动失败")
		return
	}
	defer rows.Close()
	var history []cards.Change
	for rows.Next() {
		var dayText, scope, changes string
		if err := rows.Scan(&dayText, &scope, &changes); err != nil {
			p.Store.Warningf("%v", err)
			ctx.Send("读取人设改动失败")
			return
		}
		day, err := time.Parse(time.DateOnly, dayText)
		if err != nil {
			p.Store.Warningf("人设历史日期无效: %v", err)
			continue
		}
		history = append(history, cards.Change{Day: day, Scope: scope, Text: changes})
	}
	if err := rows.Err(); err != nil {
		p.Store.Warningf("%v", err)
		ctx.Send("读取人设改动失败")
		return
	}
	fields, fallback, err := cards.Persona(s.Role.Name, s.Role.AsOf, state.Life, state.LifeSeed, state.Layer, name, history, status.DiaryEntries(), time.Now())
	fallback = fmt.Sprintf("人设：%s（%s）\n\n%s", state.Preset, s.Role.Name, fallback)
	if err != nil {
		p.Store.Warningf("人设卡渲染失败: %v", err)
		ctx.Send(message.Message{message.Text(fallback)})
		return
	}
	p.card(ctx, "persona", fields, fallback)
}

func modelKey(name string) string {
	name = strings.TrimSpace(norm.NFKC.String(name))
	return cases.Fold().String(name[strings.LastIndexByte(name, '/')+1:])
}

func (p *Plugin) modelNames() map[string]string {
	models := map[string]string{}
	for _, name := range []string{p.Settings.Chat.Model, p.Settings.Feedback.Model, p.Settings.Background.Model} {
		models[modelKey(name)] = name
	}
	return models
}

func (p *Plugin) tokens(group string) (map[string][]cards.Usage, error) {
	models := p.modelNames()
	now := time.Now()
	result := map[string][]cards.Usage{}
	for _, view := range []struct{ title, id, since string }{
		{"今日本群", group, now.Format(time.DateOnly)},
		{"今日全部", "", now.Format(time.DateOnly)},
		{"近七日本群", group, now.AddDate(0, 0, -6).Format(time.DateOnly)},
		{"近七日全部", "", now.AddDate(0, 0, -6).Format(time.DateOnly)},
		{"累计全部", "", ""},
	} {
		rows, err := p.DB.Query(`SELECT model_name,sum(prompt_tokens),sum(completion_tokens),sum(reasoning_tokens)
			FROM nyabot_daily_token_usage WHERE day>=? AND (?='' OR session_id=?) GROUP BY model_name ORDER BY min(id)`, view.since, view.id, view.id)
		if err != nil {
			return nil, err
		}
		indices := map[string]int{}
		for rows.Next() {
			var model string
			var input, output, reasoning int64
			if err := rows.Scan(&model, &input, &output, &reasoning); err != nil {
				rows.Close()
				return nil, err
			}
			name, ok := models[modelKey(model)]
			if !ok {
				continue
			}
			index, exists := indices[name]
			if !exists {
				index = len(result[view.title])
				indices[name] = index
				result[view.title] = append(result[view.title], cards.Usage{Model: name})
			}
			usage := &result[view.title][index]
			usage.Input += input
			usage.Output += output
			usage.Reasoning += reasoning
		}
		err = rows.Err()
		rows.Close()
		if err != nil {
			return nil, err
		}
	}
	return result, nil
}

var commands = map[string]string{
	"help": "help", "list_groups": "list_groups", "backup_data": "backup_data", "status": "status",
	"presets": "presets", "set_preset": "set_preset", "persona": "persona", "group_notes": "group_notes", "reset": "reset",
	"memory": "memory", "查询记忆": "memory", "stickerdel": "stickerdel", "photodel": "photodel",
	"autochat": "autochat", "token统计": "token统计", "autochat token统计": "token统计",
	"帮助": "help", "群组列表": "list_groups", "备份数据": "backup_data", "状态": "status",
	"preset": "presets", "set_presets": "set_preset", "人设": "persona", "群志": "group_notes",
	"查看群志": "group_notes", "重置": "reset",
}

const disabledGroup = "本群 Autochat 未启用，请先使用 autochat enable"

func helpText(private bool) string {
	commands := []struct{ usage, description, privateUsage string }{
		{"autochat <enable/disable>", "在本群启用或禁用 Autochat", ""},
		{"status", "查看她现在在做什么、今天最近几段和本群状态", "status <群号>"},
		{"presets", "查看可用预设", "presets <群号>"},
		{"set_preset <文件名>", "加载预设", "set_preset <群号> <文件名>"},
		{"persona", "查看人生线、本群的她和最近的改动", "persona <群号>"},
		{"group_notes", "查看本群群志原文", "group_notes <群号>"},
		{"reset confirm", "先备份再完全重置本群", "reset <群号> confirm"},
		{"token统计", "查看当前 chat / feedback / background 模型的 Token 用量", ""},
		{"stickerdel", "回复一张图：从表情包库删掉并拉黑，以后只描述不收", ""},
		{"photodel", "回复她发的照片：从相册删掉，各群都翻不到了", ""},
		{"backup_data", "手动触发数据备份", "backup_data"},
		{"help", "显示帮助", "help"},
	}
	title := "可用命令:"
	if private {
		title = "可用命令(私聊需加群号):"
	}
	lines := []string{title}
	for _, item := range commands {
		usage := item.usage
		if private {
			usage = cmp.Or(item.privateUsage, usage)
		} else if usage == "help" {
			continue
		}
		lines = append(lines, "- "+usage+" - "+item.description)
	}
	return strings.Join(lines, "\n")
}

func presetList(presets map[string]config.Preset) string {
	var entries []string
	for name, role := range presets {
		if role.Hidden {
			continue
		}
		seed, _, _ := strings.Cut(role.Seed, "。")
		entries = append(entries, fmt.Sprintf("- %s: %s %s\n", name, role.Name, seed))
	}
	slices.Sort(entries)
	return "可选的预设:\n" + strings.Join(entries, "")
}

func (p *Plugin) command(ctx *zero.Ctx, group, cmd, rest string) (string, error) {
	if p.ctx.Err() != nil {
		return "", p.ctx.Err()
	}
	action, arg := cmd, rest
	switch cmd {
	case "help":
		return helpText(group == "0"), nil
	case "list_groups":
		if group != "0" {
			return "", nil
		}
		p.mu.RLock()
		groups := make([]string, 0, len(p.sessions))
		for id := range p.sessions {
			groups = append(groups, id)
		}
		p.mu.RUnlock()
		if len(groups) == 0 {
			return "没有启用的群组", nil
		}
		slices.Sort(groups)
		return "启用的群组:\n- " + strings.Join(groups, "\n- ") + "\n", nil
	case "autochat":
		if group == "0" {
			return "", nil
		}
		sub, preset := rest, ""
		if i := strings.IndexFunc(sub, unicode.IsSpace); i >= 0 {
			sub, preset = sub[:i], strings.TrimSpace(sub[i:])
		}
		sub = strings.ToLower(sub)
		if sub != "enable" && sub != "disable" {
			return "指令格式错误。请使用: autochat enable [预设] 或 autochat disable", nil
		}
		action, arg = sub, preset
	case "presets":
		p.mu.RLock()
		enabled := p.sessions[group] != nil
		p.mu.RUnlock()
		if !enabled {
			return disabledGroup, nil
		}
		return presetList(config.Presets()) + "使用方法: set_preset <预设名称>\n", nil
	case "set_preset":
		if arg == "" {
			return "请提供<预设文件名>", nil
		}
	case "reset":
		if !strings.EqualFold(arg, "confirm") {
			return "危险操作：将清空本群会话、记忆和画像。确认执行请发送：reset confirm", nil
		}
	default:
		return "", nil
	}
	p.adminMu.Lock()
	defer p.adminMu.Unlock()
	if p.ctx.Err() != nil {
		return "", p.ctx.Err()
	}
	p.mu.RLock()
	s := p.sessions[group]
	p.mu.RUnlock()
	if action != "enable" && s == nil {
		if action == "disable" {
			return "本群 Autochat 未启用", nil
		}
		return disabledGroup, nil
	}
	switch action {
	case "disable":
		if err := p.disableLocked(group, s); err != nil {
			return "", err
		}
		return "Autochat 已在本群禁用", nil
	case "reset":
		ctx.Send("即将重置，会先执行一次数据备份...")
		if err := storage.Backup(p.DB, p.Settings.DataDir); err != nil {
			log.Error().Err(err).Msg("重置前备份失败")
			p.Store.Diagnostic("ERROR", err.Error())
			return "备份失败，已中止重置；会话、记忆和画像均未清除。", nil
		}
		if p.ctx.Err() != nil {
			return "", p.ctx.Err()
		}
		next, err := p.Reconfigure(p.ctx, group, "", s, true)
		if next != nil {
			p.mu.Lock()
			p.sessions[group] = next
			p.mu.Unlock()
		}
		return "已重置会话", err
	case "enable":
		if s != nil {
			if arg != "" {
				return "本群 Autochat 已处于启用状态\n换人设请用 set_preset <文件名>", nil
			}
			return "本群 Autochat 已处于启用状态", nil
		}
	}
	presets := config.Presets()
	resume := action == "enable" && arg == ""
	if resume {
		err := p.DB.QueryRow(`SELECT preset FROM nyabot_sessions WHERE id=?`, group).Scan(&arg)
		if err != nil && err != sql.ErrNoRows {
			return "", err
		}
	}
	if arg == "" {
		return "第一次启用要先选人设。\n" + presetList(presets) + "用法: autochat enable <预设>", nil
	}
	requested := arg
	if _, ok := presets[arg+".json"]; !resume && !strings.HasSuffix(arg, ".json") && ok {
		arg += ".json"
	}
	if _, ok := presets[arg]; !resume && !ok {
		if action == "enable" {
			return "不存在的预设: " + arg + "\n" + presetList(presets), nil
		}
		return "不存在的预设: " + arg, nil
	}
	next, err := p.Reconfigure(p.ctx, group, arg, s, false)
	if next != nil {
		p.mu.Lock()
		p.sessions[group] = next
		p.mu.Unlock()
	}
	if err != nil {
		return "", err
	}
	if action == "set_preset" {
		return "预设已加载: " + requested, nil
	}
	return "Autochat 已在本群启用，人设：" + arg, nil
}
