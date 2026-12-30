// Package persona 管理角色的人设状态与成长：日程状态、群层与人生线整理、日记和每日动态。
package persona

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/config"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
	"autochat/plugins/nyaturingtest/webconsole"
)

// Group 是每日整理某个群层时传入的群会话上下文；Context 取消时停止该群任务。
type Group struct {
	ID      string
	Context context.Context
}

type layer struct {
	Group
	doc     storage.PersonaGroup
	until   string
	journal []storage.DatedEntry
	result  gjson.Result
}

func bullets(lines []string) string {
	if len(lines) == 0 {
		return ""
	}
	return "- " + strings.Join(lines, "\n- ")
}

type dayMessage struct {
	msgID, replyTo, minute, user, name, content string
	msg                                         messages.Message
	author                                      string
	ref                                         int
	reply                                       string
	referenced, special                         bool
}

// 保留消息内部的空格，用户输入的换行、角色标记和序号按正文显示。
var escapeMaterial = strings.NewReplacer(
	`\`, `\\`, "\r\n", "↵", "\r", "↵", "\n", "↵", "\u2028", "↵", "\u2029", "↵",
	"↵", `\↵`, "↪", `\↪`, "#", `\#`, "/", `\/`, "【", `\【`, "】", `\】`,
)

func prepareMessages(batch []dayMessage, bot string) {
	// 同一群名片可能对应多人，临时编号只在当天使用。
	names := map[string]map[string]int{}
	anonymous := map[string]int{}
	for _, m := range batch {
		if m.user == "" || m.user == messages.GroupBot || m.name == bot {
			continue
		}
		if names[m.name] == nil {
			names[m.name] = map[string]int{}
		}
		ids := names[m.name]
		if ids[m.user] == 0 {
			ids[m.user] = len(ids) + 1
		}
	}
	// 按平台 msg_id 精确定位当天前文引用，不再靠文本碰撞猜测。
	prior := map[string]int{}
	for i := range batch {
		m := &batch[i]
		switch {
		case m.user == messages.GroupBot:
			m.author, m.special = "【群里的bot】", true
		case m.name == bot:
			m.author, m.special = "【角色本人】", true
		default:
			name := m.name
			if m.user != "" {
				if name == messages.DistinctName(bot, m.user, bot) || name == messages.DistinctName("群里的bot", m.user, bot) {
					name = ""
				}
			}
			if name == m.user || name == "" {
				if anonymous[m.user] == 0 || m.user == "" {
					anonymous[m.user] = i + 1
				}
				name = fmt.Sprintf("群友·%d", anonymous[m.user])
				m.author = escapeMaterial.Replace(name)
			} else {
				m.author = escapeMaterial.Replace(name)
				if ids := names[m.name]; len(ids) > 1 && ids[m.user] > 0 {
					m.author += fmt.Sprintf("·%d", ids[m.user])
				}
			}
		}
		if m.replyTo != "" {
			if ref := prior[m.replyTo]; ref > 0 {
				own := m.msg.OwnText()
				if m.msg.RecallNote != "" {
					if own == "" {
						own = m.msg.RecallNote
					} else {
						own += " " + m.msg.RecallNote
					}
				}
				m.ref, m.reply = ref, own
				batch[ref-1].referenced = true
			}
		}
		if m.msgID != "" {
			prior[m.msgID] = i + 1
		}
	}
}

type materialLine struct {
	first, last          int
	minute, author, text string
	ref                  int
	short                string
}

func (line materialLine) render(start int) string {
	prefix := fmt.Sprintf("%s #%d", line.minute, line.first)
	if line.last > line.first {
		prefix += fmt.Sprintf("–%d", line.last)
	}
	prefix += " " + line.author
	if line.ref >= start && line.ref != 0 {
		return fmt.Sprintf("%s ↪ #%d：%s", prefix, line.ref, line.short)
	}
	return prefix + "：" + line.text
}

func (m dayMessage) plain() bool {
	return m.user != "" && !m.referenced && m.msg.IsPlainText()
}

func repeatEnd(batch []dayMessage, start int) int {
	first := batch[start]
	end := start + 1
	if first.referenced || first.user == "" || first.msg.HasReply() {
		return end
	}
	for end < len(batch) {
		m := batch[end]
		if m.minute != first.minute || m.content != first.content || m.user == "" || m.referenced {
			break
		}
		// 动作、媒体、角色和同号程序的发言不能混入群友复读。
		if (m.user != first.user || m.author != first.author) && (!first.plain() || first.special || m.special) {
			break
		}
		end++
	}
	return end
}

func materialLines(batch []dayMessage) []materialLine {
	var lines []materialLine
	for i := 0; i < len(batch); {
		m := batch[i]
		line := materialLine{
			first: i + 1, minute: m.minute, author: m.author,
			text: escapeMaterial.Replace(m.content), ref: m.ref, short: escapeMaterial.Replace(m.reply),
		}
		end := repeatEnd(batch, i)
		if end > i+1 {
			var authors []string
			for j := i; j < end; {
				next := j + 1
				for next < end && batch[next].author == batch[j].author && batch[next].user == batch[j].user {
					next++
				}
				author := batch[j].author
				if next > j+1 {
					author += fmt.Sprintf("×%d", next-j)
				}
				authors = append(authors, author)
				j = next
			}
			line.author = strings.Join(authors, "、")
			line.text += fmt.Sprintf("（共 %d 次）", end-i)
		} else if m.plain() {
			parts := []string{line.text}
			for end < len(batch) {
				next := batch[end]
				if !next.plain() || next.minute != m.minute || next.user != m.user || next.name != m.name || repeatEnd(batch, end) > end+1 {
					break
				}
				parts = append(parts, escapeMaterial.Replace(next.content))
				end++
			}
			line.text = strings.Join(parts, " / ")
		}
		line.last = end
		lines = append(lines, line)
		i = end
	}
	return lines
}

func splitMessage(m dayMessage, number, limit int) ([]string, error) {
	var parts []string
	text := escapeMaterial.Replace(m.content)
	for text != "" {
		prefix := fmt.Sprintf("%s #%d %s（续段 %d）：", m.minute, number, m.author, len(parts)+1)
		n := min(len(text), limit-len(prefix))
		if n < len(text) && n > 0 {
			for n > 0 && !utf8.RuneStart(text[n]) {
				n--
			}
			if idx := strings.LastIndex(text[:n], "↵"); idx >= 0 {
				n = idx + len("↵")
			}
			slashes := 0
			for slashes < n && text[n-1-slashes] == '\\' {
				slashes++
			}
			if slashes%2 == 1 {
				n--
			}
		}
		if n <= 0 {
			return nil, fmt.Errorf("上下文不足以容纳消息 #%d 的作者和正文", number)
		}
		parts = append(parts, prefix+text[:n])
		text = text[n:]
	}
	return parts, nil
}

// 每次换块后重新判断引用目标是否仍在本块。合并行过大时先恢复消息边界。
func chunkMessages(lines []materialLine, batch []dayMessage, limit int) ([]string, error) {
	// 同一分钟可能有大量连发，拆回单条后仍按容量装块，避免逐条调用模型。
	var expanded []materialLine
	for _, line := range lines {
		if line.first == line.last || len(line.render(1)) <= limit {
			expanded = append(expanded, line)
			continue
		}
		for n := line.first; n <= line.last; n++ {
			m := batch[n-1]
			expanded = append(expanded, materialLine{first: n, last: n, minute: m.minute, author: m.author, text: escapeMaterial.Replace(m.content)})
		}
	}
	lines = expanded
	var chunks []string
	for len(lines) > 0 {
		var block []string
		size, boundary := 0, 0
		for i, line := range lines {
			text := line.render(lines[0].first)
			if size+len(text) > limit {
				break
			}
			if i > 0 && lines[i-1].minute != line.minute {
				boundary = i
			}
			block = append(block, text)
			size += len(text) + 1
		}
		if len(block) > 0 {
			if len(block) < len(lines) && boundary > 0 && lines[len(block)-1].minute == lines[len(block)].minute {
				block = block[:boundary]
			}
			chunks = append(chunks, strings.Join(block, "\n"))
			lines = lines[len(block):]
			continue
		}
		n := lines[0].first
		parts, err := splitMessage(batch[n-1], n, limit)
		if err != nil {
			return nil, err
		}
		chunks = append(chunks, parts...)
		lines = lines[1:]
	}
	return chunks, nil
}

func (t *Timeline) validatedJSON(ctx context.Context, label string, call func() (gjson.Result, error), validate func(gjson.Result) error) (gjson.Result, error) {
	var err error
	for attempt := 0; attempt < 2; attempt++ {
		var result gjson.Result
		result, err = call()
		if err != nil {
			kind := webconsole.ErrorKind(err)
			if ctx.Err() != nil || (kind != "invalid_json" && kind != "length" && kind != "empty_content") {
				return gjson.Result{}, err
			}
		} else if err = validate(result); err == nil {
			return result, nil
		}
		if attempt == 0 {
			t.Client.Store.Warningf("%s结果无效，重试一次: %v", label, err)
		}
	}
	return gjson.Result{}, err
}

func (t *Timeline) dailyJSON(ctx context.Context, session, prompt string, validate func(gjson.Result) error) (gjson.Result, error) {
	return t.validatedJSON(ctx, "群层", func() (gjson.Result, error) {
		return t.Client.Daily(ctx, session, prompts.JsonSystemPrompt, prompt)
	}, validate)
}

const (
	// 超出此字节数时触发分块并发提取，常规群与千条级热闹群维持单次直出以保留完整语境并避免多轮归并开销。
	dailyChunkBytes       = 240_000
	dailyExtractConcLimit = 6
)

func (t *Timeline) groupEvidence(l *layer, day string, lines []materialLine, batch []dayMessage, finalLimit int) (string, error) {
	fields := map[string]string{"day": day}
	extract := prompts.Render(prompts.DailyExtract, fields)
	merge := prompts.Render(prompts.DailyMerge, fields)
	limit := min(t.Client.MaterialBytes(prompts.JsonSystemPrompt, extract), dailyChunkBytes)
	mergeLimit := min(t.Client.MaterialBytes(prompts.JsonSystemPrompt, merge), dailyChunkBytes)
	chunks, err := chunkMessages(lines, batch, limit)
	if err != nil {
		return "", err
	}
	log.Info().Int("chunks", len(chunks)).Msg("daily_material")
	fixed := extract
	previousSize := 0
	for round := 1; ; round++ {
		roundCtx, cancel := context.WithCancel(l.Context)
		notes := make([]string, len(chunks))
		errs := make([]error, len(chunks))
		slots := make(chan struct{}, dailyExtractConcLimit)
		var wg sync.WaitGroup
		for i, chunk := range chunks {
			acquired := false
			select {
			case slots <- struct{}{}:
				acquired = true
			case <-roundCtx.Done():
			}
			if !acquired {
				break
			}
			wg.Go(func() {
				defer func() { <-slots }()
				result, callErr := t.dailyJSON(roundCtx, l.ID, fixed+chunk, func(res gjson.Result) error {
					if strings.TrimSpace(res.Get("notes").Str) == "" {
						return fmt.Errorf("缺少证据")
					}
					return nil
				})
				if callErr != nil {
					errs[i] = fmt.Errorf("提取第 %d 轮第 %d 块: %w", round, i+1, callErr)
					cancel()
					return
				}
				notes[i] = strings.TrimSpace(result.Get("notes").Str)
			})
		}
		wg.Wait()
		cancel()
		var firstErr error
		for _, callErr := range errs {
			if callErr == nil {
				continue
			}
			if firstErr == nil || (errors.Is(firstErr, context.Canceled) && !errors.Is(callErr, context.Canceled)) {
				firstErr = callErr
			}
		}
		if firstErr != nil {
			return "", firstErr
		}
		material := strings.Join(notes, "\n")
		if len(material) <= finalLimit {
			return material, nil
		}
		if round > 1 && len(material) >= previousSize {
			return "", fmt.Errorf("群层证据归并未缩小")
		}
		previousSize = len(material)
		fixed = merge
		chunks = nil
		var block strings.Builder
		for _, note := range notes {
			if len(note) > mergeLimit {
				return "", fmt.Errorf("单块证据超过归并容量")
			}
			if block.Len() > 0 && block.Len()+1+len(note) > mergeLimit {
				chunks = append(chunks, block.String())
				block.Reset()
			}
			if block.Len() > 0 {
				block.WriteByte('\n')
			}
			block.WriteString(note)
		}
		chunks = append(chunks, block.String())
	}
}

func (t *Timeline) groupDay(l *layer, role config.Preset, life string, day time.Time) error {
	start := time.Now()
	date := day.Format(time.DateOnly)
	rows, err := t.DB.QueryContext(l.Context, `SELECT msg_id,user_id,user_name,kind,reply_to,parts,recall_note,substr(time,12,5)
		FROM nyabot_global_messages
		WHERE session_id=? AND time>=? AND time<? ORDER BY time,id`,
		l.ID, date, day.AddDate(0, 0, 1).Format(time.DateOnly))
	if err != nil {
		return err
	}
	defer rows.Close()
	var batch []dayMessage
	for rows.Next() {
		var m dayMessage
		var rawParts string
		if err := rows.Scan(&m.msgID, &m.user, &m.name, &m.msg.Kind, &m.replyTo, &rawParts, &m.msg.RecallNote, &m.minute); err != nil {
			return err
		}
		parts, err := messages.UnmarshalParts(rawParts)
		if err != nil {
			return err
		}
		m.msg.ReplyID = m.replyTo
		m.msg.Parts = parts
		m.content = strings.TrimSpace(m.msg.Render())
		if m.content != "" {
			batch = append(batch, m)
		}
	}
	if err := rows.Err(); err != nil {
		return err
	}
	l.result = gjson.Result{}
	if len(batch) == 0 {
		return nil
	}
	prepareMessages(batch, role.Name)
	lines := materialLines(batch)
	rendered := make([]string, len(lines))
	for i, line := range lines {
		rendered[i] = line.render(1)
	}
	material := strings.Join(rendered, "\n")
	chars := utf8.RuneCountInString(material)
	defer func() {
		log.Info().Str("day", date).Int("messages", len(batch)).Int("chars", chars).Int64("elapsed_ms", time.Since(start).Milliseconds()).Msg("daily_material")
	}()
	var joined string
	if err := t.DB.QueryRow(`SELECT coalesce(substr(min(first_interaction_at),1,10),?) FROM nyabot_user_profiles WHERE session_id=?`, day.Format(time.DateOnly), l.ID).Scan(&joined); err != nil {
		return err
	}
	first, err := time.ParseInLocation(time.DateOnly, joined, time.Local)
	if err != nil {
		return err
	}
	days := int(day.Sub(first).Hours() / 24)
	groupText := l.doc.Render()
	if groupText == "" && days > 14 {
		groupText = "(无。之前的档案没有留下来，熟不熟从今天的聊天和日记里判断)"
	}
	journalLines := make([]string, 0, len(l.journal))
	for _, entry := range l.journal {
		journalLines = append(journalLines, entry.FormatLine())
	}
	fields := map[string]string{
		"name":          role.Name,
		"life":          life,
		"bottom_lines":  bullets(role.BottomLines),
		"days_in_group": fmt.Sprint(days),
		"group_text":    cmp.Or(groupText, "(无)"),
		"journal_text":  cmp.Or(strings.Join(journalLines, "\n"), "(无)"),
		"day":           date,
	}
	fixed := prompts.Render(prompts.PersonaGroup, fields)
	limit := t.Client.MaterialBytes(prompts.JsonSystemPrompt, fixed)
	if limit <= 0 {
		return fmt.Errorf("群层固定提示词已超出上下文容量")
	}
	directLimit := min(limit, dailyChunkBytes)
	if len(material) > directLimit {
		material, err = t.groupEvidence(l, date, lines, batch, directLimit)
		if err != nil {
			return err
		}
	} else {
		log.Info().Int("chunks", 1).Bool("direct", true).Msg("daily_material")
	}
	fields["material"] = material
	prompt := prompts.Render(prompts.PersonaGroup, fields)
	var parsed storage.PersonaGroup
	result, err := t.dailyJSON(l.Context, l.ID, prompt, func(res gjson.Result) error {
		if strings.TrimSpace(res.Get("observation").Str) == "" {
			return fmt.Errorf("字段 observation 无效")
		}
		var parseErr error
		parsed, parseErr = storage.ParsePersonaGroupResult(res.Get("group_self"))
		if parseErr != nil {
			return fmt.Errorf("字段 group_self 无效: %w", parseErr)
		}
		for _, key := range []string{"life_facts", "wishes"} {
			list := res.Get(key)
			if !list.IsArray() {
				return fmt.Errorf("字段 %s 无效", key)
			}
			for _, item := range list.Array() {
				if item.Type != gjson.String {
					return fmt.Errorf("%s 含非文本内容", key)
				}
			}
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("群层定稿: %w", err)
	}
	l.result = result
	l.doc = parsed
	l.journal = append(l.journal, storage.DatedEntry{Day: date, Text: strings.TrimSpace(result.Get("observation").Str)})
	l.journal = l.journal[max(0, len(l.journal)-14):]
	return nil
}

// RecentFeed 返回最近刷到的动态条目，附带日期前缀。
func (s Status) RecentFeed() []string {
	items := []string{}
	for _, item := range s.Feed.Array() {
		// 成功刷新时统一裁剪日期。搜索失败时沿用上次成功保存的内容。
		items = append(items, datedLine(item))
	}
	return items
}

// GrowthStats 记录一次成长整理中的人生线、日记、群层和动态更新结果。
type GrowthStats struct {
	LifeUntil   *string  `json:"life_until"`
	LifeFailed  bool     `json:"life_failed"`
	DiaryFailed bool     `json:"diary_failed"`
	Updated     []string `json:"groups_updated"`
	Blocked     []string `json:"groups_blocked"`
	Feed        int      `json:"feed"`
}

// RefreshFeed 根据人生线、当前状态和打算生成搜索词，联网挑选最多 6 条新动态并保留近三天内容。
func (t *Timeline) RefreshFeed(ctx context.Context, preset string, role config.Preset, stats *GrowthStats) error {
	if !t.Searcher.Enabled() {
		return nil
	}
	status, err := Load(t.DB, preset)
	if err != nil || !status.Timeline.Exists() {
		return err
	}
	var rawLife string
	err = t.DB.QueryRow(`SELECT text FROM nyabot_persona_life WHERE preset=?`, preset).Scan(&rawLife)
	if err != nil && err != sql.ErrNoRows {
		return err
	}
	lifeDoc, err := storage.ParsePersonaLife(rawLife)
	if err != nil {
		return err
	}
	now := time.Now()
	day := now.Format(time.DateOnly)
	feed := []storage.DatedEntry{}
	var recent []string
	for _, row := range status.Feed.Array() {
		date := row.Get("day").Str
		if date > now.AddDate(0, 0, -3).Format(time.DateOnly) && date != day {
			feed = append(feed, storage.DatedEntry{Day: date, Text: row.Get("text").Str})
			recent = append(recent, datedLine(row))
		}
	}
	args := map[string]string{"day": day, "name": role.Name, "life": cmp.Or(lifeDoc.Render(), role.Seed), "plan": cmp.Or(status.Plan, "(无)"),
		"city": cmp.Or(status.Current().Get("city").Str, "(不知道)"), "month": now.Format("2006年01月"),
		"time_info": prompts.TimeInfo(time.Date(now.Year(), now.Month(), now.Day(), 12, 0, 0, 0, now.Location())),
		"recent":    cmp.Or(strings.Join(recent, "\n"), "(无)"), "bottom_lines": bullets(role.BottomLines)}
	queries, err := t.Client.Generate(ctx, "persona:"+preset, prompts.JsonSystemPrompt, prompts.Render(prompts.FeedQueries, args))
	if err != nil {
		t.Client.Store.Warningf("动态生成失败: %v", err)
		return ctx.Err()
	}
	if !queries.Get("queries").IsArray() {
		t.Client.Store.Warningf("动态搜索词无效")
		return nil
	}
	var lines []string
	for i, q := range queries.Get("queries").Array() {
		if i >= 5 {
			break
		}
		query := strings.TrimSpace(q.Get("query").Str)
		if query == "" {
			continue
		}
		items, err := t.Searcher.Search(ctx, "persona:"+preset, query, q.Get("why").Str)
		if err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			t.Client.Store.Warningf("动态搜索第 %d 条失败: %v", i+1, err)
			continue
		}
		lines = append(lines, items...)
	}
	if len(lines) == 0 {
		t.Client.Store.Warningf("动态搜索为空")
		return nil
	}
	args["results"] = strings.Join(lines, "\n")
	picked, err := t.Client.Generate(ctx, "persona:"+preset, prompts.JsonSystemPrompt, prompts.Render(prompts.FeedPick, args))
	if err != nil {
		t.Client.Store.Warningf("动态生成失败: %v", err)
		return ctx.Err()
	}
	if !picked.Get("items").IsArray() {
		t.Client.Store.Warningf("动态选择无效")
		return nil
	}
	before := len(feed)
	for _, item := range picked.Get("items").Array() {
		if item.Type != gjson.String {
			continue
		}
		text := strings.TrimSpace(item.Str)
		if text == "" {
			continue
		}
		feed = append(feed, storage.DatedEntry{Day: day, Text: prompts.Prefix(text, 150)})
		if len(feed)-before == 6 {
			break
		}
	}
	data, err := json.Marshal(feed)
	if err != nil {
		return err
	}
	_, err = t.DB.ExecContext(ctx, `UPDATE nyabot_persona_status SET feed=? WHERE preset=?`, string(data), preset)
	if err == nil {
		stats.Feed = len(feed) - before
	}
	return err
}

func cleanLines(raw gjson.Result, limit int) []string {
	var lines []string
	for _, v := range raw.Array() {
		if text := strings.TrimSpace(v.Str); text != "" {
			lines = append(lines, text)
		}
		if len(lines) == limit {
			break
		}
	}
	return lines
}

// 业务输出无效时再试一次。传输层重试由客户端负责，群层走独立的严格校验。
func (t *Timeline) writeDiary(ctx context.Context, preset, prompt string) (gjson.Result, error) {
	return t.validatedJSON(ctx, "成长", func() (gjson.Result, error) {
		return t.Client.Generate(ctx, "persona:"+preset, prompts.JsonSystemPrompt, prompt)
	}, func(result gjson.Result) error {
		if strings.TrimSpace(result.Get("diary").Str) == "" || result.Get("plan").Type != gjson.String {
			return fmt.Errorf("diary 输出无效")
		}
		return nil
	})
}

func (t *Timeline) writeLife(ctx context.Context, preset string, role config.Preset, day time.Time, life storage.PersonaLife, facts, styles, diary, feed []string) (storage.PersonaLife, gjson.Result, error) {
	start, err := time.Parse("2006-01", role.AsOf)
	if err != nil {
		return storage.PersonaLife{}, gjson.Result{}, err
	}
	args := map[string]string{
		"name": role.Name, "seed": role.Seed, "as_of": role.AsOf, "day": day.Format(time.DateOnly),
		"profile": bullets(role.Profile), "bottom_lines": bullets(role.BottomLines),
		"months_since": fmt.Sprint((day.Year()-start.Year())*12 + int(day.Month()-start.Month())),
		"life":         cmp.Or(life.Render(), "(无，这是第一次整理，从出发点写起)"),
		"facts":        cmp.Or(bullets(facts), "(无)"),
		"styles":       cmp.Or(strings.Join(styles, "\n\n"), "(无)"),
		"diary":        cmp.Or(strings.Join(diary, "\n"), "(无)"),
		"feed":         cmp.Or(strings.Join(feed, "\n"), "(无)"),
	}
	prompt := prompts.Render(prompts.PersonaLife, args)
	var parsed storage.PersonaLife
	res, err := t.validatedJSON(ctx, "成长", func() (gjson.Result, error) {
		return t.Client.Generate(ctx, "persona:"+preset, prompts.JsonSystemPrompt, prompt)
	}, func(result gjson.Result) error {
		var parseErr error
		parsed, parseErr = storage.ParsePersonaLifeResult(result.Get("life"))
		return parseErr
	})
	return parsed, res, err
}

type growthState struct {
	first       time.Time
	yesterday   time.Time
	layers      []layer
	life        storage.PersonaLife
	last        string
	facts       []string
	initial     gjson.Result
	initialLife storage.PersonaLife
}

type dayGrowth struct {
	date       string
	status     Status
	diaryDue   bool
	diary      gjson.Result
	diaryText  string
	plan       string
	growth     gjson.Result
	growthLife storage.PersonaLife
}

func (t *Timeline) loadGrowthState(ctx context.Context, preset string, role config.Preset, groups []Group, yesterday time.Time, stats *GrowthStats) (growthState, error) {
	state := growthState{first: yesterday, yesterday: yesterday, facts: []string{}}
	for _, g := range groups {
		l := layer{Group: g, journal: []storage.DatedEntry{}}
		var rawText, journal string
		err := t.DB.QueryRowContext(g.Context, `SELECT text,journal,coalesce(digested_until,'') FROM nyabot_persona_group
			WHERE session_id=? AND preset=?`, g.ID, preset).Scan(&rawText, &journal, &l.until)
		if err != nil && err != sql.ErrNoRows {
			return state, err
		}
		if l.doc, err = storage.ParsePersonaGroup(rawText); err != nil {
			return state, err
		}
		if journal != "" {
			if err := json.Unmarshal([]byte(journal), &l.journal); err != nil {
				return state, err
			}
		}
		if l.until == "" {
			// 首次调用前持久化起点，跨天重启仍会补做失败的第一天。
			baseline := yesterday.AddDate(0, 0, -1).Format(time.DateOnly)
			err := t.DB.QueryRowContext(g.Context, `INSERT INTO nyabot_persona_group(session_id,preset,text,journal,digested_until)
				VALUES(?,?,'','[]',?) ON CONFLICT(session_id,preset) DO UPDATE SET
				digested_until=excluded.digested_until WHERE coalesce(digested_until,'')=''
				RETURNING cast(digested_until AS text)`, g.ID, preset, baseline).Scan(&l.until)
			if err != nil {
				return state, err
			}
		}
		d, err := time.ParseInLocation(time.DateOnly, l.until, time.Local)
		if err != nil {
			return state, err
		}
		if next := d.AddDate(0, 0, 1); next.Before(state.first) {
			state.first = next
		}
		state.layers = append(state.layers, l)
	}
	var rawLife, pending string
	err := t.DB.QueryRow(`SELECT text,coalesce(last_digest,''),pending_facts FROM nyabot_persona_life WHERE preset=?`, preset).Scan(&rawLife, &state.last, &pending)
	if err != nil && err != sql.ErrNoRows {
		return state, err
	}
	if state.life, err = storage.ParsePersonaLife(rawLife); err != nil {
		return state, err
	}
	if state.last != "" {
		stats.LifeUntil = new(state.last)
	}
	if pending != "" {
		if err := json.Unmarshal([]byte(pending), &state.facts); err != nil {
			return state, err
		}
	}
	// 初始化结果先供群层和日记使用，历史与首个成功日期的结果一起提交。
	if state.life.Empty() && len(state.layers) > 0 {
		lifeDoc, initial, err := t.writeLife(ctx, preset, role, yesterday, storage.PersonaLife{}, nil, nil, nil, nil)
		if err != nil {
			stats.LifeFailed = true
			return state, err
		}
		state.initial = initial
		state.initialLife = lifeDoc
		state.life = lifeDoc
		state.last = yesterday.Format(time.DateOnly)
	}
	return state, nil
}

func (t *Timeline) generateDayGrowth(ctx context.Context, preset string, role config.Preset, state *growthState, day time.Time, dayFacts, wishes, styles []string, stats *GrowthStats) (dayGrowth, error) {
	date := day.Format(time.DateOnly)
	status, err := Load(t.DB, preset)
	if err != nil {
		return dayGrowth{}, err
	}
	_, previous := status.Lines()
	var segments, cities, weather, lifeDiary []string
	places := map[string]gjson.Result{}
	timeline := status.Timeline.Array()
	var prev gjson.Result
	for i, seg := range timeline {
		if !strings.HasPrefix(seg.Get("start").Str, date) {
			continue
		}
		end := status.Until
		if i+1 < len(timeline) {
			end = moment(timeline[i+1].Get("start").Str)
		}
		segments = append(segments, segmentLine(seg, end, prev, true))
		prev = seg
		city := seg.Get("city").Str
		if _, ok := places[city]; !ok {
			cities = append(cities, city)
		}
		places[city] = seg
	}
	for _, entry := range status.Diary.Array() {
		if d := entry.Get("day").Str; state.last < d && d <= date {
			lifeDiary = append(lifeDiary, datedLine(entry))
		}
	}
	args := map[string]string{
		"name": role.Name, "day": date, "life": state.life.Render(),
		"profile":   bullets(role.Profile),
		"previous":  cmp.Or(strings.Join(previous[max(0, len(previous)-7):], "\n"), "(无)"),
		"next_days": prompts.NextDays(day), "timeline": strings.Join(segments, "\n"),
		"life_facts": cmp.Or(bullets(dayFacts), "(无)"), "wishes": cmp.Or(bullets(wishes), "(无)"),
		"feed": cmp.Or(strings.Join(status.RecentFeed(), "\n"), "(无)"),
		"plan": cmp.Or(status.Plan, "(无)"), "weather": "(不知道)",
	}
	out := dayGrowth{
		date:     date,
		status:   status,
		diaryDue: status.Timeline.Exists() && status.DiaryUntil < date,
	}
	if out.diaryDue && len(segments) > 0 {
		for _, city := range cities {
			if line := t.WeatherOn(ctx, places[city], date); line != "" {
				weather = append(weather, line)
			}
		}
		args["weather"] = cmp.Or(strings.Join(weather, "\n"), "(不知道)")
		diary, err := t.writeDiary(ctx, preset, prompts.Render(prompts.Diary, args))
		if err != nil {
			stats.DiaryFailed = true
			return out, err
		}
		out.diary = diary
		out.diaryText = strings.TrimSpace(diary.Get("diary").Str)
		out.plan = strings.TrimSpace(diary.Get("plan").Str)
		lifeDiary = append(lifeDiary, day.Format("01-02")+" "+out.diaryText)
	}
	// 首次初始化后也可能已有当天的自我陈述。补做较早的群层时先积攒素材，避免人生线日期倒退。
	if state.last <= date && (len(state.facts) > 0 || state.last <= day.AddDate(0, 0, -7).Format(time.DateOnly)) {
		lifeDoc, growth, err := t.writeLife(ctx, preset, role, day, state.life, state.facts, styles, lifeDiary, status.RecentFeed())
		if err != nil {
			stats.LifeFailed = true
			return out, err
		}
		out.growth = growth
		out.growthLife = lifeDoc
		state.life = lifeDoc
		state.last = date
		state.facts = []string{}
	}
	return out, nil
}

func (t *Timeline) commitDayGrowth(ctx context.Context, preset string, state *growthState, changed []*layer, out dayGrowth) error {
	// 同一天的群层和共享结果一起提交，避免日记失败后丢失当天素材。
	err := storage.Write(t.DB, func(tx *sql.Tx) error {
		for _, l := range changed {
			if err := l.Context.Err(); err != nil {
				return err
			}
			encodedGroup, err := l.doc.Marshal()
			if err != nil {
				return err
			}
			journal, err := json.Marshal(l.journal)
			if err != nil {
				return err
			}
			updated, err := tx.ExecContext(l.Context, `UPDATE nyabot_persona_group
				SET text=?,journal=?,digested_until=?
				WHERE session_id=? AND preset=? AND digested_until=?`,
				encodedGroup, string(journal), out.date, l.ID, preset, l.until)
			if err != nil {
				return err
			}
			count, err := updated.RowsAffected()
			if err != nil {
				return err
			}
			if count != 1 {
				return fmt.Errorf("群层水位已变化，放弃过期结果")
			}
			if l.result.Exists() {
				changes := cmp.Or(strings.TrimSpace(l.result.Get("changes").Str), "无")
				_, err = tx.Exec(`INSERT INTO nyabot_persona_history(scope,preset,session_id,date,text,changes) VALUES('group',?,?,?,?,?)`,
					preset, l.ID, out.date, encodedGroup, changes)
				if err != nil {
					return err
				}
			}
		}
		if out.diaryDue && !out.diary.Exists() {
			if _, err := tx.ExecContext(ctx, `UPDATE nyabot_persona_status SET diary_until=? WHERE preset=?`, out.date, preset); err != nil {
				return err
			}
		}
		if out.diary.Exists() {
			entries := out.status.Diary.Array()
			list := make([]storage.DatedEntry, 0, min(len(entries), 13)+1)
			for _, entry := range entries[max(0, len(entries)-13):] {
				list = append(list, storage.DatedEntry{Day: entry.Get("day").Str, Text: entry.Get("text").Str})
			}
			list = append(list, storage.DatedEntry{Day: out.date, Text: out.diaryText})
			encoded, err := json.Marshal(list)
			if err != nil {
				return err
			}
			if _, err := tx.Exec(`UPDATE nyabot_persona_status SET diary=?,plan=?,diary_until=? WHERE preset=?`,
				string(encoded), out.plan, out.date, preset); err != nil {
				return err
			}
		}
		if state.initial.Exists() {
			encodedInit, err := state.initialLife.Marshal()
			if err != nil {
				return err
			}
			_, err = tx.ExecContext(ctx, `INSERT INTO nyabot_persona_history(scope,preset,session_id,date,text,changes) VALUES('life',?,'',?,?,?)`,
				preset, state.yesterday.Format(time.DateOnly), encodedInit, "[初始化] "+strings.TrimSpace(state.initial.Get("changes").Str))
			if err != nil {
				return err
			}
		}
		if out.growth.Exists() {
			encodedGrowth, err := out.growthLife.Marshal()
			if err != nil {
				return err
			}
			_, err = tx.ExecContext(ctx, `INSERT INTO nyabot_persona_history(scope,preset,session_id,date,text,changes) VALUES('life',?,'',?,?,?)`,
				preset, out.date, encodedGrowth, strings.TrimSpace(out.growth.Get("changes").Str))
			if err != nil {
				return err
			}
		}
		encodedLife, err := state.life.Marshal()
		if err != nil {
			return err
		}
		pending, err := json.Marshal(state.facts)
		if err != nil {
			return err
		}
		_, err = tx.Exec(`INSERT INTO nyabot_persona_life(preset,text,last_digest,pending_facts) VALUES(?,?,nullif(?,''),?)
			ON CONFLICT(preset) DO UPDATE SET text=excluded.text,last_digest=excluded.last_digest,pending_facts=excluded.pending_facts`,
			preset, encodedLife, state.last, string(pending))
		return err
	})
	if err != nil {
		return err
	}
	for _, l := range changed {
		l.until = out.date
	}
	return nil
}

// Grow 从各群和人生线水位补齐到昨天，按天整理群层、日记和人生线；某天失败即返回，下次从此处继续。
func (t *Timeline) Grow(ctx context.Context, preset string, role config.Preset, groups []Group, stats *GrowthStats) error {
	stats.Updated = []string{}
	stats.Blocked = []string{}
	defer func() { slices.Sort(stats.Updated); slices.Sort(stats.Blocked) }()
	now := time.Now()
	yesterday := time.Date(now.Year(), now.Month(), now.Day()-1, 0, 0, 0, 0, time.Local)
	state, err := t.loadGrowthState(ctx, preset, role, groups, yesterday, stats)
	if err != nil {
		return err
	}
	for day := state.first; !day.After(yesterday); day = day.AddDate(0, 0, 1) {
		date := day.Format(time.DateOnly)
		var dayFacts, wishes, styles []string
		var changed []*layer
		for i := range state.layers {
			l := &state.layers[i]
			if l.until >= date {
				continue
			}
			if err := t.groupDay(l, role, state.life.Render(), day); err != nil {
				stats.Blocked = append(stats.Blocked, l.ID)
				return err
			}
			changed = append(changed, l)
			dayFacts = append(dayFacts, cleanLines(l.result.Get("life_facts"), 6)...)
			wishes = append(wishes, cleanLines(l.result.Get("wishes"), 2)...)
		}
		for _, l := range state.layers {
			if style := l.doc.RenderStyles(); style != "" {
				styles = append(styles, fmt.Sprintf("[群%d]\n%s", len(styles)+1, style))
			}
		}
		if len(changed) == 0 && !state.initial.Exists() {
			continue
		}
		state.facts = append(state.facts, dayFacts...)
		out, err := t.generateDayGrowth(ctx, preset, role, &state, day, dayFacts, wishes, styles, stats)
		if err != nil {
			return err
		}
		if err := t.commitDayGrowth(ctx, preset, &state, changed, out); err != nil {
			return err
		}
		state.initial = gjson.Result{}
		if state.last != "" {
			stats.LifeUntil = new(state.last)
		}
		for _, l := range changed {
			if l.result.Exists() && !slices.Contains(stats.Updated, l.ID) {
				stats.Updated = append(stats.Updated, l.ID)
			}
		}
	}
	return nil
}
