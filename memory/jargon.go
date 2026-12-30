package memory

import (
	"cmp"
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/rs/zerolog/log"
	"github.com/tidwall/gjson"

	"autochat/plugins/nyaturingtest/clients"
	"autochat/plugins/nyaturingtest/messages"
	"autochat/plugins/nyaturingtest/prompts"
	"autochat/plugins/nyaturingtest/storage"
)

const (
	jargonCandidate   = "candidate"
	jargonTentative   = "tentative"
	jargonConfirmed   = "confirmed"
	jargonRejected    = "rejected"
	jargonMaxContexts = 12
	jargonMaxHits     = 6
	jargonMaxPerGroup = 300
)

var (
	jargonThresholds = []int{3, 6, 10, 20, 40}
	unwrapPrefixes   = []string{"[图片: ", "[表情包: ", "[卡片: "}
	dropExact        = map[string]bool{
		"[图片]": true, "[表情包]": true, "[表情]": true, "[语音]": true,
		"[视频]": true, "[卡片]": true, "[合并转发]": true, "[回复]": true,
	}
	dropPrefixes = []string{"[图片#", "[表情包#", "[表情:", "[文件: "}
)

type jargonEntry struct {
	Term      string
	Norm      string
	Meaning   string
	Status    string
	SeenCount int
}

// JargonItem 是对外展示（WebConsole 只读 API）的黑话词条。
type JargonItem struct {
	Term        string `json:"term"`
	Meaning     string `json:"meaning"`
	Status      string `json:"status"`
	SeenCount   int    `json:"seen_count"`
	LastSeenMs  *int64 `json:"last_seen_ms"`
	UpdatedAtMs *int64 `json:"updated_at_ms"`
}

// JargonInferStats 汇总一次批量黑话推断的结果计数。
type JargonInferStats struct {
	Inferred  int
	Confirmed int
	Tentative int
	Rejected  int
	Failed    int
}

// JargonPruneStats 汇总每日黑话清理的淘汰条数。
type JargonPruneStats struct {
	Expired int64 `json:"expired"`
	Capped  int64 `json:"capped"`
}

func normalizeJargonTerm(term string) string {
	return strings.ToLower(strings.TrimSpace(term))
}

func validJargonTerm(term string) bool {
	term = strings.TrimSpace(term)
	length := utf8.RuneCountInString(term)
	if length < 2 || length > 12 {
		return false
	}
	hasNonDigit := false
	for i, r := range term {
		if unicode.IsSpace(r) || unicode.IsControl(r) {
			return false
		}
		if i == 0 && (r == '-' || r == '_' || r == '+') {
			return false
		}
		switch {
		case unicode.IsLetter(r):
			hasNonDigit = true
		case unicode.IsNumber(r):
		case r == '-' || r == '_' || r == '+':
			hasNonDigit = true
		default:
			return false
		}
	}
	return hasNonDigit
}

func isASCIIAlphaNum(b byte) bool {
	return b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z' || b >= '0' && b <= '9'
}

// findJargonMatch 按词条首尾字节独立施加 ASCII 字母数字边界约束，避免中英混合词（如「打c」）误命中「打cs」。
func findJargonMatch(lowerText, norm string, from int) (int, int, bool) {
	if norm == "" || from >= len(lowerText) {
		return 0, 0, false
	}
	leftBound := isASCIIAlphaNum(norm[0])
	rightBound := isASCIIAlphaNum(norm[len(norm)-1])
	for pos := from; pos < len(lowerText); {
		idx := strings.Index(lowerText[pos:], norm)
		if idx < 0 {
			return 0, 0, false
		}
		start := pos + idx
		end := start + len(norm)
		leftOK := !leftBound || start == 0 || !isASCIIAlphaNum(lowerText[start-1])
		rightOK := !rightBound || end == len(lowerText) || !isASCIIAlphaNum(lowerText[end])
		if leftOK && rightOK {
			return start, end, true
		}
		pos = start + 1
	}
	return 0, 0, false
}

func containsJargonTerm(lowerText, norm string) bool {
	_, _, ok := findJargonMatch(lowerText, norm, 0)
	return ok
}

// maskJargonMatches 把所有命中区间替换为换行符，既阻止短词在同一位置重复命中，又不让左右字符粘连。
func maskJargonMatches(buf []byte, norm string) bool {
	matched := false
	pos := 0
	for {
		start, end, ok := findJargonMatch(string(buf), norm, pos)
		if !ok {
			return matched
		}
		for i := start; i < end; i++ {
			buf[i] = '\n'
		}
		matched = true
		pos = end
	}
}

const (
	replyDrop  = iota // 剔除引用，避免重复计词频
	replyBody         // 展开引用原文，供看群命中黑话注入
	replyQuote        // 保留简短「回复某人「…」」，供黑话推断保留因果语境
)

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

// stripNoiseMarkers 去掉系统方括号占位标记，展开图片/表情包/卡片/转发摘要，
// 并按 reply 控制 `[回复 某人: "…"]` 的保留方式；不识别的方括号（如群名片）原样保留。
func stripNoiseMarkers(text string, reply int) string {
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
					switch reply {
					case replyBody:
						out.WriteByte(' ')
						out.WriteString(stripNoiseMarkers(body, replyBody))
						out.WriteByte(' ')
					case replyQuote:
						cleaned := strings.Join(strings.Fields(stripNoiseMarkers(body, replyDrop)), " ")
						if cleaned == "" {
							cleaned = strings.Join(strings.Fields(stripNoiseMarkers(body, replyBody)), " ")
						}
						if cleaned == "" {
							out.WriteByte(' ')
						} else {
							out.WriteString(" 回复")
							out.WriteString(who)
							out.WriteString("「")
							out.WriteString(prompts.Limit(cleaned, 35))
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
				out.WriteString(stripNoiseMarkers(text[i+len(prefix):], reply))
				i = len(text)
			} else {
				out.WriteByte(' ')
				out.WriteString(stripNoiseMarkers(text[i+len(prefix):end], reply))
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
				out.WriteString(stripNoiseMarkers(body, reply))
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

func cleanSnippetText(text string) string {
	return strings.Join(strings.Fields(stripNoiseMarkers(text, replyQuote)), " ")
}

func isMemberSpeech(m messages.Message, bot string) bool {
	return m.Name != bot && m.User != messages.GroupBot && !m.Action()
}

func isContextSpeech(m messages.Message) bool {
	return m.User != messages.GroupBot && !m.Action()
}

func isVisualOnlySticker(content string) bool {
	trimmed := strings.TrimSpace(content)
	return strings.HasPrefix(trimmed, "[表情包:") && strings.HasSuffix(trimmed, "]") &&
		strings.Count(trimmed, "[") == 1 && !strings.Contains(trimmed, "配字")
}

func buildJargonSnippet(batch []messages.Message, idx int) string {
	cur := batch[idx]
	curText := cleanSnippetText(cur.Content)
	if curText == "" {
		return ""
	}
	var before []string
	for j := idx - 1; j >= max(0, idx-5) && len(before) < 2; j-- {
		m := batch[j]
		if !isContextSpeech(m) || cur.Time.Sub(m.Time) > 15*time.Minute || isVisualOnlySticker(m.Content) {
			continue
		}
		if text := cleanSnippetText(m.Content); text != "" {
			before = append(before, m.Name+": "+prompts.Limit(text, 70))
		}
	}
	slices.Reverse(before)

	var after []string
	for j := idx + 1; j < min(len(batch), idx+6) && len(after) < 2; j++ {
		m := batch[j]
		if !isContextSpeech(m) || m.Time.Sub(cur.Time) > 15*time.Minute || isVisualOnlySticker(m.Content) {
			continue
		}
		if text := cleanSnippetText(m.Content); text != "" {
			after = append(after, m.Name+": "+prompts.Limit(text, 70))
		}
	}

	parts := make([]string, 0, len(before)+1+len(after))
	parts = append(parts, before...)
	parts = append(parts, cur.Name+": "+prompts.Limit(curText, 120))
	parts = append(parts, after...)
	return prompts.Limit(strings.Join(parts, " / "), 360)
}

func appendJargonContext(contexts []string, snippet string) []string {
	if snippet == "" || slices.Contains(contexts, snippet) {
		return contexts
	}
	contexts = append(contexts, snippet)
	if len(contexts) > jargonMaxContexts {
		contexts = contexts[len(contexts)-jargonMaxContexts:]
	}
	return contexts
}

func crossedThreshold(inferredAt, seenCount int) bool {
	if seenCount <= inferredAt {
		return false
	}
	for _, t := range jargonThresholds {
		if seenCount >= t && inferredAt < t {
			return true
		}
	}
	return false
}

func decodeContexts(raw string) []string {
	var out []string
	if raw == "" {
		return out
	}
	if err := json.Unmarshal([]byte(raw), &out); err != nil {
		log.Warn().Err(err).Msg("解析黑话上下文失败")
		return nil
	}
	return out
}

func encodeContexts(contexts []string) (string, error) {
	if contexts == nil {
		contexts = []string{}
	}
	data, err := json.Marshal(contexts)
	if err != nil {
		return "", err
	}
	return string(data), nil
}

func (index *Index) invalidateJargon() {
	index.jargonMu.Lock()
	index.jargonReady = false
	index.jargonLoaded = nil
	index.jargonMu.Unlock()
}

func (index *Index) loadJargons() ([]jargonEntry, error) {
	index.jargonMu.Lock()
	if index.jargonReady {
		entries := index.jargonLoaded
		index.jargonMu.Unlock()
		return entries, nil
	}
	index.jargonMu.Unlock()

	rows, err := index.DB.Query(`SELECT term, norm_term, meaning, status, seen_count
		FROM nyabot_jargon WHERE session_id=? AND status IN (?,?) AND meaning<>''`,
		index.Group, jargonConfirmed, jargonTentative)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var entries []jargonEntry
	for rows.Next() {
		var e jargonEntry
		if err := rows.Scan(&e.Term, &e.Norm, &e.Meaning, &e.Status, &e.SeenCount); err != nil {
			return nil, err
		}
		entries = append(entries, e)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	slices.SortFunc(entries, func(a, b jargonEntry) int {
		return cmp.Or(
			cmp.Compare(utf8.RuneCountInString(b.Norm), utf8.RuneCountInString(a.Norm)),
			cmp.Compare(b.SeenCount, a.SeenCount),
			strings.Compare(a.Norm, b.Norm),
		)
	})
	index.jargonMu.Lock()
	index.jargonLoaded = entries
	index.jargonReady = true
	index.jargonMu.Unlock()
	return entries, nil
}

// MatchJargon 按未读消息与最近 5 条前置消息匹配本群已听懂的黑话，返回供提示词注入的释义行。
func (index *Index) MatchJargon(previous, unread []messages.Message) ([]string, error) {
	entries, err := index.loadJargons()
	if err != nil || len(entries) == 0 {
		return []string{}, err
	}
	var buf strings.Builder
	for _, m := range previous[max(0, len(previous)-5):] {
		if m.Action() {
			continue
		}
		buf.WriteString(stripNoiseMarkers(m.Content, replyBody))
		buf.WriteByte('\n')
	}
	for _, m := range unread {
		if m.Action() {
			continue
		}
		buf.WriteString(stripNoiseMarkers(m.Content, replyBody))
		buf.WriteByte('\n')
	}
	lower := strings.ToLower(buf.String())
	if strings.TrimSpace(lower) == "" {
		return []string{}, nil
	}
	remaining := []byte(lower)
	hits := []string{}
	terms := []string{}
	for _, e := range entries {
		if maskJargonMatches(remaining, e.Norm) {
			hits = append(hits, fmt.Sprintf("「%s」：%s", e.Term, e.Meaning))
			terms = append(terms, e.Term)
			if len(hits) >= jargonMaxHits {
				break
			}
		}
	}
	if len(hits) > 0 {
		log.Info().Str("group", index.Group).Int("hits", len(hits)).Strs("terms", terms).Msg("jargon_hit")
	}
	return hits, nil
}

type jargonRow struct {
	id         int64
	term       string
	norm       string
	status     string
	seenCount  int
	inferredAt int
	contexts   []string
	firstSeen  time.Time
	lastSeen   time.Time
	isNew      bool
	dirty      bool
}

// recordJargonsTx 在分段整理事务中写入新提名候选，并对本批群友消息做确定性计数与上下文采集。
func recordJargonsTx(ctx context.Context, tx *sql.Tx, group, bot string, names map[string]string, batch []messages.Message, raw gjson.Result) ([]string, error) {
	rows, err := tx.QueryContext(ctx, `SELECT id, term, norm_term, status, seen_count, inferred_at_count, contexts,
		cast(first_seen_at AS text), cast(last_seen_at AS text)
		FROM nyabot_jargon WHERE session_id=?`, group)
	if err != nil {
		return nil, err
	}
	byNorm := map[string]*jargonRow{}
	for rows.Next() {
		var r jargonRow
		var ctxRaw, firstRaw, lastRaw string
		if err := rows.Scan(&r.id, &r.term, &r.norm, &r.status, &r.seenCount, &r.inferredAt, &ctxRaw, &firstRaw, &lastRaw); err != nil {
			rows.Close()
			return nil, err
		}
		r.contexts = decodeContexts(ctxRaw)
		r.firstSeen, err = storage.ParseTime(firstRaw)
		if err != nil {
			rows.Close()
			return nil, err
		}
		r.lastSeen, err = storage.ParseTime(lastRaw)
		if err != nil {
			rows.Close()
			return nil, err
		}
		byNorm[r.norm] = &r
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return nil, err
	}
	rows.Close()

	blocked := map[string]bool{}
	if normBot := normalizeJargonTerm(bot); normBot != "" {
		blocked[normBot] = true
	}
	for _, name := range names {
		if norm := normalizeJargonTerm(name); norm != "" {
			blocked[norm] = true
		}
	}
	for _, m := range batch {
		if !m.Action() && m.User != messages.GroupBot {
			if norm := normalizeJargonTerm(m.Name); norm != "" {
				blocked[norm] = true
			}
		}
	}

	explainedSet := map[string]bool{}
	if raw.IsArray() {
		accepted := 0
		seenNominated := map[string]bool{}
		for _, v := range raw.Array() {
			if accepted >= 3 {
				break
			}
			term := strings.TrimSpace(v.Get("term").Str)
			if !validJargonTerm(term) {
				continue
			}
			norm := normalizeJargonTerm(term)
			if seenNominated[norm] || blocked[norm] {
				continue
			}
			src := sources(v, batch)
			if len(src) == 0 {
				continue
			}
			var matchedAt time.Time
			found := false
			for _, m := range src {
				if !isMemberSpeech(m, bot) {
					continue
				}
				lower := strings.ToLower(stripNoiseMarkers(m.Content, replyDrop))
				if containsJargonTerm(lower, norm) {
					found = true
					if matchedAt.IsZero() || m.Time.Before(matchedAt) {
						matchedAt = m.Time
					}
				}
			}
			if !found {
				continue
			}
			seenNominated[norm] = true
			accepted++
			explained := v.Get("explained").Bool()
			if existing, ok := byNorm[norm]; ok {
				if existing.status == jargonRejected && !explained {
					continue
				}
				if explained {
					explainedSet[norm] = true
				}
				continue
			}
			byNorm[norm] = &jargonRow{
				term:      term,
				norm:      norm,
				status:    jargonCandidate,
				seenCount: 0,
				firstSeen: matchedAt,
				lastSeen:  matchedAt,
				isNew:     true,
				dirty:     true,
			}
			if explained {
				explainedSet[norm] = true
			}
		}
	}

	// 对本批所有群友真实发言做确定性扫描计数与上下文片段采集。
	for i, m := range batch {
		if !isMemberSpeech(m, bot) {
			continue
		}
		lower := strings.ToLower(stripNoiseMarkers(m.Content, replyDrop))
		if strings.TrimSpace(lower) == "" {
			continue
		}
		var snippet string
		snippetReady := false
		for _, r := range byNorm {
			if r.status == jargonRejected && !explainedSet[r.norm] {
				continue
			}
			if !containsJargonTerm(lower, r.norm) {
				continue
			}
			if !snippetReady {
				snippet = buildJargonSnippet(batch, i)
				snippetReady = true
			}
			r.seenCount++
			if r.firstSeen.IsZero() || m.Time.Before(r.firstSeen) {
				r.firstSeen = m.Time
			}
			if m.Time.After(r.lastSeen) {
				r.lastSeen = m.Time
			}
			r.contexts = appendJargonContext(r.contexts, snippet)
			r.dirty = true
		}
	}

	nowStamp := storage.Stamp(time.Now())
	for _, r := range byNorm {
		if !r.dirty {
			continue
		}
		ctxJSON, err := encodeContexts(r.contexts)
		if err != nil {
			return nil, err
		}
		if r.isNew {
			if r.seenCount == 0 {
				r.seenCount = 1
			}
			if r.firstSeen.IsZero() {
				r.firstSeen = time.Now()
			}
			if r.lastSeen.IsZero() {
				r.lastSeen = r.firstSeen
			}
			_, err = tx.ExecContext(ctx, `INSERT INTO nyabot_jargon(
				session_id, term, norm_term, meaning, status, seen_count, inferred_at_count, web_checked,
				contexts, first_seen_at, last_seen_at, updated_at)
				VALUES(?,?,?,'',?,?,0,0,?,?,?,?)`,
				group, r.term, r.norm, r.status, r.seenCount, ctxJSON,
				storage.Stamp(r.firstSeen), storage.Stamp(r.lastSeen), nowStamp)
			if err != nil {
				return nil, err
			}
			continue
		}
		_, err = tx.ExecContext(ctx, `UPDATE nyabot_jargon SET seen_count=?, contexts=?, last_seen_at=?, updated_at=? WHERE id=?`,
			r.seenCount, ctxJSON, storage.Stamp(r.lastSeen), nowStamp, r.id)
		if err != nil {
			return nil, err
		}
	}

	explained := make([]string, 0, len(explainedSet))
	for norm := range explainedSet {
		explained = append(explained, norm)
	}
	slices.Sort(explained)
	return explained, nil
}

type dueJargon struct {
	id         int64
	term       string
	norm       string
	meaning    string
	status     string
	seenCount  int
	inferredAt int
	webChecked bool
	contexts   []string
	lastSeen   string
	priority   bool
}

// InferDueJargons 对本群跨越阈值阶梯或被群友明示解释的词条执行三步对比推断（含可选联网补缺）。
// limit <= 0 表示不限制条数（用于每日维护兜底）。
func (index *Index) InferDueJargons(ctx context.Context, client *clients.Client, bot string, priority []string, limit int) (JargonInferStats, error) {
	var stats JargonInferStats
	prioritySet := make(map[string]bool, len(priority))
	for _, norm := range priority {
		prioritySet[norm] = true
	}
	rows, err := index.DB.QueryContext(ctx, `SELECT id, term, norm_term, meaning, status, seen_count,
		inferred_at_count, web_checked, contexts, cast(last_seen_at AS text)
		FROM nyabot_jargon WHERE session_id=?`, index.Group)
	if err != nil {
		return stats, err
	}
	var due []dueJargon
	for rows.Next() {
		var d dueJargon
		var webInt int
		var ctxRaw string
		if err := rows.Scan(&d.id, &d.term, &d.norm, &d.meaning, &d.status, &d.seenCount, &d.inferredAt, &webInt, &ctxRaw, &d.lastSeen); err != nil {
			rows.Close()
			return stats, err
		}
		d.webChecked = webInt != 0
		d.priority = prioritySet[d.norm]
		if !d.priority && (d.status == jargonRejected || !crossedThreshold(d.inferredAt, d.seenCount)) {
			continue
		}
		d.contexts = decodeContexts(ctxRaw)
		if len(d.contexts) == 0 {
			continue
		}
		due = append(due, d)
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return stats, err
	}
	rows.Close()
	if len(due) == 0 {
		return stats, nil
	}
	slices.SortFunc(due, func(a, b dueJargon) int {
		if a.priority != b.priority {
			if a.priority {
				return -1
			}
			return 1
		}
		return cmp.Or(
			cmp.Compare(b.seenCount, a.seenCount),
			strings.Compare(b.lastSeen, a.lastSeen),
			cmp.Compare(a.id, b.id),
		)
	})
	if limit > 0 && len(due) > limit {
		due = due[:limit]
	}

	var failures []error
	changed := false
	for _, item := range due {
		if err := ctx.Err(); err != nil {
			failures = append(failures, err)
			break
		}
		newStatus, updated, err := index.inferOneJargon(ctx, client, bot, item)
		if err != nil {
			stats.Failed++
			failures = append(failures, fmt.Errorf("黑话 %s: %w", item.term, err))
			continue
		}
		stats.Inferred++
		switch newStatus {
		case jargonConfirmed:
			stats.Confirmed++
		case jargonTentative:
			stats.Tentative++
		case jargonRejected:
			stats.Rejected++
		}
		changed = changed || updated
	}
	if changed {
		index.invalidateJargon()
	}
	return stats, errors.Join(failures...)
}

func (index *Index) inferOneJargon(ctx context.Context, client *clients.Client, bot string, item dueJargon) (string, bool, error) {
	ctxLines := make([]string, len(item.contexts))
	for i, line := range item.contexts {
		ctxLines[i] = "- " + line
	}
	ctxText := strings.Join(ctxLines, "\n")

	// 步骤 1：结合群聊上下文推断含义，并直接排除群友称呼、群名与角色自身。
	step1Prompt := prompts.Render(prompts.JargonInferContext, map[string]string{
		"term":        item.term,
		"bot_name":    cmp.Or(bot, "(未知)"),
		"old_meaning": cmp.Or(item.meaning, "(无)"),
		"contexts":    ctxText,
	})
	step1, err := client.Generate(ctx, index.Group, prompts.JsonSystemPrompt, step1Prompt)
	if err != nil {
		return item.status, false, err
	}
	if step1.Get("exclude").Bool() {
		if err := index.updateJargonState(ctx, item.id, jargonRejected, "", item.seenCount, item.webChecked); err != nil {
			return item.status, false, err
		}
		log.Info().Str("group", index.Group).Str("term", item.term).Str("status", jargonRejected).Str("via", "exclude").Int("seen", item.seenCount).Msg("jargon_infer")
		return jargonRejected, true, nil
	}
	ctxMeaning := strings.TrimSpace(step1.Get("meaning").Str)
	noInfo := step1.Get("no_info").Bool() || ctxMeaning == ""

	if noInfo {
		return index.inferJargonWebFallback(ctx, client, item, ctxText)
	}

	// 步骤 2：无上下文仅凭词条推断常规含义。
	step2Prompt := prompts.Render(prompts.JargonInferBare, map[string]string{"term": item.term})
	step2, err := client.Generate(ctx, index.Group, prompts.JsonSystemPrompt, step2Prompt)
	if err != nil {
		return item.status, false, err
	}
	bareMeaning := strings.TrimSpace(step2.Get("meaning").Str)
	known := step2.Get("known").Bool() && bareMeaning != ""

	var newStatus, finalMeaning, via string
	if !known {
		newStatus = jargonConfirmed
		finalMeaning = prompts.Limit(ctxMeaning, 80)
		via = "bare_unknown"
	} else {
		// 步骤 3：对比上下文释义与常规字面含义，判断是否为本群/圈内黑话。
		step3Prompt := prompts.Render(prompts.JargonCompare, map[string]string{
			"term":            item.term,
			"context_meaning": ctxMeaning,
			"bare_meaning":    bareMeaning,
		})
		step3, err := client.Generate(ctx, index.Group, prompts.JsonSystemPrompt, step3Prompt)
		if err != nil {
			return item.status, false, err
		}
		via = "compare"
		if step3.Get("is_jargon").Bool() {
			newStatus = jargonConfirmed
			finalMeaning = prompts.Limit(cmp.Or(strings.TrimSpace(step3.Get("meaning").Str), ctxMeaning), 80)
		} else {
			newStatus = jargonRejected
			finalMeaning = ""
		}
	}

	if err := index.updateJargonState(ctx, item.id, newStatus, finalMeaning, item.seenCount, item.webChecked); err != nil {
		return item.status, false, err
	}
	log.Info().Str("group", index.Group).Str("term", item.term).Str("status", newStatus).Str("via", via).Int("seen", item.seenCount).Msg("jargon_infer")
	return newStatus, true, nil
}

func (index *Index) inferJargonWebFallback(ctx context.Context, client *clients.Client, item dueJargon, ctxText string) (string, bool, error) {
	maxThreshold := jargonThresholds[len(jargonThresholds)-1]
	finishNoInfo := func(webChecked bool, via string) (string, bool, error) {
		status, meaning, updated := item.status, item.meaning, false
		if webChecked && status == jargonCandidate && item.seenCount >= maxThreshold {
			status, meaning, updated, via = jargonRejected, "", true, "exhausted"
		}
		if err := index.updateJargonState(ctx, item.id, status, meaning, item.seenCount, webChecked); err != nil {
			return item.status, false, err
		}
		log.Info().Str("group", index.Group).Str("term", item.term).Str("status", status).Str("via", via).Int("seen", item.seenCount).Msg("jargon_infer")
		return status, updated, nil
	}

	canWeb := item.status == jargonCandidate && !item.webChecked && item.seenCount >= 2 &&
		index.Searcher.Enabled()
	if !canWeb {
		return finishNoInfo(item.webChecked, "no_info")
	}

	lines, err := index.Searcher.Search(ctx, index.Group, item.term+" 什么意思 梗 黑话", "")
	if err != nil {
		log.Warn().Err(err).Str("group", index.Group).Str("term", item.term).Msg("黑话联网补缺搜索失败")
		if err := index.updateJargonState(ctx, item.id, item.status, item.meaning, item.seenCount, false); err != nil {
			return item.status, false, err
		}
		return item.status, false, nil
	}
	if len(lines) == 0 {
		return finishNoInfo(true, "web_empty")
	}

	pickPrompt := prompts.Render(prompts.JargonWebPick, map[string]string{
		"term":     item.term,
		"contexts": ctxText,
		"results":  strings.Join(lines, "\n"),
	})
	picked, err := client.Generate(ctx, index.Group, prompts.JsonSystemPrompt, pickPrompt)
	if err != nil {
		return item.status, false, err
	}
	meaning := prompts.Limit(strings.TrimSpace(picked.Get("meaning").Str), 80)
	if picked.Get("matched").Bool() && meaning != "" {
		if err := index.updateJargonState(ctx, item.id, jargonTentative, meaning, item.seenCount, true); err != nil {
			return item.status, false, err
		}
		log.Info().Str("group", index.Group).Str("term", item.term).Str("status", jargonTentative).Str("via", "web_pick").Int("seen", item.seenCount).Msg("jargon_infer")
		return jargonTentative, true, nil
	}
	return finishNoInfo(true, "web_miss")
}

func (index *Index) updateJargonState(ctx context.Context, id int64, status, meaning string, seenCount int, webChecked bool) error {
	webInt := 0
	if webChecked {
		webInt = 1
	}
	return storage.Write(index.DB, func(tx *sql.Tx) error {
		_, err := tx.ExecContext(ctx, `UPDATE nyabot_jargon
			SET status=?, meaning=?, inferred_at_count=?, web_checked=?, updated_at=? WHERE id=?`,
			status, meaning, seenCount, webInt, storage.Stamp(time.Now()), id)
		return err
	})
}

// ListJargons 查询指定群已听懂的黑话词条（confirmed 与 tentative），供只读查看接口使用。
func ListJargons(db *sql.DB, group string) ([]JargonItem, error) {
	rows, err := db.Query(`SELECT term, meaning, status, seen_count,
		cast(last_seen_at AS text), cast(updated_at AS text)
		FROM nyabot_jargon WHERE session_id=? AND status IN (?,?) AND meaning<>''
		ORDER BY seen_count DESC, last_seen_at DESC, id DESC`, group, jargonConfirmed, jargonTentative)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	items := []JargonItem{}
	for rows.Next() {
		var item JargonItem
		var lastRaw, updatedRaw string
		if err := rows.Scan(&item.Term, &item.Meaning, &item.Status, &item.SeenCount, &lastRaw, &updatedRaw); err != nil {
			return nil, err
		}
		if t, err := storage.ParseTime(lastRaw); err == nil && !t.IsZero() {
			ms := t.UnixMilli()
			item.LastSeenMs = &ms
		}
		if t, err := storage.ParseTime(updatedRaw); err == nil && !t.IsZero() {
			ms := t.UnixMilli()
			item.UpdatedAtMs = &ms
		}
		items = append(items, item)
	}
	return items, rows.Err()
}

func jargonRetentionDays(status string, seenCount int) int {
	switch status {
	case jargonCandidate:
		return 30
	case jargonRejected:
		return 60
	case jargonTentative:
		return 90
	case jargonConfirmed:
		switch {
		case seenCount >= 20:
			return 365
		case seenCount >= 6:
			return 180
		default:
			return 90
		}
	default:
		return 90
	}
}

// PruneJargons 按熟悉度分档清理长期未出现的黑话词条，并按剩余有效寿命把单群有效词条数控制在上限内。
func PruneJargons(ctx context.Context, db *sql.DB, now time.Time) (JargonPruneStats, error) {
	var stats JargonPruneStats
	err := storage.Write(db, func(tx *sql.Tx) error {
		rules := []struct {
			query string
			args  []any
		}{
			{`DELETE FROM nyabot_jargon WHERE status=? AND last_seen_at<?`, []any{jargonCandidate, storage.Stamp(now.AddDate(0, 0, -jargonRetentionDays(jargonCandidate, 0)))}},
			{`DELETE FROM nyabot_jargon WHERE status=? AND last_seen_at<?`, []any{jargonRejected, storage.Stamp(now.AddDate(0, 0, -jargonRetentionDays(jargonRejected, 0)))}},
			{`DELETE FROM nyabot_jargon WHERE status=? AND last_seen_at<?`, []any{jargonTentative, storage.Stamp(now.AddDate(0, 0, -jargonRetentionDays(jargonTentative, 0)))}},
			{`DELETE FROM nyabot_jargon WHERE status=? AND seen_count<6 AND last_seen_at<?`, []any{jargonConfirmed, storage.Stamp(now.AddDate(0, 0, -jargonRetentionDays(jargonConfirmed, 1)))}},
			{`DELETE FROM nyabot_jargon WHERE status=? AND seen_count>=6 AND seen_count<20 AND last_seen_at<?`, []any{jargonConfirmed, storage.Stamp(now.AddDate(0, 0, -jargonRetentionDays(jargonConfirmed, 6)))}},
			{`DELETE FROM nyabot_jargon WHERE status=? AND seen_count>=20 AND last_seen_at<?`, []any{jargonConfirmed, storage.Stamp(now.AddDate(0, 0, -jargonRetentionDays(jargonConfirmed, 20)))}},
		}
		for _, rule := range rules {
			res, err := tx.ExecContext(ctx, rule.query, rule.args...)
			if err != nil {
				return err
			}
			n, err := res.RowsAffected()
			if err != nil {
				return err
			}
			stats.Expired += n
		}
		rows, err := tx.QueryContext(ctx, `SELECT session_id FROM nyabot_jargon
			WHERE status IN (?,?) GROUP BY session_id HAVING count(*)>?`,
			jargonTentative, jargonConfirmed, jargonMaxPerGroup)
		if err != nil {
			return err
		}
		var over []string
		for rows.Next() {
			var id string
			if err := rows.Scan(&id); err != nil {
				rows.Close()
				return err
			}
			over = append(over, id)
		}
		if err := rows.Err(); err != nil {
			rows.Close()
			return err
		}
		rows.Close()
		type jargonKeep struct {
			id        int64
			seenCount int
			deadline  time.Time
		}
		for _, gid := range over {
			cur, err := tx.QueryContext(ctx, `SELECT id, status, seen_count, cast(last_seen_at AS text)
				FROM nyabot_jargon WHERE session_id=? AND status IN (?,?)`,
				gid, jargonTentative, jargonConfirmed)
			if err != nil {
				return err
			}
			var items []jargonKeep
			for cur.Next() {
				var id int64
				var status, lastRaw string
				var seenCount int
				if err := cur.Scan(&id, &status, &seenCount, &lastRaw); err != nil {
					cur.Close()
					return err
				}
				lastSeen, err := storage.ParseTime(lastRaw)
				if err != nil {
					cur.Close()
					return err
				}
				items = append(items, jargonKeep{
					id:        id,
					seenCount: seenCount,
					deadline:  lastSeen.AddDate(0, 0, jargonRetentionDays(status, seenCount)),
				})
			}
			if err := cur.Err(); err != nil {
				cur.Close()
				return err
			}
			cur.Close()
			if len(items) <= jargonMaxPerGroup {
				continue
			}
			slices.SortFunc(items, func(a, b jargonKeep) int {
				return cmp.Or(
					b.deadline.Compare(a.deadline),
					cmp.Compare(b.seenCount, a.seenCount),
					cmp.Compare(b.id, a.id),
				)
			})
			for _, drop := range items[jargonMaxPerGroup:] {
				res, err := tx.ExecContext(ctx, `DELETE FROM nyabot_jargon WHERE id=?`, drop.id)
				if err != nil {
					return err
				}
				n, err := res.RowsAffected()
				if err != nil {
					return err
				}
				stats.Capped += n
			}
		}
		return nil
	})
	return stats, err
}
