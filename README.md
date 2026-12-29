# nyaturingtest

基于 [shadow3aaa/nonebot-plugin-nyaturingtest](https://github.com/shadow3aaa/nonebot-plugin-nyaturingtest) 二次开发、以 Go / ZeroBot 重写的 OneBot v11 群聊插件。支持多群独立记忆与好感、跨群共享的独立作息状态，以及按日演进的双层人设；对话、Embedding 与 Rerank 均通过 HTTP API 调用，兼容云端与本地部署。

原 Python 版本见 `python-legacy` 分支。部署流程见[快速开始](#快速开始)。

## 功能概览

### 架构与群聊交互

插件由三个模型职责拆分驱动：`feedback`（观察者）负责读群、发言决策、心情/好感更新、片段摘要与事实纠错；`chat` 负责按人设输出回复；`background` 负责识图、转发摘要、日程推演、每晚整理与人设演进。

- **分群隔离与共享边界**：每个启用群独立维护群内状态、心情（随时间平复）、好感度（正向长期累积，负向随时间淡化）、记忆和档案；仅角色此刻的现实状态与手机相册跨群共享。
- **触发与频率控制**：
  - 提及名字/别名、@、回复消息时触发；发言后 3 分钟内优先接住同一对话方的后续消息。
  - 话题契合时可主动插嘴；冷场超过 2 小时后按工作日（午休/下班后）与休息日（白天至晚间）时段主动开话题，凌晨静默，每日上限 2 次。
  - 主动插话无人回应即停止；最近 20 条消息中自身近 15 分钟发言次数占比达 20% 时不再主动插嘴；相邻发言间隔至少 16 秒，单轮最多附带 1 张表情包。
- **群事件与上下文感知**：识别进/退群、被踢、禁言（自身被禁言时静默旁观）、群名与人数上限、成员上次发言至今的间隔天数；消息撤回时保留原文并标注撤回操作人；同账号其他功能发出的消息标记为「群里的bot」纳入上下文。
- **多模态与群内互动**：
  - **图片与表情包**：收到图片/表情包后异步识图并把描述插回原消息位置，回复某张图时附带原图；同一张表情包的描述缓存 30 天。
  - **合并转发与富媒体**：后台展开合并转发中的文字和图片后再决策是否接话；分享卡片提取标题，语音/视频/文件保留占位。
  - **表情包库与手机相册**：跨群共享表情包库，自动收录适合回应的表情包（过滤截图、照片），按使用频次定期淘汰，支持单发或配文（`stickerdel` 可删并拉黑）；配置 `image` 生图模型后支持跨群共享的手机相册，可按语境拍自拍/实景照或翻出旧照（`photodel` 可删）。
  - **QQ 表情与戳一戳**：识别系统/商城表情，支持贴表情回应与跟风贴表情；感知群内戳一戳，可回戳、回复或忽略。
- **事项与承诺跟进**：记录群友提及的近期事项与自身答应过的事，事后自然回访一次，不反复追问。

### 独立作息与实时状态

角色维护一条跨群共享的现实时间线，包含以下机制：

- **三种手机状态**：闲着（正常看群）、在忙（看到后由模型斟酌是否回复并自圆其说）、手机放下（睡觉、洗澡、开会、走路等，默认不看群也不主动开话题）。手机放下期间被连续 @ 或戳一戳可能被吵醒；醒来或忙完回归时若积压大量未读，会先顺序爬楼更新心情和印象再决定是否回复（被吵醒瞄一眼不触发爬楼）。
- **动态分段推进**：不预先排满全天，而是在当前活动结束后由 `background` 结合人生线、近期日记、打算与近几晚作息动态决定下一段（地点、活动、时长），允许计划外变化。群聊内容可反向影响现实状态（例如声称去吃饭、聊到感兴趣的内容或聊得起劲推迟就寝）。
- **城市、天气与生活圈**：所在城市随人生线与行程切换，接入 Open-Meteo 获取实时天气；生活圈关系（舍友、同门、导师、家人等）独立维护在人生线中，不与群友混同。
- **外部信息输入（可选）**：配置 `web_search` 后，每日凌晨整理完毕会按角色兴趣与打算检索热点保留 3 天，用于日常刷手机、顺口提及和冷场开话题。
- **日记与短期打算**：每日凌晨将前一天经过写入日记并规划未来几天打算；长期事项按「打算 → 日记结果 → 下一步」推进。日记、打算和现实状态仅包含角色自身生活，不写入群友或群聊内容。

### 三层记忆与纠错

1. **近期对话**：最近 20 条消息，每次回复前直接载入。
2. **记忆碎片**：群聊告一段落后，观察者整段归纳为小结，并抽取少量长期事实，每条关联人物与来源消息 ID。回复前仅检索与当前对话人相关的碎片；在群聊中反复被检索命中的前排碎片会按 24 小时冷却延长有效期并减缓检索衰减，长期无人提及的碎片到期自动淘汰。
3. **人物档案与群志**：每日 03:30 将新碎片整理进单人档案（约 300 字）和本群群志（约 800 字，每晚更新）。聊天时按需载入对应人物档案并常驻群志；对人物的印象与玩笑单独存放，按话题检索召回。整理档案时自动排除真实姓名、健康状况、住址、家人、金额、账号等隐私字段。
4. **分群黑话词典**：分段整理时由 `background` 顺手提名本群新暗语/缩写（排除本群群友称呼、群名与角色自身名称，外号由记忆与群志承接），程序确定性计数并收集上下文片段，跨过阶梯阈值或群友当面解释后经三步对比推断确认含义（语境不足且已配 `web_search` 时可联网补缺为临时释义）。看群时按词长优先与端侧边界匹配动态注入供理解，不强迫角色复读；按群严格隔离，无人工删改安全阀，随新语境自然修正并在每日 03:30 按熟悉度分档淘汰长期未出现的词条。

当群友明确纠正错误认知（排除玩笑、起哄和无依据说法）时，立即删除并替换错误碎片，并在当晚重整相关档案与群志。

### 双层人设演进

预设中的 `seed`、`profile`、`bottom_lines` 作为出发点与硬约束，实际聊天使用每日 03:30 整理出的双层人设：

- **人生线（跨群共享）**：按 `as_of` 与当前日期推演身份阶段，吸收跨群自述、日记和外部刷到的内容，更新近况、身边人、性格、说话方式与喜好；随口回答的琐碎细节不收入。
- **群内状态（分群独立）**：记录在本群沾染的口癖、梗、群关系、承诺与事项，仅由本群消息整理，不外溢也不改写人生线事实。

性格变化仅参考群友影响和生活事件，不把模型自身发言当作演进依据；长期或跨多群高频出现的表达会逐步沉淀进人生线。更换 `background` 模型可能改变演进速度与倾向，建议过几天通过 `persona` 卡片检查近期改动。

## 快速开始

需先准备宿主程序并在宿主的 `config/config.json` 中将自己的 QQ 号写入 `super_users`（除查询记忆外，管理命令均需超级用户权限）：

1. 在项目根目录编译并启动宿主：
   ```bash
   mkdir -p bin && go build -buildvcs=false -o bin/autochat ./cmd/autochat
   ./bin/autochat
   ```
2. 复制 `plugins/nyaturingtest/config.example.json` 为同目录的 `config.json`，填入 `chat`、`feedback`、`background` 与 `embedding`、`rerank` 配置（三个对话模型可填同一个，详见[配置](#配置)）。
3. 新建角色预设 `config/nyaturingtest/nya_presets/小明.json`，格式见[角色预设](#角色预设)。
4. 将 OneBot 实现连接至宿主反向 WebSocket（默认 `ws://127.0.0.1:12451/onebot/v11/ws`）。
5. 在目标群发送 `autochat enable 小明`。
6. @ 机器人测试回复；若无响应见[排查：启用后不回复](#排查启用后不回复)。

## 安装与宿主接入

要求 Go 1.26。配置、预设、数据、备份与缓存路径均相对进程工作目录解析，默认目录布局如下：

```text
<项目根目录>/
├── go.mod / go.sum                    宿主与插件共用的模块定义
├── bin/autochat                       编译产物
├── cmd/autochat/                      宿主入口
├── plugins/nyaturingtest/             本插件仓库，config.json 置于此处
├── config/config.json                 宿主监听地址、鉴权令牌与超级用户
├── config/nyaturingtest/nya_presets/  角色预设目录
├── data/nyaturingtest/                SQLite 数据库、表情包、相册
├── data/nyaturingtest_backups/        每日备份目录
└── cache/nyaturingtest/image_cache/   图片缓存目录
```

宿主与插件位于同一 Go 模块下（插件内部 import 前缀为 `autochat/plugins/nyaturingtest/...`）。本仓库不包含宿主文件，参考 `go.mod` 与最小宿主入口 `cmd/autochat/main.go` 如下：

<details>
<summary>go.mod</summary>

```go
module autochat

go 1.26.0

require (
	github.com/6tail/lunar-go v1.4.8
	github.com/RealAlexandreAI/json-repair v0.0.19
	github.com/chromedp/cdproto v0.161.4
	github.com/chromedp/chromedp v0.24.8
	github.com/disintegration/imaging v1.6.2
	github.com/gen2brain/webp v0.6.4
	github.com/google/uuid v1.6.0
	github.com/kettek/apng v0.0.0-20250827064933-2bb5f5fcf253
	github.com/mattn/go-isatty v0.0.20
	github.com/openai/openai-go/v3 v3.74.0
	github.com/robfig/cron/v3 v3.0.1
	github.com/rs/zerolog v1.35.1
	github.com/sirupsen/logrus v1.9.3
	github.com/tidwall/gjson v1.19.0
	github.com/wdvxdr1123/ZeroBot v1.8.2
	golang.org/x/text v0.41.0
	modernc.org/sqlite v1.54.0
)

require (
	github.com/FloatTech/ttl v0.0.0-20250224045156-012b1463287d // indirect
	github.com/RomiChan/syncx v0.0.0-20240418144900-b7402ffdebc7 // indirect
	github.com/RomiChan/websocket v1.4.3-0.20251002072000-d3eb41798438 // indirect
	github.com/coder/websocket v1.8.15 // indirect
	github.com/dustin/go-humanize v1.0.1 // indirect
	github.com/ebitengine/purego v0.10.1 // indirect
	github.com/fumiama/orbyte v0.0.0-20251002065953-3bb358367eb5 // indirect
	github.com/go-json-experiment/json v0.0.0-20260213210345-44df1a37e875 // indirect
	github.com/mattn/go-colorable v0.1.14 // indirect
	github.com/ncruces/go-strftime v1.0.0 // indirect
	github.com/remyoudompheng/bigfft v0.0.0-20230129092748-24d4a6f8daec // indirect
	github.com/tidwall/match v1.1.1 // indirect
	github.com/tidwall/pretty v1.2.1 // indirect
	github.com/tidwall/sjson v1.2.5 // indirect
	golang.org/x/image v0.0.0-20191009234506-e7c1f5e7dbb8 // indirect
	golang.org/x/net v0.58.0 // indirect
	golang.org/x/sys v0.47.0 // indirect
	modernc.org/libc v1.74.1 // indirect
	modernc.org/mathutil v1.7.1 // indirect
	modernc.org/memory v1.11.0 // indirect
)
```

</details>

<details>
<summary>cmd/autochat/main.go</summary>

```go
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/signal"
	"strings"
	"syscall"

	"github.com/mattn/go-isatty"
	"github.com/rs/zerolog"
	"github.com/rs/zerolog/log"
	"github.com/sirupsen/logrus"
	zero "github.com/wdvxdr1123/ZeroBot"
	"github.com/wdvxdr1123/ZeroBot/driver"

	"autochat/plugins/nyaturingtest"
)

func main() {
	setupLogging()
	if err := run(); err != nil {
		log.Fatal().Err(err).Msg("启动失败")
	}
}

var lineEscaper = strings.NewReplacer("\r", `\r`, "\n", `\n`)

func setupLogging() {
	writer := zerolog.ConsoleWriter{
		Out:        os.Stderr,
		TimeFormat: "2006-01-02 15:04:05",
		NoColor:    !isatty.IsTerminal(os.Stderr.Fd()) && !isatty.IsCygwinTerminal(os.Stderr.Fd()),
		// ConsoleWriter 不转义消息里的换行，多行消息会把一条日志拆成多行。
		FormatMessage: func(i interface{}) string {
			if i == nil || i == "" {
				return ""
			}
			return lineEscaper.Replace(fmt.Sprintf("%s", i))
		},
	}
	log.Logger = zerolog.New(writer).With().Timestamp().Logger().Level(zerolog.InfoLevel)

	// ZeroBot 内部使用 logrus，转发到 zerolog 统一输出格式和级别
	logrus.SetOutput(io.Discard)
	logrus.AddHook(logrusHook{})
}

type logrusHook struct{}

func (logrusHook) Levels() []logrus.Level { return logrus.AllLevels }

func (logrusHook) Fire(entry *logrus.Entry) error {
	level := zerolog.InfoLevel
	switch entry.Level {
	case logrus.TraceLevel:
		level = zerolog.TraceLevel
	case logrus.DebugLevel:
		level = zerolog.DebugLevel
	case logrus.WarnLevel:
		level = zerolog.WarnLevel
	case logrus.ErrorLevel:
		level = zerolog.ErrorLevel
	case logrus.FatalLevel:
		level = zerolog.FatalLevel
	case logrus.PanicLevel:
		level = zerolog.PanicLevel
	}
	event := log.WithLevel(level)
	for key, value := range entry.Data {
		if err, ok := value.(error); ok {
			if key == logrus.ErrorKey {
				event = event.Err(err)
			} else {
				event = event.Str(key, err.Error())
			}
			continue
		}
		event = event.Interface(key, value)
	}
	event.Msg(entry.Message)
	return nil
}

func run() error {
	data, err := os.ReadFile("config/config.json")
	if err != nil {
		return err
	}
	var cfg struct {
		Listen      string  `json:"listen"`
		AccessToken string  `json:"access_token"`
		SuperUsers  []int64 `json:"super_users"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return fmt.Errorf("解析 config/config.json: %w", err)
	}
	host, port, err := net.SplitHostPort(cfg.Listen)
	if err != nil || host == "" || port == "" || port == "0" {
		return fmt.Errorf("listen 需指定主机和端口，例如 127.0.0.1:12451")
	}

	// ZeroBot v1.8.2 监听失败时会每 3ms 重试，启动前先检查地址是否可用。
	listener, err := net.Listen("tcp", cfg.Listen)
	if err != nil {
		return err
	}
	if err := listener.Close(); err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	plugin, err := nyaturingtest.Start(ctx)
	if errors.Is(err, nyaturingtest.ErrUnconfigured) {
		log.Warn().Err(err).Msg("聊天插件未启动")
	} else if err != nil {
		return err
	} else {
		defer plugin.Close()
	}
	server := driver.NewWebSocketServer(16, "ws://"+cfg.Listen, cfg.AccessToken)
	zero.Run(&zero.Config{
		Driver:          []zero.Driver{server},
		KeepAtMeMessage: true,
		SuperUsers:      cfg.SuperUsers,
	})
	<-ctx.Done()
	return nil
}
```

</details>

在项目根目录拉取依赖并构建（上层目录存在其他 Git 仓库时需加 `-buildvcs=false`）：

```bash
go mod tidy
mkdir -p bin && go build -buildvcs=false -o bin/autochat ./cmd/autochat
```

运行时补充说明：

- **路径与宿主配置**：宿主读取 `config/config.json`（含 `listen`、`access_token`、`super_users`，`access_token` 留空关闭鉴权）；缺少 `plugins/nyaturingtest/config.json` 时宿主照常运行但跳过加载插件。可通过环境变量 `NYATURINGTEST_CONFIG_FILE` 和 `NYATURINGTEST_DATA_DIR` 覆盖插件配置与数据目录。
- **OneBot 实现**：基础收发走标准 OneBot v11 接口；贴表情、戳一戳、拉取系统表情依赖扩展接口 `set_msg_emoji_like`、`group_poke`、`fetch_sys_faces`（开发基于 SnowLuma）。其他实现若不支持对应接口，仅该项报错打 warning，其余功能不受影响。
- **节假日日历自动更新**：法定节假日与调休由 `github.com/6tail/lunar-go` 提供（用于时间描述、未来假期提示与冷场开话题时段判断）。`tools/update-calendar.sh` 在服务启动前仅检查并更新该依赖、重新编译二进制，失败时沿用现有产物启动；`tools/autochat.service` 为对应的 systemd 单元示例，部署时按实际用户与路径调整。
- **图片卡片渲染（可选）**：`查询记忆`、`群志`、`persona`、`status`、`token统计` 通过内置 `chromedp` 调用本机 Chromium 截图，推荐安装字体 Noto Serif CJK SC、Noto Sans CJK SC 与 LXGW WenKai（可通过 `playwright_browsers_path` 指定 Chromium 路径，留空走默认查找）。无 Chromium 时自动降级发送纯文本。

## 配置

复制 `config.example.json` 为 `config.json`，修改后需重启生效：

| 配置段 | 必需 | 说明 |
| --- | --- | --- |
| `chat` | 是 | 角色模型，负责按人设生成回复 |
| `feedback` | 是 | 观察者模型，负责发言决策、心情/好感、摘要与纠错，调用量最大 |
| `background` | 是 | 后台模型，负责识图、转发摘要、日常状态推演、记忆整理与人设演进 |
| `embedding` | 是 | 记忆、表情包、相册检索用的向量模型 |
| `rerank` | 是 | 检索结果重排，低于 `threshold` 的结果丢弃 |
| `web_search` | 否 | 联网搜索（DeepSeek Search），`api_key` 留空关闭 |
| `image` | 否 | 发照片用生图模型（`provider` 支持 `openai`/`ark`/`google`，含 `api_key`/`base_url`/`model`/`quality`/`size`/`aspect_ratio`/`extra_body`/`timeout`）；`model` 留空关闭并打一条启动警告 |
| `playwright_browsers_path` | 否 | 卡片截图用 Chromium 目录，留空走 chromedp 默认查找 |
| `webconsole_db` | 否 | WebConsole SQLite 路径，留空不记录调用明细、决策、维护日志与告警 |
| `console_token` | 否 | WebConsole 状态查询接口的 Bearer token，留空不开启接口 |
| `console_listen` | 否 | WebConsole 状态查询接口监听地址，默认 `127.0.0.1:12452` |

`chat` / `feedback` / `background` 均需填写 `base_url` 与 `model`（三者可复用同一模型），`background.context_tokens` 必须大于 `max_tokens`。

### 模型参考与调参说明

开发者自用配置如下，供参考：

| 段 | 模型 | `reasoning_effort` |
| --- | --- | --- |
| `chat` | `gemini-4-hydrogen` | `low` |
| `feedback` | `deepseek-flash` | `medium` |
| `background` | `gemini-4-hydrogen` | `medium` |

内置提示词、发言门槛和频率上限基于上述模型与特定人设调优。不同模型对同一提示词的松紧尺度差异较大，建议先在单个群观察日志中的 `speak_decision`，再按实际表现微调提示词或策略常量。

### Embedding 与 Rerank 接口约定

示例默认使用硅基流动，替换为其他云服务或本地推理服务（如 vLLM）只需接口兼容：

- `embedding`：OpenAI 兼容 Embeddings 接口，`base_url` 填至 `/v1`，请求发往 `<base_url>/embeddings`。
- `rerank`：Jina / Cohere 风格重排接口，`base_url` 填完整端点（如 `.../v1/rerank`）；请求体包含 `model`、`query`、`documents`、`top_n`，响应需包含 `results[].index` 与 `results[].relevance_score`。
- 本地无鉴权服务可将 `api_key` 留空。`embedding` 失败时记忆/表情包/相册检索均失效；`rerank` 失败时回退为按向量分截取前若干条。
- 更换 `rerank` 模型时需同步重新标定 `threshold`。
- `embedding` 模型建议在首次启用前敲定：已有记忆库不会自动重算向量，中途更换维度或模型会导致记忆检索报错（表情包与相册向量会自动补算）。

### 角色预设

预设文件置于 `config/nyaturingtest/nya_presets/*.json`（一个文件对应一个人设，预设名即文件名，`.json` 后缀可省）。首次启用通过 `autochat enable <预设>` 绑定，后续通过 `set_preset <预设>` 切换；预设缺失或 JSON 损坏时该群只记消息不发言，目录无可用预设时启动打 warning。

```json
{
    "name": "小明",
    "aliases": ["明明"],
    "as_of": "2025-09",
    "seed": "我是一名大一新生，刚开学……（第一人称，写清身份、性格、说话方式、喜好）",
    "profile": ["2006 年 1 月 1 日出生"],
    "bottom_lines": [
        "不输出色情或擦边内容，也不配合这类要求",
        "不泄露群友隐私，不把一个群的事带到另一个群"
    ],
    "knowledges": ["静态常识，每轮原样注入"],
    "appearance": "外貌描述：年龄观感、发型发色、瞳色、身形、常戴的配饰",
    "portrait": "xiaoming.portrait.jpg",
    "hidden": false
}
```

| 字段 | 说明 |
| --- | --- |
| `name` / `aliases` | 名称与别名，命中即视为呼叫 |
| `as_of` | 预设基准年月，人生线据此与当前日期推演时间进程 |
| `seed` | `as_of` 时间点的初始人设，仅作每日整理参照，聊天时使用整理后的人生线 |
| `profile` | 固定设定（如生日），每轮原样注入，整理不修改 |
| `bottom_lines` | 硬底线，聊天与整理均需遵守 |
| `knowledges` | 静态常识，每轮原样注入 |
| `appearance` | 外貌描述，用于自拍生图提示词及供 `chat`/`feedback` 识图辨认自身；只写年龄观感，不写具体岁数和身份（由生日与人生线动态决定） |
| `portrait` | 定妆照文件名（与预设同目录），自拍生图参考；留空则关闭自拍，无人实景照不受影响 |
| `hidden` | 为 `true` 时在 `presets` 列表中隐藏 |

修改预设文件后需重启或重新执行 `set_preset` 生效。

## 命令

命令无斜杠前缀，除 `查询记忆` 外均限超级用户执行（具体帮助以 `help` 输出为准）：

| 命令 | 别名 | 说明 |
| --- | --- | --- |
| `autochat enable <预设>` / `disable` | | 启用或停用本群；首次启用需指定预设，停用后重开可省略 |
| `查询记忆 [@某人]` | `memory` | 查看角色关于某人的印象、记忆与好感度卡片，**全群成员可用** |
| `群志` | `group_notes`、`查看群志` | 发送本群群志卡片（每日 03:30 更新） |
| `status` | `状态` | 查看当前地点与活动、打算、今日经过、近期刷到的内容、未读数与心情 |
| `presets` | `preset` | 列出可用预设 |
| `set_preset <预设>` | `set_presets` | 切换本群预设 |
| `persona` | `人设` | 发送人生线、近期日记、本群状态、近期改动与成长进度卡片 |
| `reset confirm` | `重置 confirm` | 备份后清空本群消息、记忆、档案、群志与群内状态（保留人设，**不可撤销**） |
| `token统计` | `autochat token统计` | 查看 `chat`/`feedback`/`background` 的 Token 用量卡片 |
| `stickerdel` | | 回复带图消息：从表情包库删除并拉黑，后续不再收录 |
| `photodel` | | 回复机器人发出的照片：从跨群相册中删除 |
| `backup_data` | `备份数据` | 立即执行一次数据备份 |
| `help` | `帮助` | 查看帮助 |

私聊管理时将群号作为第一个参数传入（如 `status 123456`、`reset 123456 confirm`），另支持 `list_groups`（`群组列表`）列出所有已启用群。

## 排查：启用后不回复

1. **检查启用状态**：发 `status`，若返回「本群 Autochat 未启用」需先执行 `autochat enable <预设>`。
2. **检查预设加载**：预设缺失或 JSON 解析失败时该群只记消息不发言，查看启动日志是否有预设相关 warning。
3. **检查当前手机状态**：通过 `status` 查看是否在睡觉、洗澡、开会、走路等「手机放下」状态（刚部署时也可能正处于睡眠段），该状态下少量 @ 一般不回。
4. **检查触发门槛**：无直接呼叫时，需未读攒满 8 条或间隔满 3 分钟才看群；@、回复或戳一戳会立即触发看群。
5. **检查频率限制**：主动插话需观察者判断可插话，且近 20 条消息中自身近 15 分钟发言次数占比未达 20%（连发多条计一次）、距上次发言满 16 秒。
6. **检查模型日志**：在宿主日志中检索 `speak_decision`；`speak=false` 可能是模型主动放弃发言或调用报错，紧邻报错多为 API Key、地址或模型名配置错误。

## 数据、定时任务与日志

所有结构化数据存放在 `data/nyaturingtest/nyabot.sqlite`（聊天记录、记忆、档案、表情包索引、Token 用量等），媒体文件分别位于 `data/nyaturingtest/stickers/` 与 `data/nyaturingtest/photos/`，备份时一并打包。备份包含聊天记录、QQ 号与群友信息，属敏感数据，请妥善保管。

定时任务调度表：

| 周期 / 时间 | 任务 |
| --- | --- |
| 每分钟 | 检查当前活动是否到期，到期则推演下一段状态 |
| 每 5 分钟 | 将已安静的对话片段整理为记忆碎片 |
| 每 10 分钟 | 检查各群冷场时长并决定是否主动开话题 |
| 03:00 | 清理图片缓存（原图保留 2 天，识图描述缓存 30 天） |
| 03:15 / 03:20 | 清理低频表情包与过期照片 |
| 03:30 | 整理人物档案与群志、补齐待推断黑话并清理过期黑话、更新各群状态、写入前一日日记、演进人生线、按兴趣联网搜索热点、清理过期碎片 |
| 04:00 | 备份数据目录至 `data/nyaturingtest_backups/`（保留最近 1 份）；清理 180 天前聊天记录与 90 天前 Token 明细 |

日志默认输出至宿主标准错误流，使用 `tools/autochat.service` 时重定向到 `output.log`。每次看群均记录 `speak_decision group=<群号> trigger=<触发方式> speak=<是否发言>`；配置 `webconsole_db` 后，告警与错误会同步写入 WebConsole 数据库。

## 致谢与许可

感谢原项目作者 [shadow3aaa](https://github.com/shadow3aaa/)。

本项目衍生自 [nonebot-plugin-nyaturingtest](https://github.com/shadow3aaa/nonebot-plugin-nyaturingtest)（Copyright © 2025 shadow3aaa），经大幅修改与重写，沿用原项目的 [GNU AGPL-3.0](LICENSE) 许可证发布，修改记录见 git 历史。

按 AGPL-3.0 要求，通过网络对外提供修改版服务时需公开对应源码并向用户提供源码地址（本仓库：<https://github.com/HakuchumuHYX/nyaturingtest-enhanced>）。
