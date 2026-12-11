"""她自己的时间线：现在在做什么、一段过完定下一段、放下手机时被叫到、最近几晚几点睡。

一个预设一份，所有群共用：她是一个人，在 A 群说去开组会了，B 群也不能还在水。
一次只定眼下这一段，每段都从上一段接着走，不在一天开始时排好。状态只在这几种时候变：
到点（due）、聊天时她自己定了（chat）、away 时被叫到并拿起了手机（called）、启动或断了很久（start）。
状态里只有她自己的生活（可以有她身边的人，不能有群友和群里的事）：被叫到时不给群名，状态模型只看她开口的时间、不看说了什么。
能看到聊天内容的只有 Chat，所以聊天要改她接下来做什么走 Chat 的 status。
每段带着她在哪个城市和坐标：她会回家、出去玩，天气跟着她走。城市由状态模型或 Chat 给，不填就是没换。
"""

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

from nonebot import logger, require

require("nonebot_plugin_apscheduler")
from nonebot_plugin_apscheduler import scheduler  # noqa: E402  必须在 require 之后导入

from ..chat.groups import is_shutting_down, sessions  # noqa: E402
from ..external.weather import weather_now  # noqa: E402
from ..llm import background_client  # noqa: E402
from ..memory.vector import rerank  # noqa: E402
from ..metrics import log_event  # noqa: E402
from ..prompts import (  # noqa: E402
    PRESETS,
    diary_line,
    get_status_called_prompt,
    get_status_prompt,
    get_time_description,
    segment_line,
)
from ..storage.db import (  # noqa: E402
    load_life_text,
    load_persona_status,
    save_persona_status,
    self_speak_times,
)

MODES = ("free", "busy", "away")
CHECK_INTERVAL_SECONDS = 60
# 一段的长短由模型定，这里只挡离谱的值；睡觉也是一段，所以上限要够一整晚
MIN_MINUTES = 10
MAX_MINUTES = 720
DOING_CHARS = 40
FEELING_CHARS = 20
CITY_CHARS = 20
# 模型失败或输出无效时，原状态先延长这么久再定
RETRY_MINUTES = 10
# 到点后过了这么久才定下一段，说明服务停过，要告诉模型中间断了多久
GAP_NOTE_MINUTES = 30
# 被叫到时最多这么久问一次状态模型；节流期间攒下的到点一起问
CALL_THROTTLE = timedelta(minutes=10)
# 给状态模型看的：几天日记、几晚睡眠概览；开口情况按两个窗口比，看得出聊天是热起来还是冷下去
# 只给最近几天：一周的日记摆在面前，它会照着过成同一天；精确分钟摆在面前，作息会锁死在同一个点
STATUS_DIARY_DAYS = 3
STATUS_NIGHTS_DAYS = 3
CHAT_ACTIVITY_WINDOW = timedelta(minutes=30)
# 时间线写进日记后只留最近这么久；还没写日记的那几天整段留着
TIMELINE_KEEP = timedelta(hours=18)
NIGHTS_KEEP = 7
# 给 Chat 的刷到的东西：和这段聊天沾边的最多几条
FEED_CHAT_K = 2
# /status 文字版只列今天最近几段，全天放不下一条消息
STATUS_TODAY_SHOWN = 3

SOURCE_DUE = "due"
SOURCE_CHAT = "chat"
SOURCE_CALLED = "called"
SOURCE_START = "start"


@dataclass
class PersonaStatus:
    preset: str
    # 每段 {"start", "mode", "doing", "sleep", "source", "city", "lat", "lon"}，可选 "feeling"，最后一段是现在
    timeline: list[dict] = field(default_factory=list)
    until: datetime = datetime.min
    # 每晚 {"sleep", "wake"}，还没醒时 wake 为 None
    nights: list[dict] = field(default_factory=list)
    # 每天 {"day": "YYYY-MM-DD", "text"}，只由每日整理写
    diary: list[dict] = field(default_factory=list)
    diary_until: date | None = None
    # 接下来几天的打算、最近几天刷到的东西，只由每日整理写
    plan: str = ""
    feed: list[dict] = field(default_factory=list)
    # 每次改状态加一；调模型前记下，回来时变了说明这期间她聊天时自己定了，以她定的为准
    version: int = 0
    deciding: asyncio.Task | None = None
    # 这次放下手机以来叫她的消息，问过的条数，上次问的时间
    calls: list[str] = field(default_factory=list)
    calls_asked: int = 0
    last_call_ask: datetime = datetime.min
    call_task: asyncio.Task | None = None
    save_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def current(self) -> dict | None:
        return self.timeline[-1] if self.timeline else None

    @property
    def away(self) -> bool:
        return self.current is not None and self.current["mode"] == "away"


_statuses: dict[str, PersonaStatus] = {}


def get_status(preset: str) -> PersonaStatus | None:
    return _statuses.get(preset)


def is_away(preset: str) -> bool:
    status = _statuses.get(preset)
    return status is not None and status.away


def is_glancing(preset: str) -> bool:
    """现在这一段是被叫起来看手机：只看最新的，不爬楼。"""

    status = _statuses.get(preset)
    return status is not None and status.current is not None and status.current["source"] == SOURCE_CALLED


async def _load(preset: str) -> PersonaStatus:
    status = _statuses.get(preset)
    if status is not None:
        return status
    status = PersonaStatus(preset=preset)
    data = await load_persona_status(preset)
    if data is not None:
        status.timeline = data["timeline"]
        status.until = data["until"] or datetime.min
        status.nights = data["nights"]
        status.diary = data["diary"]
        status.diary_until = data["diary_until"]
        status.plan = data["plan"]
        status.feed = data["feed"]
    # await 期间可能已经有别的调用载入过
    return _statuses.setdefault(preset, status)


# ---------- 给提示词的文字 ----------


def _segment_end(status: PersonaStatus, index: int) -> datetime:
    following = status.timeline[index + 1 :]
    return following[0]["start"] if following else status.until


def _timeline_lines(status: PersonaStatus) -> list[str]:
    """从上一次睡下开始的各段，最后一段是现在。

    只给最近十几段时，一段二三十分钟，到傍晚上午的事就掉出去了：上午取过的快递，晚上又去取一次。
    """

    sleeps = [index for index, segment in enumerate(status.timeline[:-1]) if segment["sleep"]]
    start = sleeps[-1] if sleeps else 0
    lines = []
    for index in range(start, len(status.timeline)):
        segment = status.timeline[index]
        previous = status.timeline[index - 1] if index > start else None
        if index == len(status.timeline) - 1:
            lines.append(f"{segment_line(segment, None, previous)}（原定到 {status.until:%H:%M}）")
        else:
            lines.append(segment_line(segment, _segment_end(status, index), previous))
    return lines


def _rough_time(moment: datetime) -> str:
    if moment.minute < 15:
        return f"{moment.hour}点左右"
    if moment.minute < 45:
        return f"{moment.hour}点半左右"
    return f"{(moment.hour + 1) % 24}点左右"


def _night_lines(status: PersonaStatus) -> list[str]:
    """只给状态模型看最近几晚有没有熬夜或缺觉，不喂精确分钟以免把入睡点锁死。"""

    recent = status.nights[-STATUS_NIGHTS_DAYS:]
    if not recent:
        return []
    notable = []
    for night in recent:
        sleep, wake = night["sleep"], night["wake"]
        if wake is None:
            notable.append(f"{sleep:%m-%d} {_rough_time(sleep)}睡，还在睡")
            continue
        hours = round((wake - sleep).total_seconds() / 1800) / 2
        if sleep.hour < 6 or hours < 7.0:
            notable.append(f"{sleep:%m-%d} {_rough_time(sleep)}睡，睡了约 {hours:g} 小时")
    if not notable:
        return [f"近 {len(recent)} 晚睡眠充足"]
    if len(notable) < len(recent):
        notable.append("其余几晚睡眠充足")
    return notable


def recent_diary(preset: str, days: int, *, since: date | None = None) -> list[str]:
    status = _statuses.get(preset)
    if not status:
        return []
    entries = status.diary[-days:]
    if since is not None:
        cutoff = since.isoformat()
        since_entries = [entry for entry in status.diary if entry["day"] >= cutoff]
        if len(since_entries) > len(entries):
            entries = since_entries
    return [diary_line(entry) for entry in entries]


def recent_plan(preset: str) -> str:
    status = _statuses.get(preset)
    return status.plan if status else ""


def recent_feed(preset: str) -> list[str]:
    status = _statuses.get(preset)
    return [diary_line(entry) for entry in status.feed] if status else []


async def current_weather(preset: str) -> str:
    """她现在所在城市的天气；还没定过状态或取不到返回空串。"""

    status = _statuses.get(preset)
    if status is None or status.current is None:
        return ""
    current = status.current
    return await weather_now(current["city"], current["lat"], current["lon"])


async def feed_candidates(preset: str, queries: list[str]) -> list[str]:
    """刷到的东西里和这段聊天沾边的，给 Chat；和相册一样话题碰到才想起，每轮都给她会反复提。

    一共十几条，不做向量召回，直接重排；第一条 query 是最新的消息。
    """

    feed = recent_feed(preset)
    if not feed or not queries:
        return []
    # 重排失败就这轮不给
    return [feed[index] for index, _ in await rerank(queries[0], feed) or []][:FEED_CHAT_K]


def _just_back(status: PersonaStatus, last_look: datetime) -> str:
    """上次看这个群之后才结束的最近一段 away：她放下手机时这个群还没看过，回来第一眼要知道自己刚干嘛去了。"""

    for index in range(len(status.timeline) - 2, -1, -1):
        segment = status.timeline[index]
        end = _segment_end(status, index)
        if end <= last_look:
            return ""
        if segment["mode"] == "away":
            return segment_line(segment, end)
    return ""


def describe_now(preset: str, last_look: datetime) -> str:
    """Feedback / Chat / 主动话题里的 now：现在这一段；这个群还没在她回来后看过时，带上刚结束的那段 away。"""

    status = _statuses.get(preset)
    if status is None or status.current is None:
        return ""
    now = f"{segment_line(status.current, None)}，大概到 {status.until:%H:%M}"
    back = _just_back(status, last_look)
    return f"刚结束：{back}；现在：{now}" if back else now


def today_segments(preset: str) -> list[tuple[dict, datetime]]:
    """今天醒来以后的各段和各自的结束时间（还没醒过就是今天 0 点以后的），不含现在这一段。"""

    status = _statuses.get(preset)
    if status is None:
        return []
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    woke = [night["wake"] for night in status.nights if night["wake"] and night["wake"] >= today]
    since = woke[-1] if woke else today
    return [
        (status.timeline[index], _segment_end(status, index))
        for index in range(len(status.timeline) - 1)
        if _segment_end(status, index) > since
    ]


def today_lines(preset: str) -> list[str]:
    segments = today_segments(preset)
    return [
        segment_line(segment, end, segments[index - 1][0] if index else None)
        for index, (segment, end) in enumerate(segments)
    ]


# ---------- 定下一段 ----------


async def _chat_activity(preset: str, now: datetime) -> str:
    """她这会儿在群里说话的情况，只有时间。数开口的分钟而不是条数：一句话拆成几条发时条数会虚高。

    查库不用短时记忆：每群只留 200 条，热闹时撑不满两个窗口。
    """

    times: list[datetime] = []
    for session in list(sessions.values()):
        if session.state.preset == preset and session.state.name:
            since = now - 2 * CHAT_ACTIVITY_WINDOW
            times += await self_speak_times(session.id, session.state.name, since)
    if not times:
        return "这一小时没在群里说话"
    window = int(CHAT_ACTIVITY_WINDOW.total_seconds() // 60)
    recent = {f"{moment:%H:%M}" for moment in times if moment >= now - CHAT_ACTIVITY_WINDOW}
    earlier = {f"{moment:%H:%M}" for moment in times if moment < now - CHAT_ACTIVITY_WINDOW}
    # now 是调用方先取的，查库前她可能又说了一句
    last = max(0, int((now - max(times)).total_seconds() // 60))
    return (
        f"上一句 {last} 分钟前；最近 {window} 分钟里有 {len(recent)} 分钟在说话，"
        f"再往前 {window} 分钟里有 {len(earlier)} 分钟"
    )


def parse_segment(data, need_place: bool = False) -> dict | None:
    """状态模型和 Chat 的 status 字段共用的入口校验；无效返回 None。

    返回 {"mode", "doing", "feeling", "minutes", "sleep", "place"}；place 是 {"city", "lat", "lon"}，没换城市时为 None。
    need_place：还没有任何一段（第一次定状态），必须给出城市。
    """

    if not isinstance(data, dict):
        return None
    place = None
    city = str(data.get("city") or "").strip()
    if city:
        try:
            lat, lon = float(data.get("lat")), float(data.get("lon"))
        except (TypeError, ValueError):
            return None
        # 城市换了、天气没换，比没有天气更糟：坐标不对整段作废
        if len(city) > CITY_CHARS or not (-90 <= lat <= 90 and -180 <= lon <= 180):
            return None
        place = {"city": city, "lat": lat, "lon": lon}
    elif need_place:
        return None
    mode = data.get("mode")
    doing = str(data.get("doing") or "").strip()[:DOING_CHARS]
    feeling = str(data.get("feeling") or "").strip()[:FEELING_CHARS]
    sleep = data.get("sleep") is True
    try:
        minutes = int(data.get("minutes"))
    except (TypeError, ValueError):
        return None
    if mode not in MODES or not doing or (sleep and mode != "away"):
        return None
    return {
        "mode": mode,
        "doing": doing,
        "feeling": feeling,
        "minutes": max(MIN_MINUTES, min(MAX_MINUTES, minutes)),
        "sleep": sleep,
        "place": place,
    }


def _note_night(status: PersonaStatus) -> None:
    """按刚加上的这段维护 nights：被叫起来看一眼又接着睡的算同一晚，起床时间按醒着的第一段算。"""

    segment = status.timeline[-1]
    awake_night = status.nights and status.nights[-1]["wake"] is None
    if segment["sleep"]:
        if not awake_night:
            status.nights = (status.nights + [{"sleep": segment["start"], "wake": None}])[-NIGHTS_KEEP:]
        return
    if awake_night and segment["source"] != SOURCE_CALLED:
        previous = status.timeline[-2] if len(status.timeline) > 1 else segment
        woke_by_call = previous["source"] == SOURCE_CALLED
        status.nights[-1]["wake"] = previous["start"] if woke_by_call else segment["start"]


def _prune(status: PersonaStatus, now: datetime) -> None:
    """写进日记的只留最近 TIMELINE_KEEP；还没写日记的那几天整段留着，日记要用。"""

    keep_after = now - TIMELINE_KEEP
    kept = [
        segment
        for segment in status.timeline[:-1]
        if segment["start"] >= keep_after
        or status.diary_until is None
        or segment["start"].date() > status.diary_until
    ]
    status.timeline = kept + status.timeline[-1:]


def _wake_workers(preset: str) -> None:
    """away 结束了：同一个预设的各群 worker 醒来按未读重新定时，开始补看。"""

    for session in list(sessions.values()):
        if session.state.preset == preset:
            session.new_message_signal.set()


async def _save(status: PersonaStatus) -> None:
    async with status.save_lock:
        await save_persona_status(status.preset, status.timeline, status.until, status.nights)


async def _apply(status: PersonaStatus, segment: dict, source: str, reason: str) -> None:
    """新的一段成为现在。改内存的这几行之间没有 await，和版本号检查一起就不会被别的改动插进来。"""

    now = datetime.now()
    was_away = status.away
    place = segment["place"] or {key: status.current[key] for key in ("city", "lat", "lon")}
    feeling = segment["feeling"]
    entry = {
        "start": now,
        "mode": segment["mode"],
        "doing": segment["doing"],
        "sleep": segment["sleep"],
        "source": source,
        **place,
    }
    if feeling:
        entry["feeling"] = feeling
    status.timeline.append(entry)
    status.until = now + timedelta(minutes=segment["minutes"])
    status.version += 1
    _note_night(status)
    _prune(status, now)
    if was_away != status.away:
        status.calls, status.calls_asked = [], 0
    log_event(
        "status",
        preset=status.preset,
        source=source,
        mode=segment["mode"],
        doing=segment["doing"],
        **({"feeling": feeling} if feeling else {}),
        city=place["city"],
        until=f"{status.until:%m-%d %H:%M}",
        sleep=segment["sleep"],
        reason=reason,
    )
    if was_away and not status.away:
        _wake_workers(status.preset)
    await _save(status)


async def _status_background(status: PersonaStatus, now: datetime) -> dict:
    return {
        "life": await load_life_text(status.preset),
        "diary": [diary_line(entry) for entry in status.diary[-STATUS_DIARY_DAYS:]],
        "plan": status.plan,
        "nights": _night_lines(status),
        "timeline": _timeline_lines(status),
        "chat_activity": await _chat_activity(status.preset, now),
        "time_info": get_time_description(now),
        "weather": await current_weather(status.preset),
        "feed": recent_feed(status.preset),
    }


async def _decide(status: PersonaStatus, source: str) -> None:
    """到点、启动：让状态模型定下一段。"""

    persona = PRESETS.get(status.preset)
    if persona is None:
        return
    version = status.version
    now = datetime.now()
    gap = None
    if status.current is not None and (now - status.until) > timedelta(minutes=GAP_NOTE_MINUTES):
        gap = int((now - status.until).total_seconds() // 60)
    data = await background_client.generate_json(
        get_status_prompt(persona, **await _status_background(status, now), gap_minutes=gap),
        session_id=f"status:{status.preset}",
    )
    if status.version != version:
        log_event("status_discarded", "DEBUG", preset=status.preset, source=source)
        return
    segment = parse_segment(data, need_place=status.current is None)
    if segment is None:
        log_event("status_invalid", "WARNING", preset=status.preset, source=source, data=data)
        status.until = max(status.until, now) + timedelta(minutes=RETRY_MINUTES)
        await _save(status)
        return
    if gap is not None:
        source = SOURCE_START
    await _apply(status, segment, source, str(data.get("reason") or ""))


async def _answer_calls(status: PersonaStatus) -> None:
    """away 时有人叫她：节流到点后把攒下的一起问状态模型，拿不拿起手机由它判断。"""

    while not is_shutting_down():
        wait = (status.last_call_ask + CALL_THROTTLE - datetime.now()).total_seconds()
        if wait > 0:
            await asyncio.sleep(wait)
        if not status.away or len(status.calls) <= status.calls_asked:
            return
        persona = PRESETS.get(status.preset)
        if persona is None:
            return
        status.calls_asked = len(status.calls)
        status.last_call_ask = now = datetime.now()
        version = status.version
        data = await background_client.generate_json(
            get_status_called_prompt(
                persona, **await _status_background(status, now), calls=list(status.calls)
            ),
            session_id=f"status:{status.preset}",
        )
        if status.version != version:
            return
        reason = str(data.get("reason") or "") if isinstance(data, dict) else ""
        segment = parse_segment(data) if isinstance(data, dict) and data.get("pick_up") else None
        if segment is None or segment["mode"] == "away":
            log_event(
                "status_call_ignored",
                preset=status.preset,
                calls=len(status.calls),
                reason=reason or f"invalid: {data}",
            )
            continue
        await _apply(status, segment, SOURCE_CALLED, reason)
        return


def note_call(preset: str, lines: list[str]) -> None:
    """away 时群里有人 @、回复、戳她：记下来交给 _answer_calls；不写是哪个群。"""

    status = _statuses.get(preset)
    if status is None or not status.away or not lines:
        return
    status.calls.extend(lines)
    if status.call_task is None or status.call_task.done():
        status.call_task = asyncio.create_task(_answer_calls(status))
        status.call_task.add_done_callback(_log_task_error)


async def apply_chat_status(preset: str, raw) -> None:
    """Chat 的 status 字段：聊天改变了她接下来要做的事，直接成为新的一段。"""

    status = await _load(preset)
    segment = parse_segment(raw, need_place=status.current is None)
    if segment is None:
        if raw is not None:
            logger.debug(f"Chat 的 status 无效，丢弃: {raw}")
        return
    await _apply(status, segment, SOURCE_CHAT, "聊天时定的")


async def reload_diaries() -> None:
    """每日整理写完日记后同步内存副本，顺带按新的日记水位裁掉时间线。"""

    for status in list(_statuses.values()):
        data = await load_persona_status(status.preset)
        if data is None:
            continue
        status.diary, status.diary_until = data["diary"], data["diary_until"]
        status.plan, status.feed = data["plan"], data["feed"]
        _prune(status, datetime.now())
        await _save(status)


def _log_task_error(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception():
        logger.opt(exception=task.exception()).error("状态任务异常")


async def check_statuses() -> None:
    """每分钟：启用群用到的每个预设，没有状态或这一段到点了就定下一段。"""

    if is_shutting_down():
        return
    presets = {
        session.state.preset for session in list(sessions.values()) if session.state.name
    }
    now = datetime.now()
    for preset in presets:
        status = await _load(preset)
        # 还没定过状态时 until 是 datetime.min；第一次定失败也会被延后 RETRY_MINUTES
        if (status.deciding is not None and not status.deciding.done()) or now < status.until:
            continue
        source = SOURCE_START if status.current is None else SOURCE_DUE
        status.deciding = asyncio.create_task(_decide(status, source))
        status.deciding.add_done_callback(_log_task_error)


def status_text(preset: str) -> list[str]:
    """/status 文字版里的几行：现在在哪、在干嘛、打算，今天最近几段。"""

    status = _statuses.get(preset)
    if status is None or status.current is None:
        return ["现在：还没定"]
    lines = [f"现在：{segment_line(status.current, None)}，到 {status.until:%H:%M}"]
    if status.calls:
        lines.append(f"放下手机以来被叫了 {len(status.calls)} 次")
    if status.plan:
        lines.append(f"打算：{status.plan}")
    today = today_lines(preset)
    if len(today) > STATUS_TODAY_SHOWN:
        lines.append(f"今天醒来以后 {len(today)} 段，最近 {STATUS_TODAY_SHOWN} 段：")
    elif today:
        lines.append("今天：")
    lines.extend(f"- {line}" for line in today[-STATUS_TODAY_SHOWN:])
    return lines


def setup_status_job() -> None:
    # 启动时马上跑一次：没有状态或停服期间到点了的，先定下来
    scheduler.add_job(
        check_statuses,
        "interval",
        seconds=CHECK_INTERVAL_SECONDS,
        id="nyaturingtest_status",
        next_run_time=datetime.now(),
        replace_existing=True,
    )
    logger.info(f"已注册时间线检查: 每 {CHECK_INTERVAL_SECONDS} 秒")
