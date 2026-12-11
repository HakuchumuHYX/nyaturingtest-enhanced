"""看懂一张图：整成模型能收的负载，普通图写描述、表情包打标，描述按 digest 缓存。"""

import asyncio
import base64
import hashlib
import io
import math
import os
import time
from dataclasses import dataclass

import anyio
from nonebot import logger, require
from nonebot.utils import run_sync
from PIL import Image

from ..config import IMAGE_CACHE_DIR
from ..llm import VisionInput, background_client
from ..metrics import error_text, log_event
from ..prompts import (
    STICKER_TAGS,
    get_image_caption_prompt,
    get_sticker_caption_prompt,
)

require("nonebot_plugin_apscheduler")
from nonebot_plugin_apscheduler import scheduler  # noqa: E402  必须在 require 之后导入

MAX_IMAGE_PIXELS = 4096 * 4096
MAX_IMAGE_SIDE = 1280
# 描述缓存命中续租，30 天没被命中才删
CAPTION_RETENTION_SECONDS = 30 * 24 * 3600
CAPTION_CHARS = 120
_CAPTION_SEMAPHORE = asyncio.Semaphore(4)
STICKER_MAX_TAGS = 3
# 表情包动图最多取 GRID_SIDE × GRID_SIDE 帧拼图；每格边长、格间距
GRID_SIDE = 3
GRID_CELL = 320
GRID_GAP = 4


def _caption_path(digest: str):
    return IMAGE_CACHE_DIR.joinpath("caption", f"{digest}.txt")


async def cached_caption(digest: str) -> str | None:
    """查描述缓存；命中就刷新文件时间续租。"""

    path = _caption_path(digest)
    if not digest or not path.exists():
        return None
    try:
        async with await anyio.open_file(path, encoding="utf-8") as f:
            caption = await f.read()
        os.utime(path)
    except Exception as e:
        logger.warning(f"读取图片描述缓存失败: {error_text(e)}")
        return None
    return caption or None


def _clean_caption(raw) -> str:
    # 方括号会和消息里的标记混在一起
    text = str(raw or "")
    return " ".join(text.replace("[", "【").replace("]", "】").split())[:CAPTION_CHARS]


@dataclass(frozen=True)
class StickerCaption:
    # 表情、动作、语气、配字；挑图的向量只按这段算
    reaction: str
    # 外观，不含角色名
    subject: str
    tags: list[str]
    keep: bool

    @property
    def caption(self) -> str:
        return join_sticker_caption(self.reaction, self.subject)


def join_sticker_caption(reaction: str, subject: str) -> str:
    """写进消息的表情包描述：反应在前、外观在后，顺序由这里定，不靠模型。"""

    return f"{reaction}；{subject}" if subject else reaction


async def _write_caption(digest: str, caption: str) -> None:
    path = _caption_path(digest)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        async with await anyio.open_file(path, "w", encoding="utf-8") as f:
            await f.write(caption)
    except Exception as e:
        logger.warning(f"写入图片描述缓存失败: {error_text(e)}")


def forget_caption(digest: str) -> None:
    """删掉一张图的描述缓存；stickerdel 删坏图时连描述一起清，下次见到重新看。"""

    try:
        _caption_path(digest).unlink(missing_ok=True)
    except Exception as e:
        logger.warning(f"删除图片描述缓存失败: {error_text(e)}")


def _log_caption(session_id: str, ok: bool, started_at: float) -> None:
    log_event(
        "image_caption",
        "DEBUG",
        session_id=session_id,
        outcome="ok" if ok else "failed",
        latency_ms=int((time.perf_counter() - started_at) * 1000),
    )


async def caption_image(vision_input: VisionInput, session_id: str) -> str:
    """单独看一张普通图片写描述并缓存；失败返回空串。表情包走 caption_sticker。

    描述只写图本身、和发图的人与上下文无关，所以能按内容跨消息、跨群复用。
    """

    started_at = time.perf_counter()
    async with _CAPTION_SEMAPHORE:
        parsed = await background_client.generate_json(
            get_image_caption_prompt(),
            session_id=session_id,
            images=[vision_input],
        )
    caption = _clean_caption(parsed.get("caption") if parsed else "")
    if caption and vision_input.digest:
        await _write_caption(vision_input.digest, caption)
    _log_caption(session_id, bool(caption), started_at)
    return caption


async def caption_sticker(
    image_bytes: bytes, ref_id: str, session_id: str
) -> StickerCaption | None:
    """看一张表情包（动图拼九宫格）、打标并缓存描述；失败返回 None。"""

    started_at = time.perf_counter()
    vision_input = await sticker_vision_input(image_bytes, ref_id)
    result = await describe_sticker(vision_input, session_id) if vision_input else None
    if result is not None:
        await _write_caption(vision_input.digest, result.caption)
    _log_caption(session_id, result is not None, started_at)
    return result


async def describe_sticker(
    vision_input: VisionInput, session_id: str
) -> StickerCaption | None:
    """看一张表情包；模型没给出可用结果时返回 None。"""

    async with _CAPTION_SEMAPHORE:
        parsed = await background_client.generate_json(
            get_sticker_caption_prompt(),
            session_id=session_id,
            images=[vision_input],
        )
    if parsed is None:
        return None
    reaction = _clean_caption(parsed.get("reaction"))
    if not reaction:
        return None
    raw_tags = parsed.get("tags")
    if not isinstance(raw_tags, list):
        raw_tags = []
    tags = list(dict.fromkeys(tag for tag in raw_tags if tag in STICKER_TAGS))
    tags = tags[:STICKER_MAX_TAGS]
    return StickerCaption(
        reaction=reaction,
        subject=_clean_caption(parsed.get("subject")),
        tags=tags,
        keep=parsed.get("keep") is True and bool(tags),
    )


async def sticker_vision_input(image_bytes: bytes, ref_id: str) -> VisionInput | None:
    """看表情包用的图：动图拼九宫格，静图照常压缩。Chat 附的原图仍是第一帧，不走这里。"""

    payload = await _sticker_grid_payload(image_bytes)
    if payload is None:
        payload = await prepare_payload(image_bytes)
    if not payload:
        return None
    payload_bytes, image_format = payload
    encoded = base64.b64encode(payload_bytes).decode("utf-8")
    return VisionInput(
        ref_id=ref_id,
        data_url=f"data:image/{image_format};base64,{encoded}",
        is_sticker=True,
        digest=hashlib.sha1(image_bytes).hexdigest(),
    )


@run_sync
def _sticker_grid_payload(image_bytes: bytes) -> tuple[bytes, str] | None:
    """动图均匀取最多 9 帧，按时间从左到右、从上到下拼成 JPEG。

    静图和拼图失败都返回 None，调用方退回只看第一帧。
    上游不收 GIF，而很多动图第一帧还没做出表情。
    """

    try:
        image = Image.open(io.BytesIO(image_bytes))
        frame_count = getattr(image, "n_frames", 1)
        if frame_count < 2:
            return None
        if image.width * image.height > MAX_IMAGE_PIXELS:
            logger.warning(f"拒绝像素过大的图片: {image.width}x{image.height}")
            return None
        count = min(frame_count, GRID_SIDE * GRID_SIDE)
        indices = [round(i * (frame_count - 1) / (count - 1)) for i in range(count)]
        # 不足 9 帧时排成接近正方形，免得空出大片格子
        columns = math.ceil(math.sqrt(count))
        rows = math.ceil(count / columns)
        step = GRID_CELL + GRID_GAP
        sheet = Image.new(
            "RGB", (columns * step - GRID_GAP, rows * step - GRID_GAP), (200, 200, 200)
        )
        for slot, index in enumerate(indices):
            image.seek(index)
            frame = image.convert("RGBA")
            frame.thumbnail((GRID_CELL, GRID_CELL), Image.Resampling.LANCZOS)
            # 透明底铺白，不然转 RGB 后是黑底
            cell = Image.new("RGB", (GRID_CELL, GRID_CELL), (255, 255, 255))
            cell.paste(
                frame,
                ((GRID_CELL - frame.width) // 2, (GRID_CELL - frame.height) // 2),
                frame,
            )
            sheet.paste(cell, ((slot % columns) * step, (slot // columns) * step))
        output = io.BytesIO()
        sheet.save(output, format="JPEG", quality=90)
        return output.getvalue(), "jpeg"
    except Exception as exc:
        logger.warning(f"动图拼九宫格失败: {error_text(exc)}")
        return None


@run_sync
def prepare_payload(image_bytes: bytes) -> tuple[bytes, str] | None:
    """校验、缩放并转码图片，产出可直接发送的 data URL 负载。"""

    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.width * image.height > MAX_IMAGE_PIXELS:
            logger.warning(f"拒绝像素过大的图片: {image.width}x{image.height}")
            return None
        raw_format = (image.format or "JPEG").lower()
        if raw_format == "jpg":
            raw_format = "jpeg"
        # 动图只取第一帧：上游只接受 JPG/PNG/WebP，原样透传 GIF 会让整轮请求 400。
        # 只有 GIF/WebP 这类多帧插件才有 is_animated，JPEG 上这个属性不存在
        if getattr(image, "is_animated", False):
            image.seek(0)

        w, h = image.size
        if max(w, h) > MAX_IMAGE_SIDE:
            ratio = MAX_IMAGE_SIDE / max(w, h)
            image = image.resize(
                (max(1, int(w * ratio)), max(1, int(h * ratio))),
                Image.Resampling.LANCZOS,
            )

        output = io.BytesIO()
        if raw_format == "png":
            if image.mode not in {"RGB", "RGBA", "L", "LA"}:
                image = image.convert("RGBA")
            image.save(output, format="PNG", optimize=True)
            return output.getvalue(), "png"

        if image.mode != "RGB":
            image = image.convert("RGB")
        image.save(output, format="JPEG", quality=90)
        return output.getvalue(), "jpeg"
    except Exception as exc:
        logger.warning(f"图片预处理失败: {error_text(exc)}")
        return None


@run_sync
def _clean_old_caption_caches_sync():
    """清理过期的描述缓存（30 天没被命中）。"""

    try:
        now = time.time()
        cache_dir = IMAGE_CACHE_DIR.joinpath("caption")
        if not cache_dir.exists():
            return
        count = 0
        for file_path in cache_dir.iterdir():
            if file_path.is_file() and (
                now - file_path.stat().st_mtime > CAPTION_RETENTION_SECONDS
            ):
                try:
                    file_path.unlink()
                    count += 1
                except Exception as e:
                    logger.warning(f"删除过期图片缓存失败 {file_path}: {error_text(e)}")
        if count > 0:
            logger.info(f"清理了 {count} 个过期的图片缓存文件（caption）")
    except Exception as e:
        logger.warning(f"清理图片缓存任务执行异常: {error_text(e)}")


def setup_caption_cache_job():
    scheduler.add_job(
        _clean_old_caption_caches_sync,
        "cron",
        hour=3,
        minute=0,
        id="nyabot_caption_cache_cleanup",
        replace_existing=True,
    )
