"""取图：把 QQ 图片下载下来，校验类型和大小，原图缓存 48 小时，压成模型能收的负载。"""

import asyncio
import base64
import hashlib
import re
import time

import anyio
from nonebot import logger, require
from nonebot.utils import run_sync

from ..config import IMAGE_CACHE_DIR
from ..external.http_client import get_http_client
from ..images.vision import prepare_payload
from ..llm import VisionInput
from ..metrics import error_text

require("nonebot_plugin_apscheduler")
from nonebot_plugin_apscheduler import scheduler  # noqa: E402  必须在 require 之后导入

MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_CACHE_KEY_LEN = 128
SAFE_IMAGE_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}
_CACHE_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_IMG_SEMAPHORE = asyncio.Semaphore(3)

# 原图缓存从写入起留 48 小时
RAW_RETENTION_SECONDS = 48 * 3600


def _sanitize_cache_key(key: str) -> str:
    value = str(key or "").strip()
    if not value or len(value) > MAX_CACHE_KEY_LEN:
        return ""
    if "/" in value or "\\" in value or ".." in value or not _CACHE_KEY_RE.match(value):
        return ""
    return value


def _cache_key(url: str, file_unique: str) -> str:
    match = re.search(r"[?&]fileid=([A-Za-z0-9_-]+)", url or "")
    if match:
        return _sanitize_cache_key(match.group(1))
    return _sanitize_cache_key(file_unique)


async def _read_cached(key: str) -> bytes | None:
    path = IMAGE_CACHE_DIR.joinpath("raw", key)
    if not path.exists():
        return None
    try:
        async with await anyio.open_file(path, "rb") as f:
            return await f.read()
    except Exception as e:
        logger.warning(f"读取图片缓存失败: {error_text(e)}")
        return None


async def _write_cached(key: str, data: bytes) -> None:
    path = IMAGE_CACHE_DIR.joinpath("raw", key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        async with await anyio.open_file(path, "wb") as f:
            await f.write(data)
    except Exception as e:
        logger.warning(f"写入图片缓存失败: {error_text(e)}")


async def fetch_image_input(
    url: str,
    file_unique: str,
    *,
    is_sticker: bool,
    ref_id: str,
) -> tuple[str, VisionInput | None, bytes | None]:
    """下载图片并准备原生多模态输入。

    返回 (消息文本占位符, 图片输入, 原始字节)；拿不到图时占位写明原因、后两项为 None。
    原始字节给表情包看图拼九宫格和收进库用：图片输入是压缩过的首帧。
    """

    placeholder = "[表情包]" if is_sticker else "[图片]"
    if not url:
        return ("[无效图片]", None, None)

    async with _IMG_SEMAPHORE:
        try:
            key = _cache_key(url, file_unique)
            image_bytes = await _read_cached(key) if key else None

            if not image_bytes:
                client = get_http_client()
                for attempt in range(2):
                    try:
                        resp = await client.get(url, timeout=10.0)
                        if 400 <= resp.status_code < 500:
                            # 多是链接过期，再下一次还是一样
                            logger.warning(f"下载图片失败: HTTP {resp.status_code}")
                            break
                        resp.raise_for_status()
                        content_type = (
                            (resp.headers.get("content-type") or "")
                            .split(";")[0]
                            .strip()
                            .lower()
                        )
                        if (
                            content_type
                            and content_type not in SAFE_IMAGE_CONTENT_TYPES
                        ):
                            logger.warning(f"拒绝非图片响应: {content_type}")
                            return ("[图片类型不支持]", None, None)
                        if len(resp.content) > MAX_IMAGE_BYTES:
                            logger.warning(f"拒绝过大图片: {len(resp.content)} bytes")
                            return ("[图片过大]", None, None)
                        image_bytes = resp.content
                        break
                    except Exception as e:
                        logger.warning(f"下载图片失败（第 {attempt + 1} 次）: {error_text(e)}")
                        await asyncio.sleep(0.5)
                if image_bytes and key:
                    await _write_cached(key, image_bytes)

            if not image_bytes:
                return ("[图片下载失败]", None, None)

            payload = await prepare_payload(image_bytes)
            if not payload:
                return (placeholder, None, None)
            payload_bytes, image_format = payload
            encoded = base64.b64encode(payload_bytes).decode("utf-8")
            return (
                placeholder,
                VisionInput(
                    ref_id=ref_id,
                    data_url=f"data:image/{image_format};base64,{encoded}",
                    is_sticker=is_sticker,
                    digest=hashlib.sha1(image_bytes).hexdigest(),
                ),
                image_bytes,
            )
        except Exception as e:
            logger.warning(f"处理图片失败，留占位: {error_text(e)}")
            return ("[图片处理出错]", None, None)


@run_sync
def _clean_old_image_caches_sync():
    """清理过期的原图缓存（写入起 48 小时）。"""

    try:
        now = time.time()
        cache_dir = IMAGE_CACHE_DIR.joinpath("raw")
        if not cache_dir.exists():
            return
        count = 0
        for file_path in cache_dir.iterdir():
            if file_path.is_file() and (
                now - file_path.stat().st_mtime > RAW_RETENTION_SECONDS
            ):
                try:
                    file_path.unlink()
                    count += 1
                except Exception as e:
                    logger.warning(f"删除过期图片缓存失败 {file_path}: {error_text(e)}")
        if count > 0:
            logger.info(f"清理了 {count} 个过期的图片缓存文件（raw）")
    except Exception as e:
        logger.warning(f"清理图片缓存任务执行异常: {error_text(e)}")


def setup_image_cache_job():
    scheduler.add_job(
        _clean_old_image_caches_sync,
        "cron",
        hour=3,
        minute=0,
        id="nyabot_image_cache_cleanup",
        replace_existing=True,
    )
