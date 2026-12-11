"""生图：openai / ark 走 OpenAI 兼容的 images 接口，google 走 Gemini 原生 generateContent。"""

import asyncio
import base64
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import AsyncOpenAI, BadRequestError

from ..config import get_app_settings
from ..metrics import error_text
from ..webconsole.store import record_llm_call
from .http_client import get_http_client


@dataclass(frozen=True)
class ImageResult:
    # ok / blocked（上游拒绝这条请求，多半是内容审核）/ failed（超时、上游故障）
    outcome: str
    image: bytes = field(default=b"", repr=False)
    error: str = ""


class ImageBlockedError(RuntimeError):
    """上游因为内容审核拒绝出图。openai 是 400，google 是 400 或压根没出图。"""


_image_client: AsyncOpenAI | None = None
# 出图动辄几十秒，全局限 2 张，一个群卡住不至于把上游占满
_IMAGE_SEMAPHORE = asyncio.Semaphore(2)


def _google_error_message(response: httpx.Response) -> str:
    try:
        error = response.json().get("error") or {}
    except ValueError:
        return response.text[:200]
    return str(error.get("message") or response.text[:200])


async def _request_image_google(prompt: str, reference: bytes | None) -> bytes:
    """Gemini 原生 generateContent 出图。

    文生图和图生图是同一个端点：定妆照作 inline_data part 追加在提示词后面。
    图片直接以 base64 回来，不用再走 URL 下载。
    """
    settings = get_app_settings().image
    parts: list[dict[str, Any]] = [{"text": prompt}]
    if reference is not None:
        parts.append(
            {
                "inline_data": {
                    "mime_type": "image/jpeg",
                    "data": base64.b64encode(reference).decode(),
                }
            }
        )
    image_config: dict[str, Any] = {}
    if settings.size:
        image_config["imageSize"] = settings.size
    if settings.aspect_ratio:
        image_config["aspectRatio"] = settings.aspect_ratio
    generation_config: dict[str, Any] = {"responseModalities": ["TEXT", "IMAGE"]}
    extra = dict(settings.extra_body)
    # extra_body 里的 imageConfig 与配置项合并，不整体覆盖
    extra_image = extra.pop("imageConfig", None)
    generation_config.update(extra)
    if extra_image:
        image_config.update(extra_image)
    if image_config:
        generation_config["imageConfig"] = image_config

    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": generation_config,
    }
    url = f"{settings.base_url}/models/{settings.model}:generateContent"
    response = await get_http_client().post(
        url,
        json=body,
        headers={"x-goog-api-key": settings.api_key},
        timeout=settings.timeout,
    )
    if response.status_code >= 400:
        message = _google_error_message(response)
        if response.status_code == 400:
            # 400 里审核拒绝和参数写错分不出来，和方舟一样当 blocked
            raise ImageBlockedError(message)
        raise RuntimeError(message)

    payload = response.json()
    for candidate in payload.get("candidates") or []:
        for part in (candidate.get("content") or {}).get("parts") or []:
            inline = part.get("inlineData") or part.get("inline_data") or {}
            if inline.get("data"):
                return base64.b64decode(inline["data"])

    # 请求成功但没出图：多半被内容策略拦了
    details = []
    block_reason = (payload.get("promptFeedback") or {}).get("blockReason")
    if block_reason:
        details.append(f"blockReason={block_reason}")
    finish_reason = next(
        (
            candidate.get("finishReason")
            for candidate in payload.get("candidates") or []
            if candidate.get("finishReason")
        ),
        None,
    )
    if finish_reason:
        details.append(f"finishReason={finish_reason}")
    message = "上游没有返回图片"
    if details:
        message += "：" + "，".join(details)
    raise ImageBlockedError(message)


async def _request_image(prompt: str, reference: bytes | None) -> bytes:
    global _image_client
    settings = get_app_settings().image
    if settings.provider == "google":
        # Gemini 图片模型不走 OpenAI 兼容层，没有 images API 这条路
        return await _request_image_google(prompt, reference)
    if _image_client is None:
        _image_client = AsyncOpenAI(
            api_key=settings.api_key,
            base_url=settings.base_url,
            http_client=get_http_client(),
            # 超时的请求上游可能还在出图，重试会重复出图
            max_retries=0,
        )
    options: dict[str, Any] = {
        "model": settings.model,
        "prompt": prompt,
        "n": 1,
        "timeout": settings.timeout,
    }
    if settings.quality:
        options["quality"] = settings.quality
    if settings.size:
        options["size"] = settings.size
    extra_body = dict(settings.extra_body)
    if reference is None:
        response = await _image_client.images.generate(extra_body=extra_body, **options)
    elif settings.provider == "ark":
        # 方舟没有 images/edits，参考图以 data URL 放进 generations 的 image 字段
        extra_body["image"] = "data:image/jpeg;base64," + base64.b64encode(reference).decode()
        response = await _image_client.images.generate(extra_body=extra_body, **options)
    else:
        response = await _image_client.images.edit(
            image=("portrait.jpg", reference, "image/jpeg"), extra_body=extra_body, **options
        )
    if not response.data:
        raise ValueError("上游没有返回图片")
    item = response.data[0]
    if item.b64_json:
        return base64.b64decode(item.b64_json)
    if not item.url:
        raise ValueError("上游返回的图片既没有数据也没有地址")
    download = await get_http_client().get(item.url, timeout=settings.timeout)
    download.raise_for_status()
    return download.content


async def generate_image(prompt: str, reference: bytes | None, *, session_id: str) -> ImageResult:
    """没有参考图走 images/generations；有参考图时 openai 走 images/edits，ark 仍走 generations，
    google 走 Gemini 的 generateContent（参考图作 inline_data）。不抛异常，结果分 ok / blocked / failed。"""

    model = get_app_settings().image.model
    started = time.perf_counter()
    try:
        async with _IMAGE_SEMAPHORE:
            image = await _request_image(prompt, reference)
    except Exception as e:
        latency_ms = int((time.perf_counter() - started) * 1000)
        outcome = (
            "blocked"
            if isinstance(e, (BadRequestError, ImageBlockedError))
            else "failed"
        )
        record_llm_call("image", model, session_id, False, latency_ms, type(e).__name__)
        return ImageResult(outcome, error=error_text(e)[:300])
    latency_ms = int((time.perf_counter() - started) * 1000)
    record_llm_call("image", model, session_id, True, latency_ms)
    return ImageResult("ok", image)
