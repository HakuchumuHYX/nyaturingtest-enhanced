"""插件配置：只放模型与端点；策略参数是各模块里的常量。"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nonebot import logger

PLUGIN_DIR = Path(__file__).parent
CONFIG_FILE = Path(
    os.environ.get("NYATURINGTEST_CONFIG_FILE", str(PLUGIN_DIR / "config.json"))
).expanduser()

WORKSPACE_ROOT = PLUGIN_DIR.resolve().parents[1]
PRESET_DIR = WORKSPACE_ROOT / "config" / "nyaturingtest" / "nya_presets"
BACKUP_DIR = WORKSPACE_ROOT / "data" / "nyaturingtest_backups"
IMAGE_CACHE_DIR = WORKSPACE_ROOT / "cache" / "nyaturingtest" / "image_cache"


def get_data_dir() -> Path:
    """运行数据目录；仅此项支持环境变量覆盖，便于独立部署。"""

    value = os.environ.get("NYATURINGTEST_DATA_DIR", "").strip()
    if not value:
        return WORKSPACE_ROOT / "data" / "nyaturingtest"
    path = Path(value).expanduser()
    return path if path.is_absolute() else WORKSPACE_ROOT / path


@dataclass(frozen=True)
class EndpointSettings:
    api_key: str
    base_url: str
    model: str
    timeout: float
    max_tokens: int
    reasoning_effort: str


@dataclass(frozen=True)
class EmbeddingSettings:
    api_key: str
    base_url: str
    model: str
    timeout: float


@dataclass(frozen=True)
class RerankSettings:
    api_key: str
    # 完整的接口地址，不是前缀
    base_url: str
    model: str
    timeout: float
    threshold: float
    summary_threshold: float


@dataclass(frozen=True)
class WebSearchSettings:
    api_key: str
    # DeepSeek Search API 的前缀，请求时再接 /search
    base_url: str
    timeout: float


@dataclass(frozen=True)
class ImageSettings:
    # model 留空就是不发照片：提示词里没有生图内容，也不查相册
    # provider 只影响带定妆照的自拍：openai 走 images/edits；ark（火山方舟）没有 edits，走 generations；
    # google（AI Studio）走 Gemini 原生 generateContent，文生图和图生图同一个端点，定妆照作 inline_data
    provider: str
    api_key: str
    base_url: str
    model: str
    quality: str
    # openai 是像素串，ark 是 1K/1.5K/2K 档位，google 是 imageSize 档位（1K/2K/4K/8K）
    size: str
    # 只对 google 有效：画幅比例，如 3:4、16:9；留空则文生图由模型自选，图生图保留输入图比例
    aspect_ratio: str
    # 上游私有参数原样透传，例如方舟的 watermark、response_format、output_format；google 合并进 generationConfig
    extra_body: dict[str, Any]
    timeout: float


@dataclass(frozen=True)
class AppSettings:
    chat: EndpointSettings
    feedback: EndpointSettings
    background: EndpointSettings
    embedding: EmbeddingSettings
    rerank: RerankSettings
    web_search: WebSearchSettings
    image: ImageSettings
    playwright_browsers_path: str
    webconsole_db: str
    console_token: str


DEFAULT_CONFIG: dict[str, Any] = {
    "chat": {
        "api_key": "",
        "base_url": "",
        "model": "",
        "reasoning_effort": "low",
        "max_tokens": 4096,
        "timeout": 180,
    },
    "feedback": {
        "api_key": "",
        "base_url": "",
        "model": "",
        "reasoning_effort": "",
        "max_tokens": 2048,
        "timeout": 60,
    },
    "background": {
        "api_key": "",
        "base_url": "",
        "model": "",
        "reasoning_effort": "",
        "max_tokens": 2048,
        "timeout": 60,
    },
    "embedding": {
        "api_key": "",
        "model": "Qwen/Qwen3-Embedding-0.6B",
        "base_url": "https://api.siliconflow.cn/v1",
        "timeout": 30,
    },
    "rerank": {
        "api_key": "",
        "model": "Qwen/Qwen3-Reranker-4B",
        "base_url": "https://api.siliconflow.cn/v1/rerank",
        # 64 条候选重排一次，10 秒会超时（超时按向量分兜底）
        "timeout": 30,
        "threshold": 0.1,
        # 群摘要做重排 query 时的阈值：摘要是完整的话题描述，分数比群聊碎片高一个数量级
        "summary_threshold": 0.8,
    },
    "web_search": {
        "api_key": "",
        "base_url": "https://api.deepseek.com/v1/tools",
        "timeout": 5,
    },
    # 她发照片用的生图模型；model 留空就关掉这个功能
    "image": {
        "provider": "openai",
        "api_key": "",
        "base_url": "",
        "model": "",
        # 方舟没有 quality，填空
        "quality": "medium",
        # 留空不传；方舟按档位填 1K / 1.5K / 2K 时只定总像素，宽高比由模型看提示词定
        "size": "",
        # 只有 google 用：画幅比例，留空则由模型自选
        "aspect_ratio": "",
        "extra_body": {},
        # 经 cpa 反代时超过约 120s 会被 Cloudflare 以 524 断开，再多等没有意义
        "timeout": 130,
    },
    # 群志卡片截图用的 Chromium 目录；留空用 playwright 默认位置
    "playwright_browsers_path": "",
    # WebConsole 的库；留空就不记录 LLM 请求、看群决策、每日整理和警告，聊天不受影响
    "webconsole_db": "",
    # WebConsole 拉当前状态时带的 Bearer token；留空就不开放接口
    "console_token": "",
}


def _deep_merge(default: dict[str, Any], loaded: dict[str, Any]) -> dict[str, Any]:
    result = dict(default)
    for key, value in loaded.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _require(section: dict, name: str, field_name: str) -> str:
    value = str(section.get(field_name) or "").strip()
    if not value:
        raise RuntimeError(f"Missing required config field: {name}.{field_name}")
    return value


def _endpoint(cfg: dict[str, Any], name: str) -> EndpointSettings:
    section = cfg[name]
    return EndpointSettings(
        api_key=str(section["api_key"] or ""),
        base_url=_require(section, name, "base_url"),
        model=_require(section, name, "model"),
        timeout=float(section["timeout"]),
        max_tokens=int(section["max_tokens"]),
        reasoning_effort=str(section["reasoning_effort"] or ""),
    )


def build_settings(config: dict[str, Any]) -> AppSettings:
    cfg = _deep_merge(DEFAULT_CONFIG, config)
    embedding = cfg["embedding"]
    rerank = cfg["rerank"]
    web_search = cfg["web_search"]
    image = cfg["image"]
    if image["provider"] not in ("openai", "ark", "google"):
        raise RuntimeError(
            f"image.provider 只能是 openai、ark 或 google: {image['provider']!r}"
        )
    return AppSettings(
        chat=_endpoint(cfg, "chat"),
        feedback=_endpoint(cfg, "feedback"),
        background=_endpoint(cfg, "background"),
        embedding=EmbeddingSettings(
            api_key=str(embedding["api_key"] or ""),
            base_url=str(embedding["base_url"]).rstrip("/"),
            model=str(embedding["model"]),
            timeout=float(embedding["timeout"]),
        ),
        rerank=RerankSettings(
            api_key=str(rerank["api_key"] or ""),
            base_url=str(rerank["base_url"]).rstrip("/"),
            model=str(rerank["model"] or ""),
            timeout=float(rerank["timeout"]),
            threshold=float(rerank["threshold"]),
            summary_threshold=float(rerank["summary_threshold"]),
        ),
        web_search=WebSearchSettings(
            api_key=str(web_search["api_key"] or ""),
            base_url=_require(web_search, "web_search", "base_url").rstrip("/"),
            timeout=float(web_search["timeout"]),
        ),
        image=ImageSettings(
            provider=image["provider"],
            api_key=str(image["api_key"] or ""),
            base_url=str(image["base_url"] or "").rstrip("/"),
            model=str(image["model"] or ""),
            quality=str(image["quality"] or ""),
            size=str(image["size"] or ""),
            aspect_ratio=str(image["aspect_ratio"] or ""),
            extra_body=dict(image["extra_body"]),
            timeout=float(image["timeout"]),
        ),
        playwright_browsers_path=str(cfg["playwright_browsers_path"] or ""),
        webconsole_db=str(cfg["webconsole_db"] or ""),
        console_token=str(cfg["console_token"] or ""),
    )


def _load_settings() -> AppSettings:
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        settings = build_settings(json.load(f))
    logger.info(f"已加载插件配置: {CONFIG_FILE}")
    for name, endpoint in (
        ("chat", settings.chat),
        ("feedback", settings.feedback),
        ("background", settings.background),
        ("embedding", settings.embedding),
        ("rerank", settings.rerank),
    ):
        key_state = "set" if endpoint.api_key else "missing"
        logger.info(
            f"{name}: model={endpoint.model}, base_url={endpoint.base_url}, "
            f"api_key={key_state}"
        )
    key_state = "set" if settings.web_search.api_key else "missing"
    logger.info(f"web_search: base_url={settings.web_search.base_url}, api_key={key_state}")
    image = settings.image
    if image.model:
        key_state = "set" if image.api_key else "missing"
        logger.info(
            f"image: provider={image.provider}, model={image.model}, "
            f"base_url={image.base_url}, api_key={key_state}"
        )
    else:
        logger.warning("配置里没有生图模型（image.model），她不会发照片")
    return settings


_app_settings = _load_settings()


def get_app_settings() -> AppSettings:
    return _app_settings


def get_token_stats_model_names() -> list[str]:
    models = [
        _app_settings.chat.model,
        _app_settings.feedback.model,
        _app_settings.background.model,
    ]
    return list(dict.fromkeys(model.strip() for model in models))
