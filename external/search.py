"""联网搜索：DeepSeek Search。"""

import time
from typing import Any

from ..config import get_app_settings
from ..metrics import error_text, log_event
from ..webconsole.store import record_llm_call
from .http_client import get_http_client


WEB_SEARCH_COUNT = 5
WEB_RESULT_CHARS = 400


async def web_search(query: str, ori_question: str, *, session_id: str) -> list[str]:
    """DeepSeek Search，每条结果一行「标题（站点，日期）：摘要」；失败当没搜到，Chat 照常回。"""

    settings = get_app_settings().web_search
    body: dict[str, Any] = {"query": query[:128], "count": WEB_SEARCH_COUNT}
    # 原问题帮它给结果排序；接口限 128 字
    if ori_question:
        body["ori_question"] = ori_question[:128]
    started = time.perf_counter()
    try:
        response = await get_http_client().post(
            f"{settings.base_url}/search",
            headers={"Authorization": f"Bearer {settings.api_key}"},
            json=body,
            timeout=settings.timeout,
        )
        response.raise_for_status()
        results = response.json()["results"]
    except Exception as e:
        latency_ms = int((time.perf_counter() - started) * 1000)
        record_llm_call("web_search", "search", session_id, False, latency_ms, type(e).__name__)
        log_event(
            "web_search_failed",
            "WARNING",
            session_id=session_id,
            query=query,
            error=error_text(e)[:200],
        )
        return []
    latency_ms = int((time.perf_counter() - started) * 1000)
    record_llm_call("web_search", "search", session_id, True, latency_ms)
    log_event(
        "web_search",
        session_id=session_id,
        query=query,
        latency_ms=latency_ms,
        results=len(results),
        top_score=round(results[0]["rerank_score"], 2) if results else None,
    )
    lines = []
    for item in results:
        date = (item.get("date") or "")[:10] or "日期不明"
        text = " ".join((item.get("summary") or item.get("snippet") or "").split())
        lines.append(
            f"{item.get('title') or ''}（{item.get('site_name') or ''}，{date}）："
            f"{text[:WEB_RESULT_CHARS]}"
        )
    return lines
