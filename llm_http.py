"""共享的 LLM HTTP 客户端：带最小重试的非流式 POST。

流式建链重试见 stream_utils.iter_sse_data。
"""

from __future__ import annotations

import time

import requests

from stream_utils import StreamProtocolError


_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_SESSION = requests.Session()


def post_with_retry(
    url: str,
    *,
    headers: dict,
    json: dict,
    timeout: float,
    max_retries: int = 2,
    backoff: float = 0.5,
) -> requests.Response:
    """对 429/5xx/Timeout/ConnectionError 做指数退避重试，最终失败抛 StreamProtocolError。

    成功返回原始 Response，调用方负责后续 .json() / .raise_for_status() 之外的处理。
    """
    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = _SESSION.post(url, headers=headers, json=json, timeout=timeout)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff * (2 ** attempt))
                continue
            raise StreamProtocolError("llm_request_failed", str(exc)) from exc

        if resp.status_code in _RETRYABLE_STATUS and attempt < max_retries:
            resp.close()
            time.sleep(backoff * (2 ** attempt))
            continue

        try:
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise StreamProtocolError("llm_request_failed", str(exc)) from exc
        return resp

    raise StreamProtocolError(
        "llm_request_failed",
        str(last_exc) if last_exc is not None else "unknown",
    )
