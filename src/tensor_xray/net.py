"""Stdlib HTTP and byte-range transport with HF-host-scoped auth and retries."""

from __future__ import annotations

import os
import time
import urllib.parse
import urllib.request

USER_AGENT = "tensor-xray/1.0.0"

_HF_ALLOWED_HOSTS = frozenset({
    "huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
})


def _hf_token_from_env() -> str:
    return (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or ""
    ).strip()


def build_request_headers(
    url: str,
    *,
    byte_range: tuple[int, int] | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build safe HTTP headers; attaches HF bearer token only for Hugging Face hosts."""
    headers: dict[str, str] = {"User-Agent": USER_AGENT}
    if byte_range is not None:
        headers["Range"] = f"bytes={int(byte_range[0])}-{int(byte_range[1])}"

    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and (
        host in _HF_ALLOWED_HOSTS or host.endswith(".huggingface.co") or host.endswith(".hf.co")
    ):
        tok = _hf_token_from_env()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"

    if extra:
        headers.update(extra)
    return headers


def http_fetch(
    url: str,
    *,
    byte_range: tuple[int, int] | None = None,
    timeout: int = 90,
    retries: int = 3,
) -> bytes:
    """Stdlib HTTP GET / byte-range GET with exponential backoff."""
    last_err: Exception | None = None
    headers = build_request_headers(url, byte_range=byte_range)
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2**attempt))
    span = f" [{byte_range[0]}-{byte_range[1]}]" if byte_range else ""
    raise RuntimeError(f"HTTP fetch failed for {url}{span}: {last_err}") from last_err
