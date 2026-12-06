"""Calls a chat model through any OpenAI-compatible endpoint, with the standard library only. Done for you.

Set these environment variables (we set our own when we test, so every student is scored on the same model):

    LLM_BASE_URL   default http://localhost:11434/v1  (Ollama on your machine, free)
    LLM_MODEL      default llama3.2                  (any model you have pulled: ollama pull llama3.2)
    LLM_API_KEY    not needed for Ollama

Azure for Students (Azure OpenAI): LLM_BASE_URL=https://<your-resource>.openai.azure.com/openai/v1,
LLM_MODEL=<your deployment name>, LLM_API_KEY=<your key>.

    from assistant.llm import chat
    chat([{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Hello"}])
"""
from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

_DEFAULT_USER_AGENT = "AZ4C-HR-Assistant/1.0"
_SECRET_TOKEN_RE = re.compile(r"\b(?:gsk|sk)_[A-Za-z0-9_-]+\b|\bsk-[A-Za-z0-9_-]{8,}\b")
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_TRANSIENT_HTTP_CODES = frozenset({408, 500, 502, 503, 504})
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)\b", re.IGNORECASE)


def _sanitize_error_detail(detail: str, api_key: str = "") -> str:
    """Collapse whitespace and redact credentials from HTTP error responses."""
    cleaned = " ".join(str(detail or "").split())
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [REDACTED]", cleaned)
    cleaned = _SECRET_TOKEN_RE.sub("[REDACTED]", cleaned)
    return cleaned[:300]


def _safe_base_url(base_url: str) -> str:
    """Strip any embedded userinfo from a base URL before displaying it in errors."""
    parsed = urllib.parse.urlparse(base_url)
    if parsed.username or parsed.password:
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        netloc = f"{host}{port}"
        return urllib.parse.urlunparse(parsed._replace(netloc=netloc))
    return base_url


def _is_local_endpoint(base_url: str) -> bool:
    """Return True when the configured base URL targets the local host."""
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host in _LOCAL_HOSTS


def _parse_duration_seconds(raw: Any) -> float | None:
    """Parse seconds or compound durations like '12.5s' or '1m5s'."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    parts = _DURATION_PART_RE.findall(text)
    if not parts:
        return None
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(val) * scale[unit.lower()] for val, unit in parts)


def _retry_after_seconds(headers: Any, default_delay: float) -> float:
    """Parse Retry-After or rate-limit reset headers and bound sleep duration."""
    if headers:
        for header_name in ("Retry-After", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
            parsed = _parse_duration_seconds(headers.get(header_name))
            if parsed is not None:
                return max(0.5, min(parsed, 30.0))
    return default_delay


def _post(url: str, body: dict, headers: dict, timeout: float, api_key: str = "") -> dict:
    """POST the chat and return the reply. Newer models (e.g. GPT-5-class on Azure) refuse `temperature` 0 and
    `max_tokens`: when the model says so, ask once more without them. Retries bounded HTTP 429 and transient errors."""
    compat_retried = False
    rate_retries = 0
    transient_retries = 0
    is_local = _is_local_endpoint(url)

    while True:
        req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code == 400 and not compat_retried and any(k in detail for k in ("temperature", "max_tokens")):
                body = {k: v for k, v in body.items() if k not in ("temperature", "max_tokens")}
                compat_retried = True
                continue
            if e.code == 429 and rate_retries < 3:
                delay = _retry_after_seconds(e.headers, 3.0 * (2 ** rate_retries))
                rate_retries += 1
                time.sleep(delay)
                continue
            if e.code in _TRANSIENT_HTTP_CODES and transient_retries < 2:
                delay = 2.5 * (2 ** transient_retries)
                transient_retries += 1
                time.sleep(delay)
                continue
            safe_detail = _sanitize_error_detail(detail, api_key)
            suffix = f" - {safe_detail}" if safe_detail else ""
            safe_url = _safe_base_url(url)
            raise RuntimeError(
                f"LLM HTTP {e.code} {e.reason} calling {safe_url}{suffix}"
            ) from e
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
            # Fail fast on local endpoints (e.g. Ollama not running); retry brief remote drops cleanly.
            if not is_local and transient_retries < 2:
                delay = 2.5 * (2 ** transient_retries)
                transient_retries += 1
                time.sleep(delay)
                continue
            raise


def chat(messages: list[dict], temperature: float = 0.0, max_tokens: int = 400, timeout: float = 120) -> str:
    """Send chat messages, return the model's reply text. Raises RuntimeError when the call fails."""
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").strip().rstrip("/")
    safe_base = _safe_base_url(base)
    parsed = urllib.parse.urlparse(base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise RuntimeError(f"LLM configuration error: invalid LLM_BASE_URL '{safe_base}'.")

    key = os.environ.get("LLM_API_KEY", "").strip()
    if not key and not _is_local_endpoint(base):
        raise RuntimeError(
            f"LLM call to {safe_base} failed: LLM_API_KEY is not set for non-local endpoint."
        )

    model = os.environ.get("LLM_MODEL", "llama3.2").strip() or "llama3.2"
    body = {"model": model, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens}
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": _DEFAULT_USER_AGENT,
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"
        headers["api-key"] = key   # Azure OpenAI reads this one
    try:
        data = _post(f"{base}/chat/completions", body, headers, timeout, api_key=key)
        return data["choices"][0]["message"]["content"] or ""
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
    ) as e:
        raise RuntimeError(f"LLM call to {safe_base} failed: {_sanitize_error_detail(str(e), key)}") from e
