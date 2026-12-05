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

import json
import os
import urllib.error
import urllib.request


def _post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    """POST the chat and return the reply. Newer models (e.g. GPT-5-class on Azure) refuse `temperature` 0 and
    `max_tokens`: when the model says so, ask once more without them."""
    for attempt in range(2):
        req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace") if e.code == 400 else ""
            if attempt or not any(k in detail for k in ("temperature", "max_tokens")):
                raise
            body = {k: v for k, v in body.items() if k not in ("temperature", "max_tokens")}
    raise AssertionError("unreachable")


def chat(messages: list[dict], temperature: float = 0.0, max_tokens: int = 400, timeout: float = 120) -> str:
    """Send chat messages, return the model's reply text. Raises RuntimeError when the call fails."""
    base = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    key = os.environ.get("LLM_API_KEY", "")
    body = {"model": os.environ.get("LLM_MODEL", "llama3.2"), "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
        headers["api-key"] = key   # Azure OpenAI reads this one
    try:
        return _post(f"{base}/chat/completions", body, headers, timeout)["choices"][0]["message"]["content"] or ""
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as e:
        raise RuntimeError(f"LLM call to {base} failed: {e}") from e
