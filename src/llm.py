"""Ask a model one question and get JSON that follows a schema.

Two providers, both called over plain HTTP:

anthropic  needs ANTHROPIC_API_KEY. The default is Claude Haiku 4.5, because later
           Claude models no longer accept a temperature and refuse a request that
           sets it to 0. For those the field is left out.
ollama     an open model on this machine, no key. Temperature 0 and a fixed seed.
"""
from __future__ import annotations

import json
import os
import time

import requests

DEFAULT_MODEL = {"anthropic": "claude-haiku-4-5", "ollama": "qwen2.5:7b"}
ACCEPTS_TEMPERATURE = ("claude-haiku-4-5", "claude-sonnet-4-5", "claude-sonnet-4-6")


class LLMError(RuntimeError):
    pass


def anthropic_request(model: str, system: str, user: str, schema: dict, max_tokens: int) -> dict:
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user}],
        "output_config": {"format": {"type": "json_schema", "schema": schema}},
    }
    if model.startswith(ACCEPTS_TEMPERATURE):
        body["temperature"] = 0
    return body


def ollama_request(model: str, system: str, user: str, schema: dict, max_tokens: int) -> dict:
    return {
        "model": model,
        "stream": False,
        "format": schema,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": 1, "num_ctx": 4096, "num_predict": max_tokens},
    }


def _post(url: str, headers: dict, body: dict) -> dict:
    for attempt in range(6):
        try:
            response = requests.post(url, headers=headers, json=body, timeout=600)
        except requests.ConnectionError as error:
            problem = str(error)
        else:
            if response.status_code == 200:
                return response.json()
            problem = f"HTTP {response.status_code}: {response.text[:300]}"
            if response.status_code not in (408, 409, 429, 500, 502, 503, 504, 529):
                raise LLMError(problem)
        time.sleep(min(60, 2 ** attempt))
    raise LLMError(problem)


def ask(provider: str, model: str, system: str, user: str, schema: dict, max_tokens: int = 200) -> dict:
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise SystemExit("Set ANTHROPIC_API_KEY, or use --provider ollama for a local model.")
        answer = _post("https://api.anthropic.com/v1/messages",
                       {"x-api-key": key, "anthropic-version": "2023-06-01"},
                       anthropic_request(model, system, user, schema, max_tokens))
        text = "".join(block["text"] for block in answer["content"] if block["type"] == "text")
    elif provider == "ollama":
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        host = host if host.startswith("http") else f"http://{host}"
        text = _post(f"{host}/api/chat", {}, ollama_request(model, system, user, schema, max_tokens))["message"]["content"]
    else:
        raise ValueError(f"Unknown provider: {provider}")
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise LLMError(f"Not JSON: {text[:200]!r}") from error
