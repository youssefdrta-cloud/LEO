"""MAX brain: local inference via Ollama - detection, streaming, context."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Iterator

OLLAMA_URL = os.environ.get("MAX_OLLAMA_URL", "http://127.0.0.1:11434")
REQUEST_TIMEOUT = 600
DETECT_TIMEOUT = 3

HISTORY_CHAR_BUDGET = 6000
MAX_HISTORY_MESSAGES = 24


class BrainError(RuntimeError):
    """Base class for brain failures with human-readable messages."""


class OllamaUnavailableError(BrainError):
    def __init__(self) -> None:
        super().__init__(
            f"Cannot reach the local inference engine at {OLLAMA_URL}. "
            "Start Ollama, or install it from https://ollama.com"
        )


class ModelMissingError(BrainError):
    def __init__(self, model: str) -> None:
        super().__init__(
            f"Model '{model}' is not installed. Run:  ollama pull {model}"
        )


def ollama_up() -> bool:
    try:
        with urllib.request.urlopen(
            OLLAMA_URL + "/api/version", timeout=DETECT_TIMEOUT
        ) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def list_models() -> list[str]:
    if not ollama_up():
        raise OllamaUnavailableError
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=10) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as error:
        raise BrainError(f"Could not read installed models: {error}") from error
    return [
        str(entry.get("name", ""))
        for entry in body.get("models", [])
        if entry.get("name")
    ]


def ensure_model(model: str) -> None:
    available = list_models()
    base = model.split(":")[0]
    if model in available or any(name.split(":")[0] == base for name in available):
        return
    raise ModelMissingError(model)


def trim_history(
    history: list[dict[str, str]],
    char_budget: int = HISTORY_CHAR_BUDGET,
    max_messages: int = MAX_HISTORY_MESSAGES,
) -> list[dict[str, str]]:
    """Keep the most recent conversation that fits the context budget."""
    trimmed: list[dict[str, str]] = []
    used = 0
    for message in reversed(history[-max_messages:]):
        size = len(message.get("content", ""))
        if trimmed and used + size > char_budget:
            break
        trimmed.append(message)
        used += size
    trimmed.reverse()
    return trimmed


def chat_stream(
    messages: list[dict[str, str]],
    model: str,
    temperature: float = 0.7,
    num_ctx: int = 2048,
    num_thread: int = 0,
    num_predict: int = 512,
    keep_alive: str = "10m",
) -> Iterator[str]:
    """Yield reply text chunks as the local model generates them."""
    options: dict[str, object] = {
        "temperature": temperature,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
    }
    if num_thread > 0:
        options["num_thread"] = num_thread
    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "options": options,
        "keep_alive": keep_alive,
    }
    request = urllib.request.Request(
        OLLAMA_URL + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as resp:
            if resp.status != 200:
                raise BrainError(f"Inference engine returned HTTP {resp.status}")
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise BrainError(str(chunk["error"]))
                content = str(chunk.get("message", {}).get("content", ""))
                if content:
                    yield content
                if chunk.get("done"):
                    return
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise ModelMissingError(model) from error
        detail = error.read().decode("utf-8", errors="replace")[:300]
        raise BrainError(f"Inference engine HTTP {error.code}: {detail}") from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise OllamaUnavailableError from error
