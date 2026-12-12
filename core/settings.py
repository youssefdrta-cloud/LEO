"""MAX settings: persisted locally, private by default."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from core.hardware import PERF_MODES, detect_hardware

_LOCK = threading.RLock()
_STATE: dict[str, Path | None] = {"path": None}

_DEFAULTS: dict[str, object] = {
    "mode": "balanced",
    "chat_model": "",
    "whisper_model": "",
    "tts_voice": "en_US-ryan-high",
    "tts_speed": 1.0,
    "temperature": 0.7,
    "memory_enabled": True,
    "history_limit": 12,
    "barge_in": True,
    "mic_name": "",
    "speaker_name": "",
    "online_services": {"web_notes": True},
}


def configure(path: Path) -> None:
    with _LOCK:
        _STATE["path"] = path
        _STATE["path"].parent.mkdir(parents=True, exist_ok=True)


def _file() -> Path:
    held = _STATE["path"]
    if held is None:
        raise RuntimeError("settings not configured; call configure() first")
    return held


def load() -> dict[str, object]:
    with _LOCK:
        settings = json.loads(json.dumps(_DEFAULTS))
        try:
            stored = json.loads(_file().read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                settings.update(stored)
        except (OSError, json.JSONDecodeError, ValueError):
            pass
        if not settings.get("chat_model"):
            mode = str(settings.get("mode", "balanced"))
            settings["chat_model"] = str(
                PERF_MODES.get(mode, PERF_MODES["balanced"])["chat_model"]
            )
        if not settings.get("whisper_model"):
            mode = str(settings.get("mode", "balanced"))
            settings["whisper_model"] = str(
                PERF_MODES.get(mode, PERF_MODES["balanced"])["whisper_model"]
            )
        return settings


def save(update: dict[str, object]) -> dict[str, object]:
    with _LOCK:
        current = load()
        for key, value in update.items():
            if key in _DEFAULTS:
                current[key] = value
        _file().write_text(json.dumps(current, indent=2), encoding="utf-8")
        return current


def reset() -> dict[str, object]:
    with _LOCK:
        if _file().exists():
            _file().unlink()
        return load()


def status() -> dict[str, object]:
    return {"hardware": detect_hardware(), "settings": load()}
