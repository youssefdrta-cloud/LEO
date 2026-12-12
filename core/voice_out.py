"""MAX's voice: neural TTS, warmth shaping, full-duplex playback, barge-in."""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from core.voice_in import LevelMonitor

APP_ROOT = Path(__file__).resolve().parent.parent
VOICES_DIR = APP_ROOT / "voices"
TTS_LENGTH_SCALE = 1.15
TTS_WARMTH_GAIN = 1.05
TTS_VOLUME = 0.6
PLAYBACK_CHUNK_SECONDS = 0.08
ECHO_SETTLE_SECONDS = 0.5
DUCK_PROBE_SECONDS = 0.35
BARGE_IN_SUSPECT_FACTOR = 2.5
BARGE_IN_SUSPECT_FLOOR = 700.0
BARGE_IN_CONFIRM_FACTOR = 1.6
BARGE_IN_CONFIRM_FLOOR = 500.0

_TTS_LOCK = threading.Lock()
_VOICE_STATE: dict[str, Any | None] = {"name": "", "voice": None}


def _get_tts_voice(voice_name: str) -> Any:
    with _TTS_LOCK:
        if _VOICE_STATE["voice"] is None or _VOICE_STATE["name"] != voice_name:
            from piper_tts import PiperVoice

            model_path = VOICES_DIR / f"{voice_name}.onnx"
            if not model_path.exists():
                hint = (
                    f"Voice model missing: {model_path}. Run: "
                    f"python -m piper_tts.download_voices {voice_name} "
                    f"--download-dir {VOICES_DIR}"
                )
                raise FileNotFoundError(hint)
            _VOICE_STATE["voice"] = PiperVoice.load(str(model_path))
            _VOICE_STATE["name"] = voice_name
        held = _VOICE_STATE["voice"]
        assert held is not None
        return held


def _fade_edges(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    fade = np.ones_like(audio)
    edge = min(480, audio.size // 2)
    if edge > 0:
        ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        fade[:edge] = ramp
        fade[-edge:] = ramp[::-1]
    return audio * fade


def shape_warmth(samples: NDArray[np.int16]) -> NDArray[np.int16]:
    audio = samples.astype(np.float32) / 32768.0
    drive = 1.0 + TTS_WARMTH_GAIN
    audio = np.tanh(audio * drive) / np.tanh(drive)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.0:
        audio = audio * (TTS_VOLUME / peak)
    shaped = np.clip(_fade_edges(audio), -1.0, 1.0)
    return (shaped * 32767.0).astype(np.int16)


def synthesize(
    text: str,
    voice_name: str = "en_US-ryan-high",
    speed: float = 1.0,
) -> tuple[NDArray[np.int16], int]:
    from piper_tts import SynthesisConfig

    voice = _get_tts_voice(voice_name)
    length_scale = TTS_LENGTH_SCALE / max(speed, 0.1)
    synth_config = SynthesisConfig(length_scale=length_scale)
    chunks = list(voice.synthesize(text, synth_config))
    if not chunks:
        return np.zeros(0, dtype=np.int16), 22050
    rate = int(chunks[0].sample_rate)
    raw = b"".join(chunk.audio_int16_bytes for chunk in chunks)
    samples = np.frombuffer(raw, dtype=np.int16).copy()
    return shape_warmth(samples), rate


def render(
    text: str,
    voice_name: str = "en_US-ryan-high",
    speed: float = 1.0,
    tail_silence: float = 0.0,
) -> tuple[NDArray[np.int16], int]:
    samples, rate = synthesize(text, voice_name=voice_name, speed=speed)
    if samples.size and tail_silence > 0.0:
        pause = np.zeros(int(rate * tail_silence), dtype=np.int16)
        samples = np.concatenate([samples, pause])
    return samples, rate


def _baseline(echo: deque[float]) -> float:
    if not echo:
        return 0.0
    ordered = sorted(echo)
    return ordered[len(ordered) // 2]


def duplex_play(
    samples: NDArray[np.int16],
    rate: int,
    levels: LevelMonitor,
    cancel: threading.Event,
    speaker_name: str = "",
) -> tuple[bool, float]:
    """Play audio while watching the room for the creator's voice.

    While speaking, if the mic rises well above MAX's own echo level,
    he ducks his voice, checks whether the sound kept going without him,
    and if it did - he was being interrupted. Returns whether that
    happened and the moment the interruption started.
    """
    import sounddevice

    chunk_frames = max(1, int(rate * PLAYBACK_CHUNK_SECONDS))
    stream = sounddevice.OutputStream(
        samplerate=rate, channels=1, dtype="int16", device=speaker_name or None
    )
    stream.start()
    echo: deque[float] = deque(maxlen=64)
    guard_until = int(ECHO_SETTLE_SECONDS * rate)
    suspect_at = 0.0
    interrupted_at = 0.0
    position = 0
    ducked = False
    interrupted = False
    try:
        while position < len(samples):
            if cancel.is_set():
                interrupted = True
                interrupted_at = time.monotonic()
                break
            recent = levels.recent_rms()
            if not ducked and recent is not None:
                suspect = max(
                    BARGE_IN_SUSPECT_FLOOR,
                    _baseline(echo) * BARGE_IN_SUSPECT_FACTOR,
                )
                if position > guard_until and recent > suspect:
                    ducked = True
                    suspect_at = time.monotonic()
                else:
                    echo.append(recent)
            if ducked:
                probe = levels.recent_rms() or 0.0
                ceiling = max(
                    BARGE_IN_CONFIRM_FLOOR,
                    _baseline(echo) * BARGE_IN_CONFIRM_FACTOR,
                )
                if time.monotonic() - suspect_at >= DUCK_PROBE_SECONDS:
                    if probe > ceiling:
                        interrupted = True
                        interrupted_at = suspect_at
                        break
                    ducked = False
                    echo.clear()
                    guard_until = position + int(0.15 * rate)
                else:
                    time.sleep(0.01)
                continue
            end = min(position + chunk_frames, len(samples))
            stream.write(samples[position:end].reshape(-1, 1))
            position = end
    finally:
        stream.close()
    return interrupted, interrupted_at
