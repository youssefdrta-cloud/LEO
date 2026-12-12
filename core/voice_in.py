"""MAX's ears: mic gate (RMS + ZCR), utterance detection, faster-whisper."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

TranscriptCallback = Callable[[str], None]

SAMPLE_RATE = 16000
FRAME_SECONDS = 0.032
SILENCE_RMS_THRESHOLD = 350.0
ZCR_SPEECH_RANGE = (0.02, 0.35)
PREBUFFER_SECONDS = 0.3
SILENCE_END_SECONDS = 0.7
MAX_UTTERANCE_SECONDS = 15.0
WHISPER_BEAM_SIZE = 1
WHISPER_COMPUTE_TYPE = "int8"
WHISPER_DEVICE = "cpu"


def frame_stats(samples: NDArray[np.int16]) -> tuple[float, float]:
    if samples.size == 0:
        return 0.0, 0.0
    audio = samples.astype(np.float32)
    rms = float(np.sqrt(np.mean(audio * audio)))
    signs = audio[1:] * audio[:-1] < 0
    zcr = float(np.count_nonzero(signs)) / max(samples.size - 1, 1)
    return rms, zcr


def is_voice(samples: NDArray[np.int16]) -> bool:
    rms, zcr = frame_stats(samples)
    low, high = ZCR_SPEECH_RANGE
    return rms > SILENCE_RMS_THRESHOLD and low <= zcr <= high


class LevelMonitor:
    """Thread-safe rolling view of how loud the room currently is."""

    def __init__(self, window_seconds: float = 0.25) -> None:
        self._lock = threading.Lock()
        self._window = window_seconds
        self._levels: deque[tuple[float, float]] = deque()

    def push(self, rms: float) -> None:
        now = time.monotonic()
        with self._lock:
            self._levels.append((now, rms))
            cutoff = now - self._window
            while self._levels and self._levels[0][0] < cutoff:
                self._levels.popleft()

    def recent_rms(self) -> float | None:
        with self._lock:
            if not self._levels:
                return None
            return max(rms for _stamp, rms in self._levels)


class Listener:
    def __init__(
        self,
        on_transcript: TranscriptCallback,
        whisper_model: str = "tiny.en",
        mic_name: str = "",
        mute: threading.Event | None = None,
    ) -> None:
        self._on_transcript = on_transcript
        self._whisper_model = whisper_model
        self._mic_name = mic_name
        self._mute = mute if mute is not None else threading.Event()
        self.levels = LevelMonitor()
        self._frames: queue.Queue[NDArray[np.int16]] = queue.Queue()
        self._tail_lock = threading.Lock()
        self._muted_tail: deque[tuple[float, NDArray[np.int16]]] = deque()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream: Any | None = None

    def drain(self) -> None:
        while True:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                return

    def release_muted_tail(self, since: float) -> None:
        """Hand the translator the audio heard while muted from `since` on."""
        with self._tail_lock:
            tail = [entry for entry in self._muted_tail if entry[0] >= since]
            self._muted_tail.clear()
        for _stamp, frame in tail:
            self._frames.put(frame)

    def start(self) -> None:
        import sounddevice
        from faster_whisper import WhisperModel

        model = WhisperModel(
            self._whisper_model,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
        frames_per_buffer = int(FRAME_SECONDS * SAMPLE_RATE)
        stream = sounddevice.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=frames_per_buffer,
            device=self._mic_name or None,
            callback=self._on_audio,
        )
        stream.start()
        self._stream = stream
        self._thread = threading.Thread(
            target=self._listen_loop, args=(model,), daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def _on_audio(
        self,
        indata: NDArray[np.int16],
        frames: int,
        time_info: object,
        status: object,
    ) -> None:
        del frames, time_info, status
        frame = indata[:, 0].copy()
        self.levels.push(frame_stats(frame)[0])
        if self._mute.is_set():
            with self._tail_lock:
                self._muted_tail.append((time.monotonic(), frame))
                cutoff = time.monotonic() - 3.0
                while self._muted_tail and self._muted_tail[0][0] < cutoff:
                    self._muted_tail.popleft()
            return
        self._frames.put(frame)

    def _listen_loop(self, model: WhisperModel) -> None:
        prebuffer_limit = int(PREBUFFER_SECONDS / FRAME_SECONDS)
        silence_limit = int(SILENCE_END_SECONDS / FRAME_SECONDS)
        max_frames = int(MAX_UTTERANCE_SECONDS / FRAME_SECONDS)
        prebuffer: list[NDArray[np.int16]] = []
        utterance: list[NDArray[np.int16]] = []
        quiet_frames = 0
        while not self._stop_event.is_set():
            try:
                frame = self._frames.get(timeout=0.5)
            except queue.Empty:
                continue
            if utterance:
                utterance.append(frame)
                quiet_frames = quiet_frames + 1 if not is_voice(frame) else 0
            elif is_voice(frame):
                utterance = [*prebuffer[-prebuffer_limit:], frame]
                prebuffer = []
                quiet_frames = 0
            else:
                prebuffer.append(frame)
                if len(prebuffer) > prebuffer_limit:
                    prebuffer.pop(0)
            if len(utterance) > 0 and (
                quiet_frames >= silence_limit or len(utterance) >= max_frames
            ):
                self._emit(model, utterance)
                utterance = []
                quiet_frames = 0

    def _emit(self, model: WhisperModel, utterance: list[NDArray[np.int16]]) -> None:
        audio = np.concatenate(utterance).astype(np.float32) / 32768.0
        segments, _info = model.transcribe(
            audio,
            language="en",
            beam_size=WHISPER_BEAM_SIZE,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if text:
            self._on_transcript(text)
