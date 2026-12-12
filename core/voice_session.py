"""Continuous voice session: MAX's ears, brain, and voice in one live loop.

States: idle -> starting -> listening -> thinking -> speaking -> listening.
Barge-in: while speaking, a rising mic level ducks the voice, confirms the
user is talking, cancels the reply stream, and hands the interrupted audio
back to the translator so MAX hears what was said over him.
"""

from __future__ import annotations

import queue
import re
import threading
from collections import deque

from core import conversation, memory, settings
from core.voice_in import LevelMonitor, Listener
from core.voice_out import duplex_play, render

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
EVENTS_LIMIT = 400


class VoiceSession:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._mic_mute = threading.Event()
        self._user_muted = threading.Event()
        self._listener: Listener | None = None
        self._turn_thread: threading.Thread | None = None
        self._events: deque[dict[str, object]] = deque(maxlen=EVENTS_LIMIT)
        self._seq = 0
        self._state = "idle"
        self._conversation_id = 0
        self._error = ""
        self._interrupt_at = 0.0

    # ------------------------------------------------------------- reporting

    def _emit(self, event: dict[str, object]) -> None:
        with self._lock:
            self._seq += 1
            event = {"seq": self._seq, **event}
            self._events.append(event)

    def _set_state(self, state: str) -> None:
        with self._lock:
            self._state = state
        self._emit({"type": "state", "state": state})

    def snapshot(self, since: int = 0) -> dict[str, object]:
        with self._lock:
            level = 0.0
            if self._listener is not None:
                recent = self._listener.levels.recent_rms()
                level = float(recent) if recent is not None else 0.0
            return {
                "state": self._state,
                "level": round(level, 1),
                "muted": self._user_muted.is_set(),
                "conversation_id": self._conversation_id,
                "error": self._error,
                "events": [
                    e
                    for e in self._events
                    if isinstance(e.get("seq"), int) and e["seq"] > since
                ],
            }

    # --------------------------------------------------------------- control

    def start(self) -> dict[str, object]:
        with self._lock:
            if self._state != "idle":
                return {"ok": True, "state": self._state}
            self._error = ""
            self._stop_event.clear()
            self._user_muted.clear()
            self._mic_mute.clear()
            self._set_state("starting")
        thread = threading.Thread(target=self._session_loop, daemon=True)
        thread.start()
        return {"ok": True, "state": "starting"}

    def stop(self) -> dict[str, object]:
        with self._lock:
            if self._state == "idle":
                return {"ok": True, "state": "idle"}
            self._stop_event.set()
            listener = self._listener
            self._listener = None
        if listener is not None:
            listener.stop()
        self._set_state("idle")
        self._emit({"type": "ended"})
        return {"ok": True, "state": "idle"}

    def set_muted(self, muted: bool) -> dict[str, object]:
        with self._lock:
            if muted:
                self._user_muted.set()
            else:
                self._user_muted.clear()
            self._refresh_mic()
            state = self._state
        self._emit({"type": "muted", "muted": muted})
        return {"ok": True, "muted": muted, "state": state}

    def _refresh_mic(self) -> None:
        speaking = self._state in ("thinking", "speaking")
        if self._user_muted.is_set() or speaking:
            self._mic_mute.set()
        else:
            self._mic_mute.clear()

    # ----------------------------------------------------------- session loop

    def _session_loop(self) -> None:
        current = settings.load()
        try:
            listener = Listener(
                on_transcript=self._on_transcript,
                whisper_model=str(current.get("whisper_model") or "tiny.en"),
                mic_name=str(current.get("mic_name") or ""),
                mute=self._mic_mute,
            )
            listener.start()
        except Exception as error:
            self._error = f"voice input unavailable: {error}"
            self._emit({"type": "error", "message": self._error})
            self._set_state("idle")
            return
        with self._lock:
            self._listener = listener
            if self._conversation_id <= 0:
                self._conversation_id = memory.create_conversation(title="Voice")
        self._set_state("listening")
        while not self._stop_event.is_set():
            self._stop_event.wait(0.25)
        listener.stop()

    # ------------------------------------------------------------ turn logic

    def _on_transcript(self, text: str) -> None:
        with self._lock:
            if self._state != "listening" or self._stop_event.is_set():
                return
            self._state = "thinking"
            self._refresh_mic()
            conversation_id = self._conversation_id
        self._emit({"type": "user", "text": text})
        self._run_turn(text, conversation_id)

    def _run_turn(self, text: str, conversation_id: int) -> None:
        current = settings.load()
        cancel = threading.Event()
        interrupted = threading.Event()
        sentences: queue.Queue[str | None] = queue.Queue()
        speaker = threading.Thread(
            target=self._speaker,
            args=(sentences, cancel, interrupted, current),
            daemon=True,
        )
        speaker.start()
        reply_parts: list[str] = []
        pending = ""
        history = memory.get_messages(
            conversation_id, limit=int(current.get("history_limit", 12))
        )
        memory.add_message(conversation_id, "user", text)
        try:
            for event in conversation.stream_reply(
                text,
                conversation_id,
                history=history,
                model=str(current.get("chat_model", "")),
                temperature=float(current.get("temperature", 0.7)),
                num_ctx=int(current.get("num_ctx", 2048)),
            ):
                if interrupted.is_set():
                    cancel.set()
                    break
                if event["type"] == "token":
                    token = str(event.get("content", ""))
                    reply_parts.append(token)
                    pending += token
                    while True:
                        match = _SENTENCE_SPLIT.search(pending)
                        if match is None:
                            break
                        sentence = pending[: match.end()].strip()
                        pending = pending[match.end() :]
                        if sentence:
                            sentences.put(sentence)
                elif event["type"] == "error":
                    self._error = str(event.get("message", ""))
                    self._emit({"type": "error", "message": self._error})
        finally:
            if pending.strip():
                sentences.put(pending.strip())
            sentences.put(None)
            speaker.join()
        reply = "".join(reply_parts).strip()
        if reply:
            self._emit({"type": "max", "text": reply})
        with self._lock:
            listener = self._listener
            self._state = "listening" if not self._stop_event.is_set() else "idle"
            if listener is not None:
                listener.drain()
                if interrupted.is_set():
                    listener.release_muted_tail(self._interrupt_at)
        with self._lock:
            self._refresh_mic()

    def _speaker(
        self,
        sentences: queue.Queue[str | None],
        cancel: threading.Event,
        interrupted: threading.Event,
        current: dict[str, object],
    ) -> None:
        voice = str(current.get("tts_voice") or "en_US-ryan-high")
        speed = float(current.get("tts_speed", 1.0))
        speaker_name = str(current.get("speaker_name") or "")
        while True:
            sentence = sentences.get()
            if sentence is None or interrupted.is_set():
                return
            try:
                samples, rate = render(sentence, voice_name=voice, speed=speed)
            except Exception as error:
                self._error = f"voice output unavailable: {error}"
                self._emit({"type": "error", "message": self._error})
                return
            if not samples.size:
                continue
            self._set_state("speaking")
            was_interrupted, at = duplex_play(
                samples, rate, self._listener_levels(), cancel, speaker_name
            )
            if was_interrupted:
                interrupted.set()
                cancel.set()
                with self._lock:
                    self._interrupt_at = at
                return
            with self._lock:
                if self._state == "speaking" and not self._stop_event.is_set():
                    self._state = "thinking"
                    self._refresh_mic()

    def _listener_levels(self) -> LevelMonitor:
        with self._lock:
            if self._listener is not None:
                return self._listener.levels
            return LevelMonitor()


SESSION = VoiceSession()
