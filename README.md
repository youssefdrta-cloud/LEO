# M.A.X.

Private, offline-first personal AI with continuous voice conversation.
Everything runs on your machine. No API keys, no cloud, no telemetry.

## What works

- **Chat** — streaming replies from a local model via Ollama, conversation
  history, searchable past conversations.
- **Voice mode** — click **Voice mode** in the sidebar, press
  **Start conversation**, and just talk. MAX listens continuously, thinks,
  and answers out loud with a natural local voice. You can interrupt him
  mid-sentence (barge-in); he stops and hears what you said over him.
  The session runs until you press **End conversation**.
- **Memory** — MAX extracts facts you share ("my name is…", "i love…"),
  stores them locally, and uses them in later conversations. Inspect,
  correct, delete, or wipe everything in the **Memory** panel.
- **Settings** — performance mode (lightweight / balanced / advanced),
  model choice, creativity, history depth.
- **Diagnostics** — hardware and engine status, offline by default.

## Requirements

- Windows 10/11 (works elsewhere too), 8 GB RAM is enough.
- [Python 3.10+](https://www.python.org/downloads/) — tick "Add to PATH".
- [Ollama](https://ollama.com/download) — the local inference engine.

## Install

```bat
cd path\to\M.A.X.
py -3 -m venv .venv
.venv\Scripts\pip install faster-whisper sounddevice piper-tts numpy
.venv\Scripts\python -m piper_tts.download_voices en_US-ryan-high --download-dir voices
ollama pull qwen2.5-coder:3b
```

On an 8 GB laptop the default **balanced** mode uses `qwen2.5-coder:3b`
with Whisper `small.en`; **lightweight** mode uses `qwen2.5:1.5b` and
`tiny.en` if RAM is tight.

## Run

```bat
.venv\Scripts\python max_server.py
```

Open **http://127.0.0.1:8750** — chat opens immediately. First voice start
loads the Whisper model (1–2 minutes the first time only).

## Privacy

- The server binds to `127.0.0.1` only — nothing outside your machine
  can reach it.
- Conversations, memories, and settings stay in `data/` next to the code.
- No analytics, no telemetry, no network calls during conversation.
- Ollama runs locally; models are downloaded once by you.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| "engine offline" | Start Ollama (`ollama serve` or the desktop app), then refresh. |
| No model installed | `ollama pull qwen2.5-coder:3b` |
| "voice input unavailable" | Check a microphone is connected and not used exclusively by another app. |
| "voice model missing" | Run the piper download command from Install again. |
| MAX interrupts himself | Use headphones, or raise speaker volume separation; his barge-in detector listens for loud room audio while he talks. |
| Slow first reply | First run loads models into RAM; later replies are faster. |
