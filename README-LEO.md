# LEO

A private, offline AI companion — built natively in C++.
Learns with you, keeps you focused, runs entirely on your own hardware.
No API keys, no cloud, no subscriptions.

## Stage 1A — native inference core (current)

| File | Purpose |
| --- | --- |
| `stage1a/leo_infer.cpp` | Loads a GGUF model, streams tokens, reports model load time, time-to-first-token, tokens/s and peak RAM. |
| `stage1a/CMakeLists.txt` | Builds `leo_infer` and the llama.cpp core library. |
| `stage1a/make_test_gguf.py` | Generates a ~200 KB random-weight test model so you can verify the toolchain before downloading a real model. |

## Windows 11 setup (one time)

1. Install **Git**: https://git-scm.com/download/win
2. Install **Visual Studio Build Tools 2022** (free, "Desktop development with C++" workload):
   direct installer: https://aka.ms/vs/17/release/vs_BuildTools.exe

## Build

Open **"x64 Native Tools Command Prompt for VS 2022"** from the Start menu:

```bat
cd C:\Users\shere\Documents
git clone https://github.com/youssefdrta-cloud/M.A.X. LEO
cd LEO
git clone --depth 1 https://github.com/ggml-org/llama.cpp

cmake -B build -S stage1a -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Executable: `build\stage1a\Release\leo_infer.exe`

## Step 1 — verify the toolchain (no download)

```bat
py -3 stage1a\make_test_gguf.py
build\stage1a\Release\leo_infer.exe --model models\max-test-260k.gguf --max-tokens 48
```

Gibberish output is expected — the test model has random weights. What matters: the
measurements block prints without errors.

## Step 2 — run a real model

Either download one (e.g. Qwen2.5-0.5B-Instruct Q4_K_M, ~400 MB) or re-use what
Ollama already downloaded: copy the largest file from
`C:\Users\shere\.ollama\models\blobs\` into `models\` and rename it, e.g. `qwen.gguf`.

```bat
build\stage1a\Release\leo_infer.exe --model models\qwen.gguf --max-tokens 128
```

Options: `--prompt "..."` · `--max-tokens N` · `--threads N` · `--temp F` · `--seed N`

## Roadmap

- **Stage 1B** — interactive chat loop, chat templates, Arabic support in prompts
- **Stage 2** — microphone capture + whisper.cpp speech recognition
- **Stage 3** — local speech synthesis, continuous interruptible voice sessions
- **Stage 4** — study/focus features, long-term memory (SQLite)
- **Stage 5** — Android port (after Windows works end-to-end)

All numbers printed by LEO's tools are measured on your machine — never invented.
