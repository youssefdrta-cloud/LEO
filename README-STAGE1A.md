# MAX — Stage 1A: Native C++ Inference (Windows)

The foundation of the new MAX: native C++ inference on [llama.cpp](https://github.com/ggml-org/llama.cpp).
No Python, no cloud, no API keys. This stage proves the inference core:
loading a GGUF model, streaming tokens, and measuring exactly what the
hardware delivers.

## What's in this folder

| File | Purpose |
| --- | --- |
| `stage1a/max_infer.cpp` | The inference test program: loads a GGUF model, streams tokens to stdout, reports model load time, time-to-first-token (TTFT), tokens/s and peak RAM. |
| `stage1a/CMakeLists.txt` | Builds `max_infer` and the llama.cpp core library (examples/tests/server disabled). |
| `stage1a/make_test_gguf.py` | Generates `models/max-test-260k.gguf`, a ~200 KB random-weight test model, so you can verify the toolchain before downloading a real model. |

## Windows 11 setup (one time)

1. Install **Git**: <https://git-scm.com/download/win>
2. Install **Visual Studio Build Tools 2022** (free):
   <https://visualstudio.microsoft.com/visual-studio-build-tools/> —
   select the **"Desktop development with C++"** workload.

## Build

Open **"x64 Native Tools Command Prompt for VS 2022"** (from the Start menu),
then:

```bat
cd C:\Users\shere\Documents
git clone https://github.com/youssefdrta-cloud/M.A.X. MAX
cd MAX
git clone --depth 1 https://github.com/ggml-org/llama.cpp

cmake -B build -S stage1a -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

The executable lands at `build\stage1a\Release\max_infer.exe`.

## Step 1 — verify the toolchain (no download needed)

```bat
py -3 stage1a\make_test_gguf.py
build\stage1a\Release\max_infer.exe --model models\max-test-260k.gguf --max-tokens 48
```

The output text is gibberish — that is expected: the test model has random
weights and only exists to prove the C++ pipeline runs. Check that the
measurements block prints without errors.

## Step 2 — run a real model

Download a real GGUF (pick one):

- **Qwen2.5 0.5B Instruct Q4_K_M (~400 MB)** — good for 8 GB RAM:
  <https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf>
- **Re-use what Ollama already downloaded** (zero extra download):
  Ollama stores models as raw GGUF files in
  `C:\Users\shere\.ollama\models\blobs\` — copy the largest file (no
  extension) into `models\` and rename it, e.g. `qwen2.5-coder-3b.gguf`.

```bat
build\stage1a\Release\max_infer.exe --model models\qwen2.5-coder-3b.gguf --max-tokens 128
```

Options: `--prompt "..."` · `--max-tokens N` · `--threads N` · `--temp F` · `--seed N`

## What the measurements mean

- **model load** — time from file read to ready (happens once per session in the real MAX; not per turn).
- **TTFT** — total time until the first audible-word candidate exists (here: first token; in the full app it becomes time until the TTS engine receives the first sentence).
- **tokens/s** — generation speed; on an i3-N305 expect roughly 5–15 tok/s for a 3B Q4 model and much faster for 0.5B.
- **peak RAM** — the number that decides which model fits next to the Whisper and TTS engines.

Numbers printed by this tool come from your actual machine — they are
measured, not claimed.

## Current limitations (Stage 1A)

- Console output only; no chat loop yet (Stage 1B adds interactive multi-turn).
- Prompt is used as-is; no chat template wrapping yet.
- No Arabic-specific handling yet — comes with the voice stages.
- No GPU offload (i3-N305 integrated graphics stay idle on purpose; CPU inference is the reliable baseline).
- Android port deliberately untouched until Windows works end-to-end.
