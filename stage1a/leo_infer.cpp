// LEO Stage 1A — native C++ inference test on llama.cpp.
//
// Loads a GGUF model, streams generated tokens to stdout, and reports:
//   - model load time
//   - time to first token (TTFT)
//   - generation speed (tokens/s)
//   - peak RAM consumption
//
// Build (from the folder that contains llama.cpp/ and stage1a/):
//   cmake -B build -S stage1a -DCMAKE_BUILD_TYPE=Release
//   cmake --build build --config Release
// Run:
//   ./build/stage1a/leo_infer --model models/<model>.gguf --prompt "hi"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "llama.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
static size_t peak_ram_bytes() {
    PROCESS_MEMORY_COUNTERS pmc{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return 0;
    return pmc.PeakWorkingSetSize;
}
#else
#include <sys/resource.h>
static size_t peak_ram_bytes() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<size_t>(usage.ru_maxrss) * 1024;
}
#endif

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

struct Args {
    std::string model;
    std::string prompt = "Hello! Introduce yourself in two sentences.";
    int max_tokens = 128;
    int threads = 0;               // 0 = llama.cpp decides
    float temperature = 0.7f;
    uint32_t seed = 42;
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 < argc) return argv[++i];
            return {};
        };
        if (arg == "--model") args.model = next();
        else if (arg == "--prompt") args.prompt = next();
        else if (arg == "--max-tokens") args.max_tokens = std::atoi(next().c_str());
        else if (arg == "--threads") args.threads = std::atoi(next().c_str());
        else if (arg == "--temp") args.temperature = std::atof(next().c_str());
        else if (arg == "--seed") args.seed = static_cast<uint32_t>(std::stoul(next()));
    }
    return args;
}

std::vector<llama_token> tokenize(const llama_vocab* vocab, const std::string& text, bool add_bos) {
    int n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, add_bos, true);
    if (n < 0) n = -n;
    if (n <= 0) return {};
    std::vector<llama_token> tokens(static_cast<size_t>(n));
    const int written = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                       tokens.data(), n, add_bos, true);
    if (written < 0) return {};
    tokens.resize(static_cast<size_t>(written));
    return tokens;
}

struct BatchGuard {
    llama_batch batch{};
    ~BatchGuard() { llama_batch_free(batch); }
};

// Build a decode batch of `n` tokens continuing from position `pos0`.
// Logits are requested only for the final token (that is the next-token
// distribution we sample from).
llama_batch make_batch(const std::vector<llama_token>& tokens, llama_pos pos0) {
    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i] = tokens[i];
        batch.pos[i] = pos0 + static_cast<llama_pos>(i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == tokens.size()) ? 1 : 0;
    }
    batch.n_tokens = static_cast<int32_t>(tokens.size());
    return batch;
}

} // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    if (args.model.empty()) {
        std::fprintf(stderr, "usage: leo_infer --model <path.gguf> [--prompt \"...\"] "
                             "[--max-tokens N] [--threads N] [--temp F] [--seed N]\n");
        return 1;
    }

    llama_backend_init();

    const auto t_start = Clock::now();

    llama_model_params mparams = llama_model_default_params();
    llama_model* model = llama_model_load_from_file(args.model.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "error: failed to load model '%s'\n", args.model.c_str());
        llama_backend_free();
        return 1;
    }
    const auto t_loaded = Clock::now();

    char desc[128] = {};
    llama_model_desc(model, desc, sizeof(desc));

    const llama_vocab* vocab = llama_model_get_vocab(model);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    if (args.threads > 0) {
        cparams.n_threads = args.threads;
        cparams.n_threads_batch = args.threads;
    }
    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const bool add_bos = llama_vocab_get_add_bos(vocab);
    std::vector<llama_token> prompt_tokens = tokenize(vocab, args.prompt, add_bos);
    if (prompt_tokens.empty()) {
        std::fprintf(stderr, "error: prompt produced no tokens\n");
        return 1;
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler* smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(args.temperature));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(args.seed));

    std::fprintf(stdout, "model:      %s\n", desc);
    std::fprintf(stdout, "prompt:     \"%s\" (%d tokens)\n", args.prompt.c_str(),
                 static_cast<int>(prompt_tokens.size()));
    std::fprintf(stdout, "reply:      ");

    std::fflush(stdout);

    llama_pos n_pos = 0;
    int n_generated = 0;
    double ttft_ms = 0.0;
    double gen_ms = 0.0;
    std::string reply;

    // ---- prompt evaluation -------------------------------------------------
    {
        BatchGuard prompt_batch{ make_batch(prompt_tokens, n_pos) };
        if (llama_decode(ctx, prompt_batch.batch) != 0) {
            std::fprintf(stderr, "\nerror: prompt evaluation failed\n");
            return 1;
        }
        n_pos += static_cast<llama_pos>(prompt_tokens.size());
    }

    // ---- token-by-token generation (true streaming) -------------------------
    std::vector<llama_token> next(1);
    while (n_generated < args.max_tokens) {
        const auto t0 = Clock::now();
        const llama_token token = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, token)) break;

        char piece[64];
        const int n_piece = llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, false);
        if (n_piece > 0) reply.append(piece, static_cast<size_t>(n_piece));
        std::fwrite(piece, 1, static_cast<size_t>(n_piece > 0 ? n_piece : 0), stdout);
        std::fflush(stdout);

        if (n_generated == 0) ttft_ms = elapsed_ms(t_start, Clock::now());

        next[0] = token;
        BatchGuard step_batch{ make_batch(next, n_pos) };
        if (llama_decode(ctx, step_batch.batch) != 0) {
            std::fprintf(stderr, "\nerror: generation failed\n");
            return 1;
        }
        n_pos += 1;
        gen_ms += elapsed_ms(t0, Clock::now());
        ++n_generated;
    }

    const auto t_end = Clock::now();

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    const double gen_only_ms = gen_ms;
    std::fprintf(stdout,
                 "\n\n--- measurements -------------------------------------------------\n"
                 "model load:        %8.1f ms\n"
                 "TTFT (load+eval):  %8.1f ms\n"
                 "tokens generated:  %8d\n"
                 "generation time:   %8.1f ms\n"
                 "tokens/s:          %8.1f\n"
                 "peak RAM:          %8.1f MiB\n"
                 "------------------------------------------------------------------\n",
                 elapsed_ms(t_start, t_loaded),
                 ttft_ms,
                 n_generated,
                 gen_only_ms,
                 gen_only_ms > 0 ? n_generated * 1000.0 / gen_only_ms : 0.0,
                 static_cast<double>(peak_ram_bytes()) / (1024.0 * 1024.0));
    return 0;
}
