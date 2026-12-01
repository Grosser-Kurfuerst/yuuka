#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

bool parse_int(const char * arg, int & value) {
    const char * end = arg + std::strlen(arg);
    const auto result = std::from_chars(arg, end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

bool parse_int(const std::string & arg, int & value) {
    return parse_int(arg.c_str(), value);
}

int fail(const char * message) {
    std::fprintf(stderr, "%s\n", message);
    return 1;
}

struct Request {
    std::string token_path;
    int prompt = 0;
    int chunk = 0;
    int warmups = 0;
    int repetitions = 0;
    int decode = 0;
    bool greedy = false;
    bool decode_once = false;
    std::string logit_path;
};

int measure_one(llama_context * context, int vocab_size, const Request & req) {
    std::vector<llama_token> tokens(
        static_cast<size_t>(req.prompt) + static_cast<size_t>(req.greedy ? 0 : req.decode));
    std::ifstream input(req.token_path, std::ios::binary | std::ios::ate);
    const auto file_size = input.tellg();
    const auto bytes = static_cast<std::streamsize>(tokens.size() * sizeof(tokens[0]));
    if (file_size < bytes || file_size % sizeof(tokens[0]) != 0 ||
        !input.seekg(0) || !input.read(reinterpret_cast<char *>(tokens.data()), bytes)) {
        return fail("could not read the requested token prefix");
    }
    for (llama_token token : tokens) {
        if (token < 0 || token >= vocab_size) return fail("token ID outside model vocabulary");
    }

    std::vector<llama_pos> positions(req.prompt);
    for (int i = 0; i < req.prompt; ++i) positions[i] = i;
    std::vector<int8_t> output_rows(req.prompt, 0);
    output_rows.back() = 1;
    std::vector<llama_batch> batches;
    for (int start = 0; start < req.prompt;) {
        const int rows = std::min(req.chunk, req.prompt - start);
        batches.push_back({rows, tokens.data() + start, nullptr, positions.data() + start,
                           nullptr, nullptr, output_rows.data() + start});
        start += rows;
    }

    std::vector<long long> samples;
    std::vector<long long> decode_samples;
    std::vector<long long> ttft_samples;
    std::vector<llama_token> decode_ids(req.greedy ? req.decode : 0);
    const float * logits = nullptr;
    for (int rep = -req.warmups; rep < req.repetitions; ++rep) {
        llama_memory_clear(llama_get_memory(context), false);
        llama_synchronize(context);
        const auto start = std::chrono::steady_clock::now();
        for (const auto & batch : batches) {
            if (llama_decode(context, batch) != 0) return fail("llama_decode failed");
        }
        // Fetching a row waits until the asynchronous device-to-host copy of
        // the requested logits completes.
        logits = llama_get_logits_ith(context, -1);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (logits == nullptr) return fail("missing final logits");
        if (rep >= 0) {
            samples.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
        }
        const bool run_decode = req.decode > 0 && (!req.decode_once || rep == req.repetitions - 1);
        if (run_decode) {
            llama_token token = 0;
            if (req.greedy) {
                token = std::max_element(logits, logits + vocab_size) - logits;
                if (rep >= 0) {
                    ttft_samples.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - start).count());
                }
            }
            const auto decode_start = std::chrono::steady_clock::now();
            for (int j = 0; j < req.decode; ++j) {
                if (req.greedy) {
                    if (j > 0) token = std::max_element(logits, logits + vocab_size) - logits;
                    decode_ids[j] = token;
                } else {
                    token = tokens[static_cast<size_t>(req.prompt) + static_cast<size_t>(j)];
                }
                llama_pos position = static_cast<llama_pos>(req.prompt) + static_cast<llama_pos>(j);
                int32_t n_seq_id = 1;
                llama_seq_id seq_id = 0;
                llama_seq_id * seq_ids[] = {&seq_id};
                int8_t output = 1;
                llama_batch batch{1, &token, nullptr, &position, &n_seq_id, seq_ids, &output};
                if (llama_decode(context, batch) != 0) return fail("llama_decode failed");
                logits = llama_get_logits_ith(context, -1);
                if (logits == nullptr) return fail("missing decode logits");
            }
            const auto decode_elapsed = std::chrono::steady_clock::now() - decode_start;
            if (rep >= 0) {
                decode_samples.push_back(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(decode_elapsed).count());
            }
        }
    }
    if (logits == nullptr) return fail("missing final logits rows");
    int top = 0;
    for (int i = 0; i < vocab_size; ++i) {
        if (!std::isfinite(logits[i])) return fail("nonfinite output logit");
        if (logits[i] > logits[top]) top = i;
    }
    if (!req.logit_path.empty() && req.logit_path != "-") {
        std::ofstream output(req.logit_path, std::ios::binary);
        output.write(reinterpret_cast<const char *>(logits),
                     static_cast<std::streamsize>(vocab_size) * sizeof(float));
        output.close();
        if (!output) return fail("could not write the final logit row");
    }
    std::printf("{\"prompt\":%d,\"chunk\":%d,\"warmup\":%d,\"top1\":%d,\"samples_ns\":[",
                req.prompt, req.chunk, req.warmups, top);
    for (size_t i = 0; i < samples.size(); ++i) {
        std::printf("%s%lld", i == 0 ? "" : ",", samples[i]);
    }
    if (req.decode > 0) {
        std::printf("],\"decode\":%d,\"decode_samples_ns\":[", req.decode);
        for (size_t i = 0; i < decode_samples.size(); ++i) {
            std::printf("%s%lld", i == 0 ? "" : ",", decode_samples[i]);
        }
    }
    if (req.greedy) {
        std::printf("],\"ttft_samples_ns\":[");
        for (size_t i = 0; i < ttft_samples.size(); ++i) {
            std::printf("%s%lld", i == 0 ? "" : ",", ttft_samples[i]);
        }
        std::printf("],\"decode_ids\":[");
        for (size_t i = 0; i < decode_ids.size(); ++i) {
            std::printf("%s%d", i == 0 ? "" : ",", decode_ids[i]);
        }
    }
    std::puts("]}");
    std::fflush(stdout);
    return 0;
}

int run_single(const char * model_path, const Request & req) {
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;
    model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, model_params), llama_model_free);
    if (!model) return fail("could not load the model");
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    llama_context_params params = llama_context_default_params();
    params.n_ctx = req.decode > 0 ? req.prompt + req.decode : req.prompt + 64;
    params.n_batch = req.chunk;
    params.n_ubatch = req.chunk;
    params.n_seq_max = 1;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), params), llama_free);
    if (!context) return fail("could not initialize inference context");

    return measure_one(context.get(), vocab_size, req);
}

int run_serve(const char * model_path, int max_prompt, int max_chunk, int max_decode) {
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;
    model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, model_params), llama_model_free);
    if (!model) return fail("could not load the model");
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    llama_context_params params = llama_context_default_params();
    params.n_ctx = max_prompt + std::max(64, max_decode);
    params.n_batch = max_chunk;
    params.n_ubatch = max_chunk;
    params.n_seq_max = 1;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), params), llama_free);
    if (!context) return fail("could not initialize inference context");

    std::string line;
    int line_no = 0;
    while (std::getline(std::cin, line)) {
        ++line_no;
        std::istringstream iss(line);
        std::string token_path, prompt_s, chunk_s, warmup_s, reps_s, decode_s, mode, logit_path, extra;
        if (!(iss >> token_path)) continue;
        if (token_path[0] == '#') continue;
        if (!(iss >> prompt_s >> chunk_s >> warmup_s >> reps_s >> decode_s >> mode >> logit_path) ||
            (iss >> extra)) {
            std::fprintf(stderr, "stdin line %d: expected 8 fields\n", line_no);
            return 2;
        }
        Request req;
        req.token_path = token_path;
        req.logit_path = logit_path;
        if (!parse_int(prompt_s, req.prompt) || !parse_int(chunk_s, req.chunk) ||
            !parse_int(warmup_s, req.warmups) || !parse_int(reps_s, req.repetitions) ||
            !parse_int(decode_s, req.decode)) {
            std::fprintf(stderr, "stdin line %d: invalid integer field\n", line_no);
            return 2;
        }
        if (mode == "none") {
            if (req.decode != 0) {
                std::fprintf(stderr, "stdin line %d: mode none requires decode == 0\n", line_no);
                return 2;
            }
        } else if (mode == "fixed") {
            if (req.decode <= 0) {
                std::fprintf(stderr, "stdin line %d: mode fixed requires decode > 0\n", line_no);
                return 2;
            }
        } else if (mode == "fixed-once") {
            if (req.decode <= 0) {
                std::fprintf(stderr, "stdin line %d: mode fixed-once requires decode > 0\n", line_no);
                return 2;
            }
            req.decode_once = true;
        } else if (mode == "greedy") {
            if (req.decode <= 0) {
                std::fprintf(stderr, "stdin line %d: mode greedy requires decode > 0\n", line_no);
                return 2;
            }
            req.greedy = true;
        } else if (mode == "greedy-once") {
            if (req.decode <= 0) {
                std::fprintf(stderr, "stdin line %d: mode greedy-once requires decode > 0\n", line_no);
                return 2;
            }
            req.greedy = true;
            req.decode_once = true;
        } else {
            std::fprintf(stderr, "stdin line %d: unsupported decode_mode %s\n", line_no, mode.c_str());
            return 2;
        }
        if (req.prompt <= 0 || req.prompt > max_prompt ||
            req.chunk <= 0 || req.chunk > max_chunk ||
            req.warmups < 0 || req.repetitions <= 0 ||
            req.decode < 0 || req.decode > max_decode) {
            std::fprintf(stderr, "stdin line %d: request out of configured bounds\n", line_no);
            return 2;
        }
        const int status = measure_one(context.get(), vocab_size, req);
        if (status != 0) return status;
    }
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--serve") == 0) {
        int max_prompt = 0, max_chunk = 0, max_decode = 64;
        if ((argc != 5 && argc != 6) ||
            !parse_int(argv[3], max_prompt) || !parse_int(argv[4], max_chunk) ||
            (argc == 6 && !parse_int(argv[5], max_decode)) ||
            max_prompt <= 0 || max_prompt > std::numeric_limits<int>::max() - 64 ||
            max_chunk <= 0 || max_decode < 0 ||
            max_decode > std::numeric_limits<int>::max() - max_prompt) {
            std::fprintf(stderr,
                         "usage: %s --serve MODEL MAX_PROMPT MAX_CHUNK [MAX_DECODE]\n",
                         argv[0]);
            return 2;
        }
        ggml_backend_load_all();
        llama_backend_init();
        const int status = run_serve(argv[2], max_prompt, max_chunk, max_decode);
        llama_backend_free();
        return status;
    }

    Request req;
    bool mode_ok = true;
    if (argc == 10) {
        if (std::strcmp(argv[9], "greedy") == 0) {
            req.greedy = true;
        } else if (std::strcmp(argv[9], "greedy-once") == 0) {
            req.greedy = true;
            req.decode_once = true;
        } else if (std::strcmp(argv[9], "fixed-once") == 0) {
            req.decode_once = true;
        } else {
            mode_ok = false;
        }
    }
    if ((argc != 8 && argc != 9 && argc != 10) || !mode_ok ||
        !parse_int(argv[3], req.prompt) || !parse_int(argv[4], req.chunk) ||
        !parse_int(argv[5], req.warmups) || !parse_int(argv[6], req.repetitions) ||
        req.prompt <= 0 || req.prompt > std::numeric_limits<int>::max() - 64 ||
        (argc >= 9 && (!parse_int(argv[8], req.decode) || req.decode < 0 ||
                       req.decode > std::numeric_limits<int>::max() - req.prompt)) ||
        ((req.greedy || req.decode_once) && req.decode == 0) ||
        req.chunk <= 0 || req.warmups < 0 || req.repetitions <= 0) {
        std::fprintf(stderr,
                     "usage: %s MODEL TOKEN_FILE PROMPT CHUNK WARMUP REPS LOGITS [DECODE [greedy|greedy-once|fixed-once]]\n"
                     "       %s --serve MODEL MAX_PROMPT MAX_CHUNK [MAX_DECODE]\n",
                     argv[0], argv[0]);
        return 2;
    }
    req.token_path = argv[2];
    req.logit_path = argv[7];
    if (!req.greedy) {
        req.chunk = std::min(req.chunk, req.prompt);
    }
    ggml_backend_load_all();
    llama_backend_init();
    const int status = run_single(argv[1], req);
    llama_backend_free();
    return status;
}
