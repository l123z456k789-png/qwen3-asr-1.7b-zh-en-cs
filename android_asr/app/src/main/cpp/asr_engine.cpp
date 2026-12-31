#include "asr_engine.h"

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define LOG_TAG "Qwen3ASR"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#else
#define LOGI(...) do { std::fprintf(stderr, "[I] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define LOGW(...) do { std::fprintf(stderr, "[W] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define LOGE(...) do { std::fprintf(stderr, "[E] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

namespace qwen3asr {

namespace {

constexpr int32_t kContextSize = 4096;
constexpr int32_t kBatchSize = 512;
constexpr int32_t kExpectedSampleRate = 16000;
constexpr int32_t kMinThreads = 1;
constexpr int32_t kMaxThreads = 8;

std::once_flag g_backend_init_flag;

void llamaLogCallback(enum ggml_log_level level, const char * text, void * /*user_data*/) {
    if (!text) return;
#if defined(__ANDROID__)
    int prio = ANDROID_LOG_DEBUG;
    if (level == GGML_LOG_LEVEL_ERROR) prio = ANDROID_LOG_ERROR;
    else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_INFO) prio = ANDROID_LOG_INFO;
    else return; // skip verbose debug/cont spam in logcat
    __android_log_write(prio, "Qwen3ASR-llama", text);
#else
    if (level >= GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    }
#endif
}

void ensureBackendInit() {
    std::call_once(g_backend_init_flag, []() {
        llama_log_set(llamaLogCallback, nullptr);
        mtmd_helper_log_set(llamaLogCallback, nullptr);
        llama_backend_init();
        LOGI("llama backend initialized");
    });
}

int32_t clampThreads(int32_t n) {
    return std::max(kMinThreads, std::min(kMaxThreads, n));
}

int64_t nowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

void replaceAll(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool hasRepeatLoop(const std::vector<llama_token> & tokens) {
    const size_t n = tokens.size();
    // Break if an identical 1..6 token span repeats consecutively >= 12 times
    constexpr size_t kMinRepeats = 12;
    for (size_t span = 1; span <= 6; ++span) {
        const size_t need = span * kMinRepeats;
        if (n < need) continue;
        bool repeated = true;
        const size_t base = n - span;
        for (size_t r = 1; r < kMinRepeats && repeated; ++r) {
            const size_t off = n - (r + 1) * span;
            for (size_t j = 0; j < span; ++j) {
                if (tokens[off + j] != tokens[base + j]) {
                    repeated = false;
                    break;
                }
            }
        }
        if (repeated) return true;
    }
    return false;
}

} // namespace

AsrEngine::AsrEngine() {
    ensureBackendInit();
}

AsrEngine::~AsrEngine() {
    unload();
}

bool AsrEngine::abortCallback(void * user_data) {
    auto * self = static_cast<AsrEngine *>(user_data);
    return self && self->cancel_flag_.load(std::memory_order_relaxed);
}

void AsrEngine::unloadLocked() {
    if (mctx_) {
        mtmd_free(mctx_);
        mctx_ = nullptr;
    }
    if (lctx_) {
        llama_free(lctx_);
        lctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    loaded_decoder_path_.clear();
    loaded_mmproj_path_.clear();
    loaded_threads_ = 0;
    loaded_atomic_.store(false, std::memory_order_release);
}

void AsrEngine::unload() {
    cancel_flag_.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lock(mutex_);
    if (loaded_atomic_.load(std::memory_order_relaxed) || model_ || lctx_ || mctx_) {
        LOGI("Unloading model & contexts");
    }
    unloadLocked();
    cancel_flag_.store(false, std::memory_order_release);
}

bool AsrEngine::isLoaded() const {
    return loaded_atomic_.load(std::memory_order_acquire);
}

void AsrEngine::cancel() {
    cancel_flag_.store(true, std::memory_order_release);
}

int32_t AsrEngine::getThreads() const {
    return desired_threads_.load(std::memory_order_relaxed);
}

bool AsrEngine::initMtmdLocked(int32_t n_threads, std::string & err_out) {
    if (mctx_) {
        mtmd_free(mctx_);
        mctx_ = nullptr;
    }
    mtmd_context_params mtparams = mtmd_context_params_default();
    mtparams.use_gpu = false;
    mtparams.print_timings = false;
    mtparams.n_threads = n_threads;
    mtparams.warmup = false;
    mtparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

    mctx_ = mtmd_init_from_file(loaded_mmproj_path_.c_str(), model_, mtparams);
    if (!mctx_) {
        err_out = "Failed to initialize mtmd context from mmproj: " + loaded_mmproj_path_;
        return false;
    }
    if (!mtmd_support_audio(mctx_)) {
        mtmd_free(mctx_);
        mctx_ = nullptr;
        err_out = "Loaded mmproj does not support audio input";
        return false;
    }
    const int sr = mtmd_get_audio_sample_rate(mctx_);
    if (sr != kExpectedSampleRate) {
        LOGW("mmproj reports sample rate %d Hz (expected %d Hz)", sr, kExpectedSampleRate);
    }
    return true;
}

bool AsrEngine::setThreads(int32_t n_threads) {
    const int32_t clamped = clampThreads(n_threads);
    desired_threads_.store(clamped, std::memory_order_relaxed);

    std::lock_guard<std::mutex> lock(mutex_);
    if (!model_ || !lctx_ || !mctx_) {
        return true;
    }
    if (clamped == loaded_threads_) {
        return true;
    }
    LOGI("Updating thread count: %d -> %d", loaded_threads_, clamped);
    llama_set_n_threads(lctx_, clamped, clamped);
    std::string err;
    if (!initMtmdLocked(clamped, err)) {
        LOGE("setThreads failed to re-init mtmd: %s", err.c_str());
        unloadLocked();
        return false;
    }
    loaded_threads_ = clamped;
    return true;
}

LoadResult AsrEngine::load(const std::string & decoder_path,
                           const std::string & mmproj_path,
                           int32_t n_threads) {
    LoadResult res;
    const int32_t threads = clampThreads(n_threads);
    desired_threads_.store(threads, std::memory_order_relaxed);

    std::lock_guard<std::mutex> lock(mutex_);
    cancel_flag_.store(false, std::memory_order_release);

    if (loaded_atomic_.load(std::memory_order_relaxed) &&
        loaded_decoder_path_ == decoder_path &&
        loaded_mmproj_path_ == mmproj_path) {
        if (loaded_threads_ != threads) {
            llama_set_n_threads(lctx_, threads, threads);
            std::string err;
            if (!initMtmdLocked(threads, err)) {
                unloadLocked();
                res.error = err;
                return res;
            }
            loaded_threads_ = threads;
        }
        res.ok = true;
        res.load_ms = 0;
        return res;
    }

    const int64_t t0 = nowMs();
    unloadLocked();

    ensureBackendInit();
    LOGI("Loading decoder=%s mmproj=%s threads=%d",
         decoder_path.c_str(), mmproj_path.c_str(), threads);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    mparams.check_tensors = false;

    model_ = llama_model_load_from_file(decoder_path.c_str(), mparams);
    if (!model_) {
        res.error = "Failed to load decoder GGUF: " + decoder_path;
        LOGE("%s", res.error.c_str());
        unloadLocked();
        return res;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = kContextSize;
    cparams.n_batch = kBatchSize;
    cparams.n_ubatch = kBatchSize;
    cparams.n_seq_max = 1;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.offload_kqv = false;
    cparams.no_perf = true;
    cparams.abort_callback = &AsrEngine::abortCallback;
    cparams.abort_callback_data = this;

    lctx_ = llama_init_from_model(model_, cparams);
    if (!lctx_) {
        res.error = "Failed to create llama context";
        LOGE("%s", res.error.c_str());
        unloadLocked();
        return res;
    }

    loaded_decoder_path_ = decoder_path;
    loaded_mmproj_path_ = mmproj_path;
    std::string mtmd_err;
    if (!initMtmdLocked(threads, mtmd_err)) {
        res.error = mtmd_err;
        LOGE("%s", res.error.c_str());
        unloadLocked();
        return res;
    }

    loaded_threads_ = threads;
    loaded_atomic_.store(true, std::memory_order_release);
    res.ok = true;
    res.load_ms = nowMs() - t0;
    LOGI("Model loaded in %lld ms (threads=%d, sr=%d)",
         static_cast<long long>(res.load_ms), threads, mtmd_get_audio_sample_rate(mctx_));
    return res;
}

std::string AsrEngine::trim(const std::string & s) {
    size_t start = 0;
    while (start < s.size() &&
           (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start &&
           (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string AsrEngine::buildPrompt(const std::string & hotwords, bool force_chinese) {
    const std::string hw = trim(hotwords);
    std::string sys_ctx;
    if (!hw.empty()) {
        // Canonical UTF-8 prefix: "热词"
        static const std::string kPrefixZh = "\xE7\x83\xAD\xE8\xAF\x8D";
        if (hw.rfind(kPrefixZh, 0) == 0) {
            sys_ctx = hw;
        } else {
            // "热词："
            sys_ctx = kPrefixZh + "\xEF\xBC\x9A" + hw;
        }
    }

    const char * marker = mtmd_default_marker();
    std::string prompt;
    prompt.reserve(sys_ctx.size() + 160);
    prompt += "<|im_start|>system\n";
    prompt += sys_ctx;
    prompt += "<|im_end|>\n<|im_start|>user\n";
    prompt += (marker ? marker : "<__media__>");
    prompt += "<|im_end|>\n<|im_start|>assistant\n";
    if (force_chinese) {
        prompt += "language Chinese<asr_text>";
    }
    return prompt;
}

void AsrEngine::parseAsrOutput(const std::string & raw,
                               bool force_chinese,
                               std::string & out_lang,
                               std::string & out_text) {
    static const std::string kTag = "<asr_text>";
    std::string lang;
    std::string text = raw;

    if (force_chinese) {
        lang = "Chinese";
        const size_t pos = raw.rfind(kTag);
        if (pos != std::string::npos) {
            text = raw.substr(pos + kTag.size());
        }
    } else {
        const size_t pos = raw.rfind(kTag);
        if (pos != std::string::npos) {
            std::string left = raw.substr(0, pos);
            const size_t lpos = left.rfind("language");
            if (lpos != std::string::npos) {
                left = left.substr(lpos + 8);
            }
            lang = trim(left);
            text = raw.substr(pos + kTag.size());
        }
    }

    replaceAll(text, "<|im_end|>", "");
    replaceAll(text, "<|endoftext|>", "");
    replaceAll(text, "<|im_start|>", "");
    out_lang = trim(lang);
    out_text = trim(text);
}

TranscribeResult AsrEngine::runWithBitmapLocked(mtmd_bitmap * bmp,
                                                double audio_duration_s,
                                                bool force_chinese,
                                                const std::string & hotwords,
                                                int32_t max_tokens) {
    TranscribeResult res;
    res.audio_duration_s = audio_duration_s;

    if (!model_ || !lctx_ || !mctx_) {
        res.error = "Engine not loaded";
        return res;
    }

    const int64_t t_start = nowMs();
    cancel_flag_.store(false, std::memory_order_release);

    const std::string prompt = buildPrompt(hotwords, force_chinese);
    const mtmd_input_text inp = {
        /* text          = */ prompt.c_str(),
        /* text_len      = */ prompt.size(),
        /* add_special   = */ false,
        /* parse_special = */ true,
    };

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (!chunks) {
        res.error = "mtmd_input_chunks_init failed";
        return res;
    }

    const mtmd_bitmap * bmp_list[1] = { bmp };
    const int32_t tok_rc = mtmd_tokenize(mctx_, chunks, &inp, bmp_list, 1);
    if (tok_rc != 0) {
        mtmd_input_chunks_free(chunks);
        res.error = "mtmd_tokenize failed (code " + std::to_string(tok_rc) + ")";
        return res;
    }

    const int32_t max_tok = std::max(32, std::min(1024, max_tokens));
    llama_memory_clear(llama_get_memory(lctx_), true);

    llama_pos n_past = 0;
    const int32_t eval_rc = mtmd_helper_eval_chunks(
        mctx_, lctx_, chunks,
        /* n_past      = */ 0,
        /* seq_id      = */ 0,
        /* n_batch     = */ kBatchSize,
        /* logits_last = */ true,
        /* new_n_past  = */ &n_past
    );
    mtmd_input_chunks_free(chunks);

    if (cancel_flag_.load(std::memory_order_acquire)) {
        res.cancelled = true;
        res.error = "Cancelled";
        res.elapsed_ms = nowMs() - t_start;
        return res;
    }
    if (eval_rc != 0) {
        res.error = "mtmd_helper_eval_chunks failed (code " + std::to_string(eval_rc) + ")";
        res.elapsed_ms = nowMs() - t_start;
        return res;
    }

    const int64_t t_prefill_done = nowMs();
    res.prefill_ms = t_prefill_done - t_start;

    const llama_vocab * vocab = llama_model_get_vocab(model_);
    llama_sampler * smpl = llama_sampler_init_greedy();
    llama_batch_ext * batch = llama_batch_ext_init(lctx_);
    if (!smpl || !batch) {
        if (batch) llama_batch_ext_free(batch);
        if (smpl) llama_sampler_free(smpl);
        res.error = "Failed to initialize greedy sampler or batch";
        res.elapsed_ms = nowMs() - t_start;
        return res;
    }

    std::string raw_output;
    raw_output.reserve(512);
    std::vector<llama_token> generated;
    generated.reserve(max_tok);
    char piece_buf[256];

    for (int32_t i = 0; i < max_tok; ++i) {
        if (cancel_flag_.load(std::memory_order_acquire)) {
            res.cancelled = true;
            break;
        }
        if (n_past >= kContextSize - 1) {
            LOGW("Reached context limit %d", kContextSize);
            break;
        }

        const llama_token tok = llama_sampler_sample(smpl, lctx_, -1);
        if (tok == LLAMA_TOKEN_NULL || llama_vocab_is_eog(vocab, tok)) {
            break;
        }

        generated.push_back(tok);
        const int32_t n_bytes = llama_token_to_piece(vocab, tok, piece_buf, sizeof(piece_buf), 0, true);
        if (n_bytes > 0) {
            raw_output.append(piece_buf, static_cast<size_t>(n_bytes));
        } else if (n_bytes < 0) {
            std::string big(static_cast<size_t>(-n_bytes), '\0');
            const int32_t n2 = llama_token_to_piece(vocab, tok, big.data(), static_cast<int32_t>(big.size()), 0, true);
            if (n2 > 0) {
                raw_output.append(big.data(), static_cast<size_t>(n2));
            }
        }

        if (hasRepeatLoop(generated)) {
            LOGW("Detected repeat loop at %zu tokens; stopping early", generated.size());
            break;
        }

        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
        if (idx < 0) {
            res.error = "llama_batch_ext_add_token failed";
            break;
        }
        const llama_pos pos_arr[4] = { n_past, n_past, n_past, 0 };
        llama_batch_ext_set_pos(batch, idx, pos_arr);
        llama_batch_ext_set_output_logits(batch, idx, true);
        ++n_past;

        const int32_t dec_rc = llama_process(lctx_, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (dec_rc != 0) {
            if (cancel_flag_.load(std::memory_order_acquire)) {
                res.cancelled = true;
            } else {
                res.error = "llama_process decode failed (code " + std::to_string(dec_rc) + ")";
            }
            break;
        }
    }

    llama_batch_ext_free(batch);
    llama_sampler_free(smpl);

    const int64_t t_end = nowMs();
    res.decode_ms = t_end - t_prefill_done;
    res.elapsed_ms = t_end - t_start;
    res.output_tokens = static_cast<int32_t>(generated.size());
    if (audio_duration_s > 0.001) {
        res.rtf = (static_cast<double>(res.elapsed_ms) / 1000.0) / audio_duration_s;
    }

    if (res.cancelled) {
        res.error = "Cancelled";
        return res;
    }
    if (!res.error.empty()) {
        return res;
    }

    parseAsrOutput(raw_output, force_chinese, res.detected_lang, res.text);
    res.ok = true;
    LOGI("Transcribed %.2fs audio in %lldms (prefill=%lldms decode=%lldms tok=%d rtf=%.3f lang=%s)",
         res.audio_duration_s,
         static_cast<long long>(res.elapsed_ms),
         static_cast<long long>(res.prefill_ms),
         static_cast<long long>(res.decode_ms),
         res.output_tokens,
         res.rtf,
         res.detected_lang.c_str());
    return res;
}

TranscribeResult AsrEngine::transcribePcm(const float * samples,
                                          size_t n_samples,
                                          bool force_chinese,
                                          const std::string & hotwords,
                                          int32_t max_tokens) {
    TranscribeResult res;
    if (!samples || n_samples == 0) {
        res.error = "Empty PCM buffer";
        return res;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!model_ || !lctx_ || !mctx_) {
        res.error = "Engine not loaded";
        return res;
    }

    mtmd_bitmap * bmp = mtmd_bitmap_init_from_audio(n_samples, samples);
    if (!bmp) {
        res.error = "mtmd_bitmap_init_from_audio failed";
        return res;
    }
    const double sr = static_cast<double>(std::max(1, mtmd_get_audio_sample_rate(mctx_)));
    const double dur_s = static_cast<double>(n_samples) / sr;
    res = runWithBitmapLocked(bmp, dur_s, force_chinese, hotwords, max_tokens);
    mtmd_bitmap_free(bmp);
    return res;
}

TranscribeResult AsrEngine::transcribeAudioBytes(const uint8_t * data,
                                                 size_t len,
                                                 bool force_chinese,
                                                 const std::string & hotwords,
                                                 int32_t max_tokens) {
    TranscribeResult res;
    if (!data || len == 0) {
        res.error = "Empty audio file buffer";
        return res;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!model_ || !lctx_ || !mctx_) {
        res.error = "Engine not loaded";
        return res;
    }

    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    opt.audio_resample_sinc = false;
    mtmd_helper_bitmap_wrapper wrap = mtmd_helper_bitmap_init_from_buf(mctx_, data, len, false, opt);
    if (!wrap.bitmap) {
        if (wrap.video_ctx) mtmd_helper_video_free(wrap.video_ctx);
        res.error = "Unsupported or corrupted audio file";
        return res;
    }
    if (!mtmd_bitmap_is_audio(wrap.bitmap)) {
        mtmd_bitmap_free(wrap.bitmap);
        if (wrap.video_ctx) mtmd_helper_video_free(wrap.video_ctx);
        res.error = "Input file is not an audio stream";
        return res;
    }

    const size_t n_bytes = mtmd_bitmap_get_n_bytes(wrap.bitmap);
    const double n_samples = static_cast<double>(n_bytes) / static_cast<double>(sizeof(float));
    const double sr = static_cast<double>(std::max(1, mtmd_get_audio_sample_rate(mctx_)));
    const double dur_s = n_samples / sr;
    res = runWithBitmapLocked(wrap.bitmap, dur_s, force_chinese, hotwords, max_tokens);
    mtmd_bitmap_free(wrap.bitmap);
    if (wrap.video_ctx) mtmd_helper_video_free(wrap.video_ctx);
    return res;
}

std::string AsrEngine::escapeJson(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string AsrEngine::loadResultToJson(const LoadResult & r) {
    std::ostringstream oss;
    oss << "{\"ok\":" << (r.ok ? "true" : "false")
        << ",\"loadMs\":" << r.load_ms
        << ",\"error\":\"" << escapeJson(r.error) << "\"}";
    return oss.str();
}

std::string AsrEngine::transcribeResultToJson(const TranscribeResult & r) {
    char dur_buf[32];
    char rtf_buf[32];
    std::snprintf(dur_buf, sizeof(dur_buf), "%.4f", r.audio_duration_s);
    std::snprintf(rtf_buf, sizeof(rtf_buf), "%.4f", r.rtf);

    std::ostringstream oss;
    oss << "{\"ok\":" << (r.ok ? "true" : "false")
        << ",\"text\":\"" << escapeJson(r.text) << "\""
        << ",\"detectedLang\":\"" << escapeJson(r.detected_lang) << "\""
        << ",\"elapsedMs\":" << r.elapsed_ms
        << ",\"prefillMs\":" << r.prefill_ms
        << ",\"decodeMs\":" << r.decode_ms
        << ",\"outputTokens\":" << r.output_tokens
        << ",\"audioDurationS\":" << dur_buf
        << ",\"rtf\":" << rtf_buf
        << ",\"cancelled\":" << (r.cancelled ? "true" : "false")
        << ",\"error\":\"" << escapeJson(r.error) << "\"}";
    return oss.str();
}

} // namespace qwen3asr
