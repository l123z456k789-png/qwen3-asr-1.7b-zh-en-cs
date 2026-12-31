#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

struct llama_model;
struct llama_context;
struct mtmd_context;
struct mtmd_bitmap;

namespace qwen3asr {

struct LoadResult {
    bool ok = false;
    int64_t load_ms = 0;
    std::string error;
};

struct TranscribeResult {
    bool ok = false;
    std::string text;
    std::string detected_lang;
    int64_t elapsed_ms = 0;
    int64_t prefill_ms = 0;
    int64_t decode_ms = 0;
    int32_t output_tokens = 0;
    double audio_duration_s = 0.0;
    double rtf = 0.0;
    bool cancelled = false;
    std::string error;
};

class AsrEngine {
public:
    AsrEngine();
    ~AsrEngine();

    AsrEngine(const AsrEngine &) = delete;
    AsrEngine & operator=(const AsrEngine &) = delete;

    LoadResult load(const std::string & decoder_path,
                    const std::string & mmproj_path,
                    int32_t n_threads);

    void unload();
    bool isLoaded() const;
    bool setThreads(int32_t n_threads);
    int32_t getThreads() const;
    void cancel();

    TranscribeResult transcribePcm(const float * samples,
                                   size_t n_samples,
                                   bool force_chinese,
                                   const std::string & hotwords,
                                   int32_t max_tokens);

    TranscribeResult transcribeAudioBytes(const uint8_t * data,
                                          size_t len,
                                          bool force_chinese,
                                          const std::string & hotwords,
                                          int32_t max_tokens);

    static std::string escapeJson(const std::string & s);
    static std::string loadResultToJson(const LoadResult & r);
    static std::string transcribeResultToJson(const TranscribeResult & r);

private:
    static bool abortCallback(void * user_data);
    void unloadLocked();
    bool initMtmdLocked(int32_t n_threads, std::string & err_out);
    TranscribeResult runWithBitmapLocked(mtmd_bitmap * bmp,
                                         double audio_duration_s,
                                         bool force_chinese,
                                         const std::string & hotwords,
                                         int32_t max_tokens);

    static std::string trim(const std::string & s);
    static std::string buildPrompt(const std::string & hotwords, bool force_chinese);
    static void parseAsrOutput(const std::string & raw,
                               bool force_chinese,
                               std::string & out_lang,
                               std::string & out_text);

    mutable std::mutex mutex_;
    std::atomic<bool> cancel_flag_{false};
    std::atomic<bool> loaded_atomic_{false};
    std::atomic<int32_t> desired_threads_{6};

    llama_model * model_ = nullptr;
    llama_context * lctx_ = nullptr;
    mtmd_context * mctx_ = nullptr;

    std::string loaded_decoder_path_;
    std::string loaded_mmproj_path_;
    int32_t loaded_threads_ = 0;
};

} // namespace qwen3asr
