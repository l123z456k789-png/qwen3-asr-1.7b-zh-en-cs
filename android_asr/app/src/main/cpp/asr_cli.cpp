#include "asr_engine.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr,
            "Usage: %s <decoder.gguf> <mmproj.gguf> <audio.wav> [threads=6] [force_zh=0|1] [hotwords]\n",
            argv[0]);
        return 1;
    }

    const std::string decoder = argv[1];
    const std::string mmproj = argv[2];
    const std::string wav_path = argv[3];
    const int threads = (argc >= 5) ? std::atoi(argv[4]) : 6;
    const bool force_zh = (argc >= 6) ? (std::atoi(argv[5]) != 0) : false;
    const std::string hotwords = (argc >= 7) ? argv[6] : "";

    std::ifstream ifs(wav_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::fprintf(stderr, "Failed to open audio file: %s\n", wav_path.c_str());
        return 2;
    }
    const auto fsize = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(fsize));
    if (!ifs.read(reinterpret_cast<char *>(bytes.data()), fsize)) {
        std::fprintf(stderr, "Failed to read audio file: %s\n", wav_path.c_str());
        return 2;
    }

    qwen3asr::AsrEngine engine;
    const auto lres = engine.load(decoder, mmproj, threads);
    std::fprintf(stdout, "LOAD: %s\n", qwen3asr::AsrEngine::loadResultToJson(lres).c_str());
    if (!lres.ok) {
        return 3;
    }

    // Run twice: first cold pass, second warm pass for steady-state benchmarking
    const auto r1 = engine.transcribeAudioBytes(bytes.data(), bytes.size(), force_zh, hotwords, 256);
    std::fprintf(stdout, "RUN1: %s\n", qwen3asr::AsrEngine::transcribeResultToJson(r1).c_str());
    const auto r2 = engine.transcribeAudioBytes(bytes.data(), bytes.size(), force_zh, hotwords, 256);
    std::fprintf(stdout, "RUN2: %s\n", qwen3asr::AsrEngine::transcribeResultToJson(r2).c_str());

    engine.unload();
    return (r1.ok && r2.ok) ? 0 : 4;
}
