package com.local.qwen3asr.nativebridge

import org.json.JSONObject

enum class ModelTier(
    val id: String,
    val label: String,
    val fileName: String,
    val approxTotalSizeGb: String,
    val subtitle: String,
) {
    Q4_K_M(
        id = "q4_k_m",
        label = "Q4_K_M",
        fileName = "qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf",
        approxTotalSizeGb = "约 1.63 GB",
        subtitle = "默认主力 · 速度与精度均衡",
    ),
    Q8_0(
        id = "q8_0",
        label = "Q8_0",
        fileName = "qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf",
        approxTotalSizeGb = "约 2.31 GB",
        subtitle = "高精度可选 · 内存占用更高",
    );

    companion object {
        const val MMPROJ_FILE_NAME = "mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf"

        fun fromId(id: String?): ModelTier = entries.firstOrNull { it.id == id } ?: Q4_K_M
    }
}

enum class LanguageMode(
    val id: String,
    val label: String,
    val shortLabel: String,
    val forceChinese: Boolean,
) {
    AUTO_BARE(
        id = "bare",
        label = "自动检测（bare，推荐）",
        shortLabel = "自动",
        forceChinese = false,
    ),
    FORCE_ZH(
        id = "force_zh",
        label = "强制中文",
        shortLabel = "强制中文",
        forceChinese = true,
    );

    companion object {
        fun fromId(id: String?): LanguageMode = entries.firstOrNull { it.id == id } ?: AUTO_BARE
    }
}

data class LoadResult(
    val ok: Boolean,
    val loadMs: Long,
    val error: String = "",
)

data class AsrResult(
    val ok: Boolean,
    val text: String,
    val detectedLang: String,
    val elapsedMs: Long,
    val prefillMs: Long,
    val decodeMs: Long,
    val outputTokens: Int,
    val audioDurationS: Double,
    val rtf: Double,
    val cancelled: Boolean = false,
    val error: String = "",
)

object NativeAsrEngine {
    init {
        System.loadLibrary("qwen3asr_jni")
    }

    private external fun nativeLoad(decoderPath: String, mmprojPath: String, threads: Int): String
    private external fun nativeUnload()
    private external fun nativeIsLoaded(): Boolean
    private external fun nativeSetThreads(threads: Int): Boolean
    private external fun nativeCancel()
    private external fun nativeTranscribePcm(
        pcm: FloatArray,
        forceChinese: Boolean,
        hotwords: String,
        maxTokens: Int,
    ): String

    private external fun nativeTranscribeAudioBytes(
        bytes: ByteArray,
        forceChinese: Boolean,
        hotwords: String,
        maxTokens: Int,
    ): String

    fun load(decoderPath: String, mmprojPath: String, threads: Int): LoadResult {
        val raw = nativeLoad(decoderPath, mmprojPath, threads)
        val obj = JSONObject(raw)
        return LoadResult(
            ok = obj.optBoolean("ok", false),
            loadMs = obj.optLong("loadMs", 0L),
            error = obj.optString("error", ""),
        )
    }

    fun unload() {
        nativeUnload()
    }

    fun isLoaded(): Boolean = nativeIsLoaded()

    fun setThreads(threads: Int): Boolean = nativeSetThreads(threads)

    fun cancel() {
        nativeCancel()
    }

    fun transcribePcm(
        pcm: FloatArray,
        forceChinese: Boolean,
        hotwords: String,
        maxTokens: Int = 256,
    ): AsrResult {
        return parseAsrResult(nativeTranscribePcm(pcm, forceChinese, hotwords, maxTokens))
    }

    fun transcribeAudioBytes(
        bytes: ByteArray,
        forceChinese: Boolean,
        hotwords: String,
        maxTokens: Int = 384,
    ): AsrResult {
        return parseAsrResult(nativeTranscribeAudioBytes(bytes, forceChinese, hotwords, maxTokens))
    }

    private fun parseAsrResult(raw: String): AsrResult {
        val obj = JSONObject(raw)
        return AsrResult(
            ok = obj.optBoolean("ok", false),
            text = obj.optString("text", ""),
            detectedLang = obj.optString("detectedLang", ""),
            elapsedMs = obj.optLong("elapsedMs", 0L),
            prefillMs = obj.optLong("prefillMs", 0L),
            decodeMs = obj.optLong("decodeMs", 0L),
            outputTokens = obj.optInt("outputTokens", 0),
            audioDurationS = obj.optDouble("audioDurationS", 0.0),
            rtf = obj.optDouble("rtf", 0.0),
            cancelled = obj.optBoolean("cancelled", false),
            error = obj.optString("error", ""),
        )
    }
}
