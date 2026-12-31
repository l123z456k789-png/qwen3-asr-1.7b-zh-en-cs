package com.local.qwen3asr.data

import java.util.Locale

object AsrOutputFormatter {
    private const val ASR_TEXT_TAG = "<asr_text>"

    /**
     * Normalizes user-entered comma/newline-separated hotwords into a clean comma-separated list.
     * Leaves empty input empty so bare mode stays strictly untouched.
     */
    fun normalizeHotwords(raw: String): String {
        val items = raw
            .split(',', '，', '\n', ';', '；')
            .map { it.trim() }
            .filter { it.isNotEmpty() }
            .distinct()
        return items.joinToString(", ")
    }

    /**
     * Defensive parser matching Phase 2 Python `extract_transcript`.
     * Native C++ already strips `language ...<asr_text>`, and this ensures clean UI text.
     */
    fun stripAsrPrefix(raw: String, fallbackLang: String = ""): Pair<String, String> {
        var lang = fallbackLang
        var text = raw
        val tagIdx = raw.lastIndexOf(ASR_TEXT_TAG)
        if (tagIdx >= 0) {
            val left = raw.substring(0, tagIdx)
            val lIdx = left.lastIndexOf("language")
            val extractedLang = (if (lIdx >= 0) left.substring(lIdx + 8) else left).trim()
            if (extractedLang.isNotEmpty()) {
                lang = extractedLang
            }
            text = raw.substring(tagIdx + ASR_TEXT_TAG.length)
        }
        val cleaned = text
            .replace("<|im_end|>", "")
            .replace("<|endoftext|>", "")
            .replace("<|im_start|>", "")
            .trim()
        return lang.trim() to cleaned
    }

    fun formatDurationMs(elapsedMs: Long): String {
        return if (elapsedMs >= 1000L) {
            String.format(Locale.US, "%.2fs", elapsedMs / 1000.0)
        } else {
            "${elapsedMs}ms"
        }
    }

    fun formatRtf(rtf: Double): String {
        if (rtf <= 0.0 || !rtf.isFinite()) return "--"
        return String.format(Locale.US, "%.2fx RT", rtf)
    }

    fun formatFileSizeMb(bytes: Long): String {
        if (bytes <= 0L) return "未检测到"
        val mb = bytes / (1024.0 * 1024.0)
        return String.format(Locale.US, "%.1f MB", mb)
    }

    fun formatMemoryMb(mb: Double): String {
        return if (mb >= 1024.0) {
            String.format(Locale.US, "%.2f GB", mb / 1024.0)
        } else {
            String.format(Locale.US, "%.0f MB", mb)
        }
    }

    fun displayLanguageLabel(detectedLang: String): String {
        return when (detectedLang.lowercase(Locale.ROOT)) {
            "chinese", "zh" -> "中文/混说"
            "english", "en" -> "English"
            "cantonese", "yue" -> "粤语"
            "" -> "自动"
            else -> detectedLang
        }
    }
}
