package com.local.qwen3asr

import com.local.qwen3asr.data.AsrOutputFormatter
import org.junit.Assert.assertEquals
import org.junit.Test

class AsrOutputFormatterTest {
    @Test
    fun normalizeHotwords_trimsAndDeduplicates() {
        assertEquals("", AsrOutputFormatter.normalizeHotwords("   "))
        assertEquals(
            "Kubernetes, PyTorch, 张三",
            AsrOutputFormatter.normalizeHotwords("Kubernetes， PyTorch, , Kubernetes\n张三;"),
        )
    }

    @Test
    fun stripAsrPrefix_extractsLanguageAndText() {
        val (lang, text) = AsrOutputFormatter.stripAsrPrefix(
            "language Chinese<asr_text>The first time 你就可以 enjoy 这个 sport。<|im_end|>",
        )
        assertEquals("Chinese", lang)
        assertEquals("The first time 你就可以 enjoy 这个 sport。", text)
    }

    @Test
    fun stripAsrPrefix_handlesBareFallback() {
        val (lang, text) = AsrOutputFormatter.stripAsrPrefix(
            "嗯 I think so。<|endoftext|>",
            fallbackLang = "Chinese",
        )
        assertEquals("Chinese", lang)
        assertEquals("嗯 I think so。", text)
    }

    @Test
    fun formatHelpers_returnExpectedDisplayStrings() {
        assertEquals("820ms", AsrOutputFormatter.formatDurationMs(820L))
        assertEquals("1.45s", AsrOutputFormatter.formatDurationMs(1450L))
        assertEquals("0.42x RT", AsrOutputFormatter.formatRtf(0.421))
        assertEquals("--", AsrOutputFormatter.formatRtf(0.0))
        assertEquals("512 MB", AsrOutputFormatter.formatMemoryMb(512.0))
        assertEquals("1.65 GB", AsrOutputFormatter.formatMemoryMb(1689.6))
    }
}
