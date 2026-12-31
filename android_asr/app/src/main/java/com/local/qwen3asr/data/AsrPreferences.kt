package com.local.qwen3asr.data

import android.content.Context
import com.local.qwen3asr.nativebridge.LanguageMode
import com.local.qwen3asr.nativebridge.ModelTier

class AsrPreferences(context: Context) {
    private val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    var languageMode: LanguageMode
        get() = LanguageMode.fromId(prefs.getString(KEY_LANG_MODE, LanguageMode.AUTO_BARE.id))
        set(value) = prefs.edit().putString(KEY_LANG_MODE, value.id).apply()

    var hotwords: String
        get() = prefs.getString(KEY_HOTWORDS, "") ?: ""
        set(value) = prefs.edit().putString(KEY_HOTWORDS, value).apply()

    var modelTier: ModelTier
        get() = ModelTier.fromId(prefs.getString(KEY_MODEL_TIER, ModelTier.Q4_K_M.id))
        set(value) = prefs.edit().putString(KEY_MODEL_TIER, value.id).apply()

    var threads: Int
        get() = prefs.getInt(KEY_THREADS, DEFAULT_THREADS).coerceIn(MIN_THREADS, MAX_THREADS)
        set(value) = prefs.edit().putInt(KEY_THREADS, value.coerceIn(MIN_THREADS, MAX_THREADS)).apply()

    var idleAutoUnloadEnabled: Boolean
        get() = prefs.getBoolean(KEY_IDLE_AUTO_UNLOAD, true)
        set(value) = prefs.edit().putBoolean(KEY_IDLE_AUTO_UNLOAD, value).apply()

    companion object {
        private const val PREFS_NAME = "qwen3_asr_settings"
        private const val KEY_LANG_MODE = "language_mode"
        private const val KEY_HOTWORDS = "hotwords"
        private const val KEY_MODEL_TIER = "model_tier"
        private const val KEY_THREADS = "threads"
        private const val KEY_IDLE_AUTO_UNLOAD = "idle_auto_unload"

        const val MIN_THREADS = 2
        const val MAX_THREADS = 8
        const val DEFAULT_THREADS = 6
        const val IDLE_UNLOAD_TIMEOUT_MS = 3L * 60L * 1000L // 3 minutes
    }
}
