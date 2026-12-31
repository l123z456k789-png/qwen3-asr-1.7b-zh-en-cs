package com.local.qwen3asr.viewmodel

import android.app.Application
import android.net.Uri
import android.os.Debug
import android.provider.OpenableColumns
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.local.qwen3asr.audio.AudioRecorder
import com.local.qwen3asr.data.AsrOutputFormatter
import com.local.qwen3asr.data.AsrPreferences
import com.local.qwen3asr.data.ModelInventory
import com.local.qwen3asr.data.ModelStorage
import com.local.qwen3asr.nativebridge.LanguageMode
import com.local.qwen3asr.nativebridge.ModelTier
import com.local.qwen3asr.nativebridge.NativeAsrEngine
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

enum class EngineState(val badgeText: String) {
    UNLOADED("未加载"),
    LOADING("加载中"),
    READY("就绪"),
    TRANSCRIBING("识别中"),
    DORMANT_RELEASED("已休眠释放"),
    ERROR("异常"),
}

data class TranscriptMetrics(
    val elapsedMs: Long,
    val audioDurationS: Double,
    val rtf: Double,
    val detectedLang: String,
    val loadMs: Long = 0L,
    val outputTokens: Int = 0,
    val sourceLabel: String = "麦克风",
)

data class TranscriptItem(
    val id: Long,
    val timestampLabel: String,
    val text: String,
    val metrics: TranscriptMetrics,
)

data class AsrUiState(
    val engineState: EngineState = EngineState.UNLOADED,
    val modelTier: ModelTier = ModelTier.Q4_K_M,
    val languageMode: LanguageMode = LanguageMode.AUTO_BARE,
    val hotwords: String = "",
    val threads: Int = AsrPreferences.DEFAULT_THREADS,
    val idleAutoUnloadEnabled: Boolean = true,
    val inventory: ModelInventory? = null,
    val transcriptText: String = "",
    val lastMetrics: TranscriptMetrics? = null,
    val history: List<TranscriptItem> = emptyList(),
    val isRecording: Boolean = false,
    val amplitude: Float = 0f,
    val recordingElapsedMs: Long = 0L,
    val pssMemoryMb: Double = 0.0,
    val statusMessage: String? = null,
    val errorMessage: String? = null,
) {
    val isModelReadyForSelectedTier: Boolean
        get() = inventory?.isTierReady(modelTier) == true
    val isBusy: Boolean
        get() = engineState == EngineState.LOADING || engineState == EngineState.TRANSCRIBING
}

class AsrViewModel(application: Application) : AndroidViewModel(application) {
    private val prefs = AsrPreferences(application)
    private val recorder = AudioRecorder()
    private val engineExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "Qwen3Asr-Native").apply { isDaemon = true }
    }
    private val engineDispatcher = engineExecutor.asCoroutineDispatcher()

    private val _uiState = MutableStateFlow(
        AsrUiState(
            modelTier = prefs.modelTier,
            languageMode = prefs.languageMode,
            hotwords = prefs.hotwords,
            threads = prefs.threads,
            idleAutoUnloadEnabled = prefs.idleAutoUnloadEnabled,
            inventory = ModelStorage.inspect(application),
        ),
    )
    val uiState: StateFlow<AsrUiState> = _uiState.asStateFlow()

    private var idleUnloadJob: Job? = null
    private var memoryPollJob: Job? = null
    private var loadedTier: ModelTier? = null
    private var loadedThreads: Int = 0
    private var nextHistoryId = 1L
    private val timeFormat = SimpleDateFormat("HH:mm:ss", Locale.getDefault())

    init {
        viewModelScope.launch {
            recorder.amplitude.collect { amp ->
                _uiState.update { it.copy(amplitude = amp) }
            }
        }
        viewModelScope.launch {
            recorder.elapsedMs.collect { ms ->
                _uiState.update { it.copy(recordingElapsedMs = ms) }
            }
        }
        viewModelScope.launch {
            recorder.isRecording.collect { rec ->
                _uiState.update { it.copy(isRecording = rec) }
            }
        }
        startMemoryMonitor()
        refreshInventory()
    }

    private fun startMemoryMonitor() {
        memoryPollJob?.cancel()
        memoryPollJob = viewModelScope.launch(Dispatchers.IO) {
            while (isActive) {
                val pssMb = readCurrentPssMb()
                _uiState.update { it.copy(pssMemoryMb = pssMb) }
                delay(2500L)
            }
        }
    }

    private fun readCurrentPssMb(): Double {
        return try {
            val info = Debug.MemoryInfo()
            Debug.getMemoryInfo(info)
            info.totalPss / 1024.0
        } catch (_: Throwable) {
            0.0
        }
    }

    fun refreshInventory() {
        val inv = ModelStorage.inspect(getApplication())
        _uiState.update { it.copy(inventory = inv) }
    }

    fun updateTranscriptText(newText: String) {
        _uiState.update { it.copy(transcriptText = newText) }
    }

    fun clearTranscript() {
        _uiState.update { it.copy(transcriptText = "", lastMetrics = null, errorMessage = null) }
    }

    fun clearHistory() {
        _uiState.update { it.copy(history = emptyList()) }
    }

    fun restoreHistoryItem(item: TranscriptItem) {
        _uiState.update {
            it.copy(transcriptText = item.text, lastMetrics = item.metrics, errorMessage = null)
        }
    }

    fun dismissError() {
        _uiState.update { it.copy(errorMessage = null) }
    }

    fun setLanguageMode(mode: LanguageMode) {
        prefs.languageMode = mode
        _uiState.update { it.copy(languageMode = mode) }
    }

    fun toggleLanguageMode() {
        val next = if (_uiState.value.languageMode == LanguageMode.AUTO_BARE) {
            LanguageMode.FORCE_ZH
        } else {
            LanguageMode.AUTO_BARE
        }
        setLanguageMode(next)
    }

    fun setHotwords(raw: String) {
        prefs.hotwords = raw
        _uiState.update { it.copy(hotwords = raw) }
    }

    fun setModelTier(tier: ModelTier) {
        if (prefs.modelTier == tier && _uiState.value.modelTier == tier) return
        prefs.modelTier = tier
        _uiState.update { it.copy(modelTier = tier, errorMessage = null) }
        refreshInventory()
        // If engine is currently loaded with another tier, release immediately so next run loads the new tier
        if (loadedTier != null && loadedTier != tier) {
            releaseMemoryInternal(EngineState.UNLOADED, "已切换为 ${tier.label}，将在下次识别时加载")
        }
    }

    fun setThreads(threads: Int) {
        val clamped = threads.coerceIn(AsrPreferences.MIN_THREADS, AsrPreferences.MAX_THREADS)
        prefs.threads = clamped
        _uiState.update { it.copy(threads = clamped) }
        if (loadedTier != null && !_uiState.value.isBusy) {
            viewModelScope.launch(engineDispatcher) {
                if (NativeAsrEngine.isLoaded()) {
                    val ok = NativeAsrEngine.setThreads(clamped)
                    if (ok) {
                        loadedThreads = clamped
                    } else {
                        loadedTier = null
                        _uiState.update { it.copy(engineState = EngineState.ERROR, errorMessage = "更新线程数失败") }
                    }
                }
            }
        }
    }

    fun setIdleAutoUnloadEnabled(enabled: Boolean) {
        prefs.idleAutoUnloadEnabled = enabled
        _uiState.update { it.copy(idleAutoUnloadEnabled = enabled) }
        if (enabled && loadedTier != null) {
            scheduleIdleUnload()
        } else {
            idleUnloadJob?.cancel()
            idleUnloadJob = null
        }
    }

    fun onAppBackgrounded() {
        if (_uiState.value.idleAutoUnloadEnabled && loadedTier != null && !_uiState.value.isRecording && !_uiState.value.isBusy) {
            scheduleIdleUnload()
        }
    }

    fun onAppForegrounded() {
        refreshInventory()
        updatePssAsync()
    }

    private fun updatePssAsync() {
        viewModelScope.launch(Dispatchers.IO) {
            val pss = readCurrentPssMb()
            _uiState.update { it.copy(pssMemoryMb = pss) }
        }
    }

    private fun scheduleIdleUnload() {
        idleUnloadJob?.cancel()
        if (!_uiState.value.idleAutoUnloadEnabled) return
        idleUnloadJob = viewModelScope.launch {
            delay(AsrPreferences.IDLE_UNLOAD_TIMEOUT_MS)
            val snap = _uiState.value
            if (!snap.isRecording && !snap.isBusy && loadedTier != null) {
                releaseMemoryInternal(EngineState.DORMANT_RELEASED, "已闲置 3 分钟，模型已自动休眠释放内存")
            }
        }
    }

    fun releaseMemoryNow() {
        if (_uiState.value.isRecording) {
            recorder.cancel()
        }
        if (_uiState.value.isBusy) {
            NativeAsrEngine.cancel()
        }
        releaseMemoryInternal(EngineState.DORMANT_RELEASED, "已手动释放模型内存")
    }

    private fun releaseMemoryInternal(targetState: EngineState, message: String) {
        idleUnloadJob?.cancel()
        idleUnloadJob = null
        viewModelScope.launch(engineDispatcher) {
            try {
                NativeAsrEngine.unload()
            } catch (_: Throwable) {
            }
            loadedTier = null
            loadedThreads = 0
            System.gc()
            delay(120L)
            val pss = readCurrentPssMb()
            _uiState.update {
                it.copy(
                    engineState = targetState,
                    pssMemoryMb = pss,
                    statusMessage = message,
                    errorMessage = null,
                )
            }
        }
    }

    fun preloadIfReady() {
        val snap = _uiState.value
        if (snap.isBusy || snap.isRecording || !snap.isModelReadyForSelectedTier) return
        if (loadedTier == snap.modelTier && loadedThreads == snap.threads) return

        viewModelScope.launch(engineDispatcher) {
            ensureLoadedLocked(snap.modelTier, snap.threads)
        }
    }

    fun startRecording(): Boolean {
        val snap = _uiState.value
        if (snap.isRecording || snap.isBusy) return false
        refreshInventory()
        if (!_uiState.value.isModelReadyForSelectedTier) {
            _uiState.update {
                it.copy(errorMessage = "未检测到 ${snap.modelTier.label} 模型或 mmproj，请先通过 ADB 推模。")
            }
            return false
        }
        idleUnloadJob?.cancel()
        _uiState.update { it.copy(errorMessage = null, statusMessage = null) }
        return recorder.start { err ->
            _uiState.update { it.copy(errorMessage = err) }
        }
    }

    fun stopRecordingAndTranscribe() {
        if (!_uiState.value.isRecording) return
        val pcm = recorder.stopAndTakePcm()
        if (pcm.size < AudioRecorder.SAMPLE_RATE / 5) { // < 0.2s
            _uiState.update { it.copy(statusMessage = "录音过短，已忽略") }
            if (loadedTier != null) scheduleIdleUnload()
            return
        }
        val snap = _uiState.value
        val hotwords = AsrOutputFormatter.normalizeHotwords(snap.hotwords)
        runTranscriptionTask(sourceLabel = "麦克风") {
            NativeAsrEngine.transcribePcm(
                pcm = pcm,
                forceChinese = snap.languageMode.forceChinese,
                hotwords = hotwords,
                maxTokens = 256,
            )
        }
    }

    fun cancelCurrentOperation() {
        if (_uiState.value.isRecording) {
            recorder.cancel()
            _uiState.update { it.copy(statusMessage = "已取消录音") }
            if (loadedTier != null) scheduleIdleUnload()
            return
        }
        if (_uiState.value.isBusy) {
            NativeAsrEngine.cancel()
        }
    }

    fun transcribeAudioUri(uri: Uri) {
        val snap = _uiState.value
        if (snap.isBusy || snap.isRecording) return
        refreshInventory()
        if (!_uiState.value.isModelReadyForSelectedTier) {
            _uiState.update {
                it.copy(errorMessage = "未检测到 ${snap.modelTier.label} 模型或 mmproj，请先通过 ADB 推模。")
            }
            return
        }

        val app = getApplication<Application>()
        val fileName = resolveDisplayName(app, uri)
        val hotwords = AsrOutputFormatter.normalizeHotwords(snap.hotwords)

        viewModelScope.launch {
            val bytes = withContext(Dispatchers.IO) {
                try {
                    app.contentResolver.openInputStream(uri)?.use { input ->
                        val data = input.readBytes()
                        if (data.size > MAX_IMPORT_BYTES) null else data
                    }
                } catch (_: Throwable) {
                    null
                }
            }
            if (bytes == null || bytes.isEmpty()) {
                _uiState.update {
                    it.copy(errorMessage = "无法读取音频文件，或文件超过 64 MB 限制")
                }
                return@launch
            }
            runTranscriptionTask(sourceLabel = fileName) {
                NativeAsrEngine.transcribeAudioBytes(
                    bytes = bytes,
                    forceChinese = snap.languageMode.forceChinese,
                    hotwords = hotwords,
                    maxTokens = 384,
                )
            }
        }
    }

    private fun runTranscriptionTask(
        sourceLabel: String,
        invoke: () -> com.local.qwen3asr.nativebridge.AsrResult,
    ) {
        idleUnloadJob?.cancel()
        val targetTier = _uiState.value.modelTier
        val targetThreads = _uiState.value.threads

        viewModelScope.launch(engineDispatcher) {
            val loadMs = ensureLoadedLocked(targetTier, targetThreads) ?: return@launch

            _uiState.update {
                it.copy(
                    engineState = EngineState.TRANSCRIBING,
                    statusMessage = "正在离线识别…",
                    errorMessage = null,
                )
            }

            val result = try {
                invoke()
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(
                        engineState = if (NativeAsrEngine.isLoaded()) EngineState.READY else EngineState.ERROR,
                        errorMessage = "识别异常：${t.message ?: t.javaClass.simpleName}",
                        statusMessage = null,
                    )
                }
                if (loadedTier != null) scheduleIdleUnload()
                return@launch
            }

            val pss = readCurrentPssMb()
            if (result.cancelled) {
                _uiState.update {
                    it.copy(
                        engineState = EngineState.READY,
                        pssMemoryMb = pss,
                        statusMessage = "已取消识别",
                    )
                }
                scheduleIdleUnload()
                return@launch
            }
            if (!result.ok) {
                _uiState.update {
                    it.copy(
                        engineState = if (NativeAsrEngine.isLoaded()) EngineState.READY else EngineState.ERROR,
                        pssMemoryMb = pss,
                        errorMessage = result.error.ifBlank { "识别失败" },
                        statusMessage = null,
                    )
                }
                if (loadedTier != null) scheduleIdleUnload()
                return@launch
            }

            val (cleanLang, cleanText) = AsrOutputFormatter.stripAsrPrefix(
                raw = result.text,
                fallbackLang = result.detectedLang,
            )
            val metrics = TranscriptMetrics(
                elapsedMs = result.elapsedMs,
                audioDurationS = result.audioDurationS,
                rtf = result.rtf,
                detectedLang = cleanLang,
                loadMs = loadMs,
                outputTokens = result.outputTokens,
                sourceLabel = sourceLabel,
            )
            val newItem = TranscriptItem(
                id = nextHistoryId++,
                timestampLabel = timeFormat.format(Date()),
                text = cleanText,
                metrics = metrics,
            )
            _uiState.update { current ->
                current.copy(
                    engineState = EngineState.READY,
                    transcriptText = cleanText,
                    lastMetrics = metrics,
                    history = (listOf(newItem) + current.history).take(MAX_HISTORY_ITEMS),
                    pssMemoryMb = pss,
                    statusMessage = if (loadMs > 0L) {
                        "冷加载 ${AsrOutputFormatter.formatDurationMs(loadMs)} · 识别 ${AsrOutputFormatter.formatDurationMs(result.elapsedMs)}"
                    } else {
                        null
                    },
                    errorMessage = null,
                )
            }
            scheduleIdleUnload()
        }
    }

    private fun ensureLoadedLocked(tier: ModelTier, threads: Int): Long? {
        val inv = ModelStorage.inspect(getApplication())
        _uiState.update { it.copy(inventory = inv) }
        val decStatus = inv.statusFor(tier)
        if (!decStatus.exists || !inv.mmprojStatus.exists) {
            _uiState.update {
                it.copy(
                    engineState = EngineState.UNLOADED,
                    errorMessage = "缺少 ${tier.label} 或 mmproj-f16 模型文件，请先推送到手机目录。",
                )
            }
            return null
        }

        if (loadedTier == tier && NativeAsrEngine.isLoaded()) {
            if (loadedThreads != threads) {
                NativeAsrEngine.setThreads(threads)
                loadedThreads = threads
            }
            _uiState.update { it.copy(engineState = EngineState.READY) }
            return 0L
        }

        _uiState.update {
            it.copy(
                engineState = EngineState.LOADING,
                statusMessage = "正在加载 ${tier.label} 模型…",
                errorMessage = null,
            )
        }

        val loadRes = try {
            NativeAsrEngine.load(
                decoderPath = decStatus.path,
                mmprojPath = inv.mmprojStatus.path,
                threads = threads,
            )
        } catch (t: Throwable) {
            _uiState.update {
                it.copy(
                    engineState = EngineState.ERROR,
                    errorMessage = "加载原生库失败：${t.message ?: t.javaClass.simpleName}",
                    statusMessage = null,
                )
            }
            return null
        }

        val pss = readCurrentPssMb()
        if (!loadRes.ok) {
            loadedTier = null
            loadedThreads = 0
            _uiState.update {
                it.copy(
                    engineState = EngineState.ERROR,
                    pssMemoryMb = pss,
                    errorMessage = loadRes.error.ifBlank { "模型加载失败" },
                    statusMessage = null,
                )
            }
            return null
        }

        loadedTier = tier
        loadedThreads = threads
        _uiState.update {
            it.copy(
                engineState = EngineState.READY,
                pssMemoryMb = pss,
                statusMessage = "模型就绪（${AsrOutputFormatter.formatDurationMs(loadRes.loadMs)}）",
                errorMessage = null,
            )
        }
        scheduleIdleUnload()
        return loadRes.loadMs
    }

    private fun resolveDisplayName(app: Application, uri: Uri): String {
        return try {
            app.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0)?.takeIf { it.isNotBlank() } else null
            } ?: "导入音频"
        } catch (_: Throwable) {
            "导入音频"
        }
    }

    override fun onCleared() {
        super.onCleared()
        idleUnloadJob?.cancel()
        memoryPollJob?.cancel()
        recorder.cancel()
        try {
            engineExecutor.execute {
                try {
                    NativeAsrEngine.unload()
                } catch (_: Throwable) {
                }
            }
            engineExecutor.shutdown()
        } catch (_: Throwable) {
        }
    }

    companion object {
        private const val MAX_IMPORT_BYTES = 64 * 1024 * 1024
        private const val MAX_HISTORY_ITEMS = 20
    }
}
