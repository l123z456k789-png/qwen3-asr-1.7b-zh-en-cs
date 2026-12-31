package com.local.qwen3asr.audio

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.min
import kotlin.math.sqrt

class AudioRecorder {
    companion object {
        const val SAMPLE_RATE = 16000
        private const val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
        private const val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT
        private const val MAX_SECONDS = 120
        private const val MAX_SAMPLES = SAMPLE_RATE * MAX_SECONDS
    }

    private val isRecordingFlag = AtomicBoolean(false)
    private var audioRecord: AudioRecord? = null
    private var recordThread: Thread? = null

    private val lock = Any()
    private var pcmBuffer = FloatArray(SAMPLE_RATE * 10)
    private var sampleCount = 0

    private val _amplitude = MutableStateFlow(0f)
    val amplitude: StateFlow<Float> = _amplitude.asStateFlow()

    private val _elapsedMs = MutableStateFlow(0L)
    val elapsedMs: StateFlow<Long> = _elapsedMs.asStateFlow()

    private val _isRecording = MutableStateFlow(false)
    val isRecording: StateFlow<Boolean> = _isRecording.asStateFlow()

    @SuppressLint("MissingPermission")
    fun start(onError: (String) -> Unit): Boolean {
        if (isRecordingFlag.get()) return true

        val minBufBytes = AudioRecord.getMinBufferSize(SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT)
        if (minBufBytes <= 0) {
            onError("当前设备不支持 16kHz 单声道录音")
            return false
        }
        val bufBytes = maxOf(minBufBytes * 2, SAMPLE_RATE / 5 * 2) // >= 200ms

        val recorder = try {
            AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE,
                CHANNEL_CONFIG,
                AUDIO_FORMAT,
                bufBytes,
            )
        } catch (e: Exception) {
            onError("无法初始化麦克风：${e.message ?: "未知错误"}")
            return false
        }

        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            onError("麦克风初始化失败，请确认权限已开启")
            return false
        }

        synchronized(lock) {
            sampleCount = 0
            pcmBuffer = FloatArray(SAMPLE_RATE * 10)
        }

        _amplitude.value = 0f
        _elapsedMs.value = 0L

        try {
            recorder.startRecording()
        } catch (e: Exception) {
            recorder.release()
            onError("无法开始录音：${e.message ?: "未知错误"}")
            return false
        }

        audioRecord = recorder
        isRecordingFlag.set(true)
        _isRecording.value = true

        val chunkShorts = ShortArray(SAMPLE_RATE / 25) // 40ms chunks for snappy level meter
        val startNs = System.nanoTime()

        recordThread = Thread({
            try {
                while (isRecordingFlag.get()) {
                    val read = recorder.read(chunkShorts, 0, chunkShorts.size)
                    if (read > 0) {
                        var sumSq = 0.0
                        synchronized(lock) {
                            val remaining = MAX_SAMPLES - sampleCount
                            val toCopy = min(read, remaining)
                            if (toCopy > 0) {
                                ensureCapacityLocked(sampleCount + toCopy)
                                for (i in 0 until toCopy) {
                                    val s = chunkShorts[i].toFloat() / 32768f
                                    pcmBuffer[sampleCount + i] = s
                                    sumSq += (s * s).toDouble()
                                }
                                sampleCount += toCopy
                            }
                            if (sampleCount >= MAX_SAMPLES) {
                                isRecordingFlag.set(false)
                            }
                        }
                        val rms = sqrt(sumSq / read.toDouble()).toFloat()
                        // Smooth & boost quiet speech slightly for pleasing Apple-like visual response
                        val scaled = (rms * 5.2f).coerceIn(0f, 1f)
                        _amplitude.value = _amplitude.value * 0.45f + scaled * 0.55f
                        _elapsedMs.value = (System.nanoTime() - startNs) / 1_000_000L
                    } else if (read < 0) {
                        break
                    }
                }
            } finally {
                _amplitude.value = 0f
            }
        }, "Qwen3Asr-AudioRecord").apply { start() }

        return true
    }

    fun stopAndTakePcm(): FloatArray {
        isRecordingFlag.set(false)
        _isRecording.value = false

        val rec = audioRecord
        audioRecord = null
        try {
            rec?.stop()
        } catch (_: IllegalStateException) {
        }
        try {
            recordThread?.join(500L)
        } catch (_: InterruptedException) {
        }
        recordThread = null
        rec?.release()

        _amplitude.value = 0f
        return synchronized(lock) {
            val out = pcmBuffer.copyOf(sampleCount)
            sampleCount = 0
            out
        }
    }

    fun cancel() {
        stopAndTakePcm()
        _elapsedMs.value = 0L
    }

    private fun ensureCapacityLocked(needed: Int) {
        if (needed <= pcmBuffer.size) return
        val grown = maxOf(needed, pcmBuffer.size * 2).coerceAtMost(MAX_SAMPLES)
        pcmBuffer = pcmBuffer.copyOf(grown)
    }
}
