package com.local.qwen3asr.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.widget.Toast
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AudioFile
import androidx.compose.material.icons.rounded.CleaningServices
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.local.qwen3asr.data.AsrOutputFormatter
import com.local.qwen3asr.data.ModelStorage
import com.local.qwen3asr.nativebridge.LanguageMode
import com.local.qwen3asr.nativebridge.ModelTier
import com.local.qwen3asr.ui.theme.LocalApplePalette
import com.local.qwen3asr.viewmodel.AsrUiState
import com.local.qwen3asr.viewmodel.EngineState
import com.local.qwen3asr.viewmodel.TranscriptItem
import kotlinx.coroutines.delay
import java.util.Locale

@Composable
fun MainScreen(
    state: AsrUiState,
    onRequestMicAndStart: () -> Unit,
    onStopRecording: () -> Unit,
    onImportAudioClick: () -> Unit,
    onTranscriptChange: (String) -> Unit,
    onClearTranscript: () -> Unit,
    onRestoreHistory: (TranscriptItem) -> Unit,
    onToggleLanguageMode: () -> Unit,
    onSelectLanguageMode: (LanguageMode) -> Unit,
    onHotwordsChange: (String) -> Unit,
    onSelectModelTier: (ModelTier) -> Unit,
    onThreadsChange: (Int) -> Unit,
    onIdleUnloadToggle: (Boolean) -> Unit,
    onReleaseMemory: () -> Unit,
    onRefreshModels: () -> Unit,
    onDismissError: () -> Unit,
) {
    val palette = LocalApplePalette.current
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    var showSettings by remember { mutableStateOf(false) }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(palette.background)
            .windowInsetsPadding(WindowInsets.safeDrawing)
            .imePadding(),
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 20.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            // Top bar
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 10.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(
                        text = "Qwen3 听写",
                        style = MaterialTheme.typography.headlineSmall,
                        color = palette.textPrimary,
                    )
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        StatusBadge(state.engineState)
                        Text(
                            text = "${state.modelTier.label} · ${AsrOutputFormatter.formatMemoryMb(state.pssMemoryMb)}",
                            style = MaterialTheme.typography.labelSmall,
                            color = palette.textSecondary,
                        )
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    HeaderIconButton(
                        icon = Icons.Rounded.AudioFile,
                        contentDescription = "导入音频转写",
                        onClick = onImportAudioClick,
                    )
                    HeaderIconButton(
                        icon = Icons.Rounded.Tune,
                        contentDescription = "设置",
                        onClick = {
                            onRefreshModels()
                            showSettings = true
                        },
                    )
                }
            }

            // Missing model guidance card
            AnimatedVisibility(visible = !state.isModelReadyForSelectedTier) {
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { showSettings = true },
                    shape = RoundedCornerShape(16.dp),
                    color = palette.warningSoft,
                    border = BorderStroke(0.5.dp, palette.warning.copy(alpha = 0.35f)),
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                        verticalAlignment = Alignment.Top,
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.WarningAmber,
                            contentDescription = null,
                            tint = palette.warning,
                            modifier = Modifier
                                .padding(top = 2.dp)
                                .size(18.dp),
                        )
                        Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                            Text(
                                text = "未检测到 ${state.modelTier.label} 离线模型文件",
                                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = palette.textPrimary,
                                fontSize = 14.sp,
                            )
                            Text(
                                text = "请运行 scripts\\push_asr_model_adb.bat 推模到 ${ModelStorage.CANONICAL_DIR_HINT}（点击查看文件明细）",
                                style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
                                color = palette.textSecondary,
                                lineHeight = 16.sp,
                            )
                        }
                    }
                }
            }

            // Error banner
            AnimatedVisibility(visible = !state.errorMessage.isNullOrBlank()) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(14.dp),
                    color = palette.recordSoft,
                    border = BorderStroke(0.5.dp, palette.record.copy(alpha = 0.35f)),
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 14.dp, end = 6.dp, top = 8.dp, bottom = 8.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = state.errorMessage.orEmpty(),
                            style = MaterialTheme.typography.labelMedium,
                            color = palette.record,
                            modifier = Modifier.weight(1f),
                        )
                        IconButton(onClick = onDismissError, modifier = Modifier.size(32.dp)) {
                            Icon(
                                imageVector = Icons.Rounded.Close,
                                contentDescription = "关闭",
                                tint = palette.record,
                                modifier = Modifier.size(16.dp),
                            )
                        }
                    }
                }
            }

            // Main transcript card
            Surface(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f),
                shape = RoundedCornerShape(24.dp),
                color = palette.surface,
                border = BorderStroke(0.5.dp, palette.hairline),
            ) {
                Column(modifier = Modifier.fillMaxSize()) {
                    // Card action/metrics top strip
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 18.dp, end = 10.dp, top = 12.dp, bottom = 6.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        val metrics = state.lastMetrics
                        if (metrics != null) {
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                MetricChip(AsrOutputFormatter.formatDurationMs(metrics.elapsedMs))
                                MetricChip(AsrOutputFormatter.formatRtf(metrics.rtf))
                                MetricChip(AsrOutputFormatter.displayLanguageLabel(metrics.detectedLang))
                            }
                        } else {
                            Text(
                                text = state.statusMessage ?: "纯离线中英混说听写",
                                style = MaterialTheme.typography.labelMedium,
                                color = palette.textTertiary,
                            )
                        }

                        Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                            IconButton(
                                onClick = {
                                    if (state.transcriptText.isNotEmpty()) {
                                        copyText(context, state.transcriptText)
                                        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    }
                                },
                                enabled = state.transcriptText.isNotEmpty(),
                                modifier = Modifier.size(36.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.ContentCopy,
                                    contentDescription = "复制",
                                    tint = if (state.transcriptText.isNotEmpty()) palette.accent else palette.textTertiary,
                                    modifier = Modifier.size(18.dp),
                                )
                            }
                            IconButton(
                                onClick = onClearTranscript,
                                enabled = state.transcriptText.isNotEmpty() || state.lastMetrics != null,
                                modifier = Modifier.size(36.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.DeleteOutline,
                                    contentDescription = "清空",
                                    tint = if (state.transcriptText.isNotEmpty()) palette.textSecondary else palette.textTertiary,
                                    modifier = Modifier.size(19.dp),
                                )
                            }
                        }
                    }

                    // Editable transcript text area
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f)
                            .padding(horizontal = 20.dp, vertical = 10.dp),
                    ) {
                        if (state.transcriptText.isEmpty() && !state.isBusy && !state.isRecording) {
                            Text(
                                text = "轻触下方麦克风开始说话，或按住说话松开即转写。\n支持中英混说忠实听写，也可导入 .wav 音频。",
                                style = MaterialTheme.typography.bodyLarge,
                                color = palette.textTertiary,
                            )
                        }
                        BasicTextField(
                            value = state.transcriptText,
                            onValueChange = onTranscriptChange,
                            modifier = Modifier.fillMaxSize(),
                            textStyle = MaterialTheme.typography.bodyLarge.copy(color = palette.textPrimary),
                            cursorBrush = SolidColor(palette.accent),
                        )
                    }

                    // Bottom status line inside card
                    if (!state.statusMessage.isNullOrBlank() && state.lastMetrics != null) {
                        Text(
                            text = state.statusMessage,
                            style = MaterialTheme.typography.labelSmall,
                            color = palette.textTertiary,
                            modifier = Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
                        )
                    } else if (state.hotwords.isNotBlank()) {
                        Text(
                            text = "热词：${AsrOutputFormatter.normalizeHotwords(state.hotwords)}",
                            style = MaterialTheme.typography.labelSmall,
                            color = palette.accent,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
                        )
                    }
                }
            }

            // Recent session history strip
            AnimatedVisibility(visible = state.history.isNotEmpty()) {
                LazyRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    contentPadding = PaddingValues(vertical = 2.dp),
                ) {
                    items(state.history, key = { it.id }) { item ->
                        Surface(
                            modifier = Modifier
                                .width(196.dp)
                                .clip(RoundedCornerShape(14.dp))
                                .clickable {
                                    onRestoreHistory(item)
                                    copyText(context, item.text)
                                },
                            shape = RoundedCornerShape(14.dp),
                            color = palette.surface,
                            border = BorderStroke(0.5.dp, palette.hairline),
                        ) {
                            Column(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                                verticalArrangement = Arrangement.spacedBy(3.dp),
                            ) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                ) {
                                    Text(
                                        text = item.timestampLabel,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = palette.textTertiary,
                                    )
                                    Text(
                                        text = AsrOutputFormatter.formatDurationMs(item.metrics.elapsedMs),
                                        style = MaterialTheme.typography.labelSmall,
                                        color = palette.accent,
                                    )
                                }
                                Text(
                                    text = item.text,
                                    style = MaterialTheme.typography.labelMedium,
                                    color = palette.textPrimary,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }
            }

            // Bottom tactile voice dock
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 18.dp, top = 4.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                WaveformVisualizer(
                    isRecording = state.isRecording,
                    isBusy = state.isBusy,
                    amplitude = state.amplitude,
                    elapsedMs = state.recordingElapsedMs,
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceEvenly,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    // Quick language toggle pill
                    Surface(
                        modifier = Modifier
                            .width(88.dp)
                            .clip(RoundedCornerShape(16.dp))
                            .clickable(onClick = onToggleLanguageMode),
                        shape = RoundedCornerShape(16.dp),
                        color = if (state.languageMode == LanguageMode.FORCE_ZH) palette.accentSoft else palette.surface,
                        border = BorderStroke(
                            0.5.dp,
                            if (state.languageMode == LanguageMode.FORCE_ZH) palette.accent else palette.hairline,
                        ),
                    ) {
                        Column(
                            modifier = Modifier.padding(vertical = 10.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                        ) {
                            Text(
                                text = "语种",
                                style = MaterialTheme.typography.labelSmall,
                                color = palette.textTertiary,
                            )
                            Text(
                                text = state.languageMode.shortLabel,
                                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                                color = if (state.languageMode == LanguageMode.FORCE_ZH) palette.accent else palette.textPrimary,
                            )
                        }
                    }

                    // Large Apple-inspired Mic button (supports BOTH tap-toggle AND press-and-hold)
                    MicActionButton(
                        isRecording = state.isRecording,
                        isBusy = state.isBusy,
                        enabled = state.isModelReadyForSelectedTier || state.isRecording,
                        onPressStart = {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            onRequestMicAndStart()
                        },
                        onPressEndStop = {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            onStopRecording()
                        },
                        onTapToggle = {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            if (state.isRecording) onStopRecording() else onRequestMicAndStart()
                        },
                    )

                    // Quick release memory button
                    Surface(
                        modifier = Modifier
                            .width(88.dp)
                            .clip(RoundedCornerShape(16.dp))
                            .clickable(
                                enabled = state.engineState == EngineState.READY ||
                                    state.engineState == EngineState.TRANSCRIBING ||
                                    state.engineState == EngineState.LOADING,
                                onClick = {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onReleaseMemory()
                                },
                            ),
                        shape = RoundedCornerShape(16.dp),
                        color = palette.surface,
                        border = BorderStroke(0.5.dp, palette.hairline),
                    ) {
                        Column(
                            modifier = Modifier.padding(vertical = 10.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.CleaningServices,
                                contentDescription = "释放内存",
                                tint = if (state.engineState == EngineState.READY) palette.textPrimary else palette.textTertiary,
                                modifier = Modifier.size(15.dp),
                            )
                            Text(
                                text = "释放内存",
                                style = MaterialTheme.typography.labelSmall,
                                color = if (state.engineState == EngineState.READY) palette.textPrimary else palette.textTertiary,
                            )
                        }
                    }
                }
            }
        }
    }

    if (showSettings) {
        SettingsSheet(
            state = state,
            onDismiss = { showSettings = false },
            onSelectLanguageMode = onSelectLanguageMode,
            onHotwordsChange = onHotwordsChange,
            onSelectModelTier = onSelectModelTier,
            onThreadsChange = onThreadsChange,
            onIdleUnloadToggle = onIdleUnloadToggle,
            onReleaseMemory = onReleaseMemory,
            onRefreshModels = onRefreshModels,
        )
    }
}

@Composable
private fun StatusBadge(engineState: EngineState) {
    val palette = LocalApplePalette.current
    val (bg, fg) = when (engineState) {
        EngineState.READY -> palette.successSoft to palette.success
        EngineState.LOADING, EngineState.TRANSCRIBING -> palette.accentSoft to palette.accent
        EngineState.DORMANT_RELEASED -> palette.neutralBadgeBg to palette.textSecondary
        EngineState.UNLOADED -> palette.neutralBadgeBg to palette.textSecondary
        EngineState.ERROR -> palette.recordSoft to palette.record
    }
    Row(
        modifier = Modifier
            .clip(CircleShape)
            .background(bg)
            .padding(horizontal = 9.dp, vertical = 3.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(5.dp),
    ) {
        Box(
            modifier = Modifier
                .size(6.dp)
                .clip(CircleShape)
                .background(fg),
        )
        Text(
            text = engineState.badgeText,
            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
            color = fg,
        )
    }
}

@Composable
private fun HeaderIconButton(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    contentDescription: String,
    onClick: () -> Unit,
) {
    val palette = LocalApplePalette.current
    Surface(
        modifier = Modifier
            .size(40.dp)
            .clip(CircleShape)
            .clickable(onClick = onClick),
        shape = CircleShape,
        color = palette.surface,
        border = BorderStroke(0.5.dp, palette.hairline),
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = icon,
                contentDescription = contentDescription,
                tint = palette.textPrimary,
                modifier = Modifier.size(20.dp),
            )
        }
    }
}

@Composable
private fun MetricChip(text: String) {
    val palette = LocalApplePalette.current
    Text(
        text = text,
        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
        color = palette.textSecondary,
        modifier = Modifier
            .clip(CircleShape)
            .background(palette.neutralBadgeBg)
            .padding(horizontal = 8.dp, vertical = 3.dp),
    )
}

@Composable
private fun WaveformVisualizer(
    isRecording: Boolean,
    isBusy: Boolean,
    amplitude: Float,
    elapsedMs: Long,
) {
    val palette = LocalApplePalette.current
    val barCount = 24
    val history = remember { mutableStateListOf<Float>().apply { repeat(barCount) { add(0.08f) } } }

    LaunchedEffect(isRecording, amplitude) {
        if (isRecording) {
            val v = amplitude.coerceIn(0.08f, 1f)
            history.removeAt(0)
            history.add(v)
        }
    }

    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Row(
            modifier = Modifier.height(28.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(3.5.dp),
        ) {
            for (i in 0 until barCount) {
                val centerWeight = 1f - kotlin.math.abs(i - (barCount - 1) / 2f) / (barCount / 2f)
                val targetHeight = if (isRecording) {
                    val sample = history.getOrElse(i) { 0.1f }
                    val wave = (0.18f + sample * (0.45f + 0.55f * centerWeight)).coerceIn(0.12f, 1f)
                    (wave * 26f).dp
                } else {
                    4.dp
                }
                val h by animateDpAsState(
                    targetValue = targetHeight,
                    animationSpec = tween(durationMillis = 80),
                    label = "bar_$i",
                )
                Box(
                    modifier = Modifier
                        .width(3.dp)
                        .height(h)
                        .clip(CircleShape)
                        .background(
                            when {
                                isRecording -> palette.record.copy(alpha = 0.45f + 0.55f * centerWeight)
                                isBusy -> palette.accent.copy(alpha = 0.35f)
                                else -> palette.textTertiary.copy(alpha = 0.25f)
                            },
                        ),
                )
            }
        }
        val caption = when {
            isRecording -> String.format(Locale.US, "录音中 %02d:%02d · 松开或轻触结束", (elapsedMs / 1000) / 60, (elapsedMs / 1000) % 60)
            isBusy -> "正在离线推理，请稍候…"
            else -> "点击开始 / 结束，或按住说话"
        }
        Text(
            text = caption,
            style = MaterialTheme.typography.labelSmall,
            color = if (isRecording) palette.record else palette.textTertiary,
        )
    }
}

@Composable
private fun MicActionButton(
    isRecording: Boolean,
    isBusy: Boolean,
    enabled: Boolean,
    onPressStart: () -> Unit,
    onPressEndStop: () -> Unit,
    onTapToggle: () -> Unit,
) {
    val palette = LocalApplePalette.current
    var isPressed by remember { mutableStateOf(false) }
    val scale by animateFloatAsState(
        targetValue = when {
            isPressed -> 0.92f
            isRecording -> 1.06f
            else -> 1f
        },
        animationSpec = tween(120),
        label = "micScale",
    )

    val bgColor = when {
        isRecording -> palette.record
        isBusy -> palette.accentSoft
        enabled -> palette.accent
        else -> palette.neutralBadgeBg
    }

    Box(
        modifier = Modifier
            .size(86.dp)
            .scale(scale),
        contentAlignment = Alignment.Center,
    ) {
        if (isRecording) {
            Box(
                modifier = Modifier
                    .size(86.dp)
                    .clip(CircleShape)
                    .background(palette.recordSoft),
            )
        }
        Box(
            modifier = Modifier
                .size(72.dp)
                .clip(CircleShape)
                .background(bgColor)
                .pointerInput(isRecording, isBusy, enabled) {
                    if (isBusy) return@pointerInput
                    awaitEachGesture {
                        val down = awaitFirstDown(requireUnconsumed = false)
                        if (!enabled && !isRecording) return@awaitEachGesture
                        isPressed = true
                        val downTime = System.currentTimeMillis()
                        val wasRecording = isRecording
                        var startedByHold = false
                        // If idle and user holds >= 320ms, treat as press-and-hold start
                        val up = withTimeoutOrNullGesture(320L) {
                            waitForUpOrCancellation()
                        }
                        if (up == null) {
                            // Still held after 320ms -> hold-to-talk mode
                            if (!wasRecording) {
                                startedByHold = true
                                onPressStart()
                            }
                            waitForUpOrCancellation()
                            isPressed = false
                            if (startedByHold || System.currentTimeMillis() - downTime >= 350L) {
                                onPressEndStop()
                            }
                        } else {
                            // Quick tap
                            isPressed = false
                            onTapToggle()
                        }
                        down.consume()
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            when {
                isBusy -> CircularProgressIndicator(
                    modifier = Modifier.size(28.dp),
                    color = palette.accent,
                    strokeWidth = 2.8.dp,
                )
                isRecording -> Icon(
                    imageVector = Icons.Rounded.Stop,
                    contentDescription = "停止录音",
                    tint = Color.White,
                    modifier = Modifier.size(34.dp),
                )
                else -> Icon(
                    imageVector = Icons.Rounded.Mic,
                    contentDescription = "开始录音",
                    tint = if (enabled) Color.White else palette.textTertiary,
                    modifier = Modifier.size(32.dp),
                )
            }
        }
    }
}

private suspend fun androidx.compose.ui.input.pointer.AwaitPointerEventScope.withTimeoutOrNullGesture(
    timeMillis: Long,
    block: suspend androidx.compose.ui.input.pointer.AwaitPointerEventScope.() -> androidx.compose.ui.input.pointer.PointerInputChange?,
): androidx.compose.ui.input.pointer.PointerInputChange? {
    return try {
        withTimeout(timeMillis) { block() }
    } catch (_: androidx.compose.ui.input.pointer.PointerEventTimeoutCancellationException) {
        null
    }
}

private fun copyText(context: Context, text: String) {
    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
    cm.setPrimaryClip(ClipData.newPlainText("Qwen3-ASR 听写结果", text))
    Toast.makeText(context, "已复制", Toast.LENGTH_SHORT).show()
}
