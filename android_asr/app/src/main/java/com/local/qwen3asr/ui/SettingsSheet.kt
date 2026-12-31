package com.local.qwen3asr.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.CleaningServices
import androidx.compose.material.icons.rounded.ErrorOutline
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.local.qwen3asr.data.AsrOutputFormatter
import com.local.qwen3asr.data.AsrPreferences
import com.local.qwen3asr.data.ModelFileStatus
import com.local.qwen3asr.data.ModelStorage
import com.local.qwen3asr.nativebridge.LanguageMode
import com.local.qwen3asr.nativebridge.ModelTier
import com.local.qwen3asr.ui.theme.LocalApplePalette
import com.local.qwen3asr.viewmodel.AsrUiState
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsSheet(
    state: AsrUiState,
    onDismiss: () -> Unit,
    onSelectLanguageMode: (LanguageMode) -> Unit,
    onHotwordsChange: (String) -> Unit,
    onSelectModelTier: (ModelTier) -> Unit,
    onThreadsChange: (Int) -> Unit,
    onIdleUnloadToggle: (Boolean) -> Unit,
    onReleaseMemory: () -> Unit,
    onRefreshModels: () -> Unit,
) {
    val palette = LocalApplePalette.current
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        containerColor = palette.background,
        dragHandle = {
            Box(
                modifier = Modifier
                    .padding(top = 10.dp, bottom = 6.dp)
                    .width(38.dp)
                    .height(4.dp)
                    .clip(CircleShape)
                    .background(palette.textTertiary.copy(alpha = 0.45f)),
            )
        },
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp)
                .padding(bottom = 28.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "识别设置",
                    style = MaterialTheme.typography.headlineSmall,
                    color = palette.textPrimary,
                )
                Text(
                    text = "纯离线 · 零联网",
                    style = MaterialTheme.typography.labelMedium,
                    color = palette.success,
                    modifier = Modifier
                        .clip(CircleShape)
                        .background(palette.successSoft)
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                )
            }

            // Language Mode Section
            SettingsSectionCard(title = "语种模式") {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    LanguageMode.entries.forEach { mode ->
                        val selected = state.languageMode == mode
                        Surface(
                            modifier = Modifier
                                .weight(1f)
                                .clip(RoundedCornerShape(12.dp))
                                .clickable { onSelectLanguageMode(mode) },
                            shape = RoundedCornerShape(12.dp),
                            color = if (selected) palette.accentSoft else palette.background,
                            border = BorderStroke(
                                width = 1.dp,
                                color = if (selected) palette.accent else palette.hairline,
                            ),
                        ) {
                            Column(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                                verticalArrangement = Arrangement.spacedBy(2.dp),
                            ) {
                                Text(
                                    text = if (mode == LanguageMode.AUTO_BARE) "自动检测" else "强制中文",
                                    style = MaterialTheme.typography.bodyMedium.copy(
                                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                                    ),
                                    color = if (selected) palette.accent else palette.textPrimary,
                                )
                                Text(
                                    text = if (mode == LanguageMode.AUTO_BARE) "bare · 推荐" else "适合重混说",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = palette.textSecondary,
                                )
                            }
                        }
                    }
                }
            }

            // Hotwords Section
            SettingsSectionCard(title = "可选热词（逗号分隔，留空裸跑）") {
                OutlinedTextField(
                    value = state.hotwords,
                    onValueChange = onHotwordsChange,
                    modifier = Modifier.fillMaxWidth(),
                    placeholder = {
                        Text(
                            text = "例如：Kubernetes, PyTorch, 张三",
                            color = palette.textTertiary,
                            fontSize = 14.sp,
                        )
                    },
                    singleLine = false,
                    maxLines = 3,
                    shape = RoundedCornerShape(12.dp),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = palette.accent,
                        unfocusedBorderColor = palette.hairline,
                        focusedContainerColor = palette.background,
                        unfocusedContainerColor = palette.background,
                        focusedTextColor = palette.textPrimary,
                        unfocusedTextColor = palette.textPrimary,
                    ),
                )
            }

            // Model Tier Section
            SettingsSectionCard(
                title = "模型档位",
                trailing = {
                    TextButton(
                        onClick = onRefreshModels,
                        contentPadding = ButtonDefaults.TextButtonContentPadding,
                    ) {
                        Text("重新扫描", fontSize = 13.sp, color = palette.accent)
                    }
                },
            ) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    ModelTier.entries.forEach { tier ->
                        val selected = state.modelTier == tier
                        val fileReady = state.inventory?.isTierReady(tier) == true
                        Surface(
                            modifier = Modifier
                                .fillMaxWidth()
                                .clip(RoundedCornerShape(12.dp))
                                .clickable { onSelectModelTier(tier) },
                            shape = RoundedCornerShape(12.dp),
                            color = if (selected) palette.accentSoft else palette.background,
                            border = BorderStroke(
                                1.dp,
                                if (selected) palette.accent else palette.hairline,
                            ),
                        ) {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 14.dp, vertical = 11.dp),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    Row(
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    ) {
                                        Text(
                                            text = tier.label,
                                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                                            color = if (selected) palette.accent else palette.textPrimary,
                                        )
                                        Text(
                                            text = tier.approxTotalSizeGb,
                                            style = MaterialTheme.typography.labelSmall,
                                            color = palette.textSecondary,
                                        )
                                    }
                                    Text(
                                        text = tier.subtitle,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = palette.textSecondary,
                                    )
                                }
                                Text(
                                    text = if (fileReady) "已就绪" else "缺失",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (fileReady) palette.success else palette.warning,
                                    modifier = Modifier
                                        .clip(CircleShape)
                                        .background(if (fileReady) palette.successSoft else palette.warningSoft)
                                        .padding(horizontal = 8.dp, vertical = 3.dp),
                                )
                            }
                        }
                    }

                    HorizontalDivider(
                        modifier = Modifier.padding(vertical = 4.dp),
                        color = palette.hairline,
                    )

                    Text(
                        text = "模型目录（ADB 推模目标）",
                        style = MaterialTheme.typography.labelMedium,
                        color = palette.textSecondary,
                    )
                    Text(
                        text = state.inventory?.modelDir ?: ModelStorage.CANONICAL_DIR_HINT,
                        style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
                        color = palette.textTertiary,
                    )
                    Spacer(modifier = Modifier.height(2.dp))
                    state.inventory?.let { inv ->
                        ModelFileStatusRow(inv.q4Status)
                        ModelFileStatusRow(inv.q8Status)
                        ModelFileStatusRow(inv.mmprojStatus)
                    }
                }
            }

            // Performance & Memory Section
            SettingsSectionCard(title = "性能与内存") {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "CPU 推理线程数",
                            style = MaterialTheme.typography.bodyMedium,
                            color = palette.textPrimary,
                        )
                        Text(
                            text = "${state.threads} 线程",
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                            color = palette.accent,
                        )
                    }
                    Slider(
                        value = state.threads.toFloat(),
                        onValueChange = { onThreadsChange(it.roundToInt()) },
                        valueRange = AsrPreferences.MIN_THREADS.toFloat()..AsrPreferences.MAX_THREADS.toFloat(),
                        steps = AsrPreferences.MAX_THREADS - AsrPreferences.MIN_THREADS - 1,
                        colors = SliderDefaults.colors(
                            thumbColor = palette.accent,
                            activeTrackColor = palette.accent,
                            inactiveTrackColor = palette.hairline,
                        ),
                    )
                    Text(
                        text = "骁龙 8 至尊版推荐 6 线程（避免抢小核降速），可在 4 / 6 / 8 之间实测择优。",
                        style = MaterialTheme.typography.labelSmall,
                        color = palette.textSecondary,
                    )

                    HorizontalDivider(color = palette.hairline)

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "闲置 3 分钟自动休眠释放",
                                style = MaterialTheme.typography.bodyMedium,
                                color = palette.textPrimary,
                            )
                            Text(
                                text = "后台或空闲时卸载模型上下文，让内存回落",
                                style = MaterialTheme.typography.labelSmall,
                                color = palette.textSecondary,
                            )
                        }
                        Switch(
                            checked = state.idleAutoUnloadEnabled,
                            onCheckedChange = onIdleUnloadToggle,
                            colors = SwitchDefaults.colors(
                                checkedThumbColor = Color.White,
                                checkedTrackColor = palette.accent,
                            ),
                        )
                    }

                    HorizontalDivider(color = palette.hairline)

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column {
                            Text(
                                text = "当前进程 PSS 内存",
                                style = MaterialTheme.typography.labelMedium,
                                color = palette.textSecondary,
                            )
                            Text(
                                text = AsrOutputFormatter.formatMemoryMb(state.pssMemoryMb),
                                style = MaterialTheme.typography.titleMedium,
                                color = palette.textPrimary,
                            )
                        }
                        Surface(
                            modifier = Modifier
                                .clip(RoundedCornerShape(12.dp))
                                .clickable(onClick = onReleaseMemory),
                            shape = RoundedCornerShape(12.dp),
                            color = palette.recordSoft,
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 9.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.CleaningServices,
                                    contentDescription = null,
                                    tint = palette.record,
                                    modifier = Modifier.size(16.dp),
                                )
                                Text(
                                    text = "立即释放内存",
                                    style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                                    color = palette.record,
                                    fontSize = 14.sp,
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SettingsSectionCard(
    title: String,
    trailing: (@Composable () -> Unit)? = null,
    content: @Composable () -> Unit,
) {
    val palette = LocalApplePalette.current
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        color = palette.surface,
        border = BorderStroke(0.5.dp, palette.hairline),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.labelMedium,
                    color = palette.textSecondary,
                )
                trailing?.invoke()
            }
            content()
        }
    }
}

@Composable
private fun ModelFileStatusRow(status: ModelFileStatus) {
    val palette = LocalApplePalette.current
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Row(
            modifier = Modifier.weight(1f),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Icon(
                imageVector = if (status.exists) Icons.Rounded.CheckCircle else Icons.Rounded.ErrorOutline,
                contentDescription = null,
                tint = if (status.exists) palette.success else palette.warning,
                modifier = Modifier.size(14.dp),
            )
            Text(
                text = status.fileName,
                style = MaterialTheme.typography.labelSmall.copy(fontFamily = FontFamily.Monospace),
                color = palette.textPrimary,
                maxLines = 1,
            )
        }
        Spacer(modifier = Modifier.width(6.dp))
        Text(
            text = AsrOutputFormatter.formatFileSizeMb(status.sizeBytes),
            style = MaterialTheme.typography.labelSmall,
            color = if (status.exists) palette.textSecondary else palette.warning,
        )
    }
}
