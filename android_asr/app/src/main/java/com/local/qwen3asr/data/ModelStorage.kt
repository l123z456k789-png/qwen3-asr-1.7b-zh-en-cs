package com.local.qwen3asr.data

import android.content.Context
import com.local.qwen3asr.nativebridge.ModelTier
import java.io.File

data class ModelFileStatus(
    val fileName: String,
    val exists: Boolean,
    val sizeBytes: Long,
    val path: String,
)

data class ModelInventory(
    val modelDir: String,
    val q4Status: ModelFileStatus,
    val q8Status: ModelFileStatus,
    val mmprojStatus: ModelFileStatus,
) {
    fun statusFor(tier: ModelTier): ModelFileStatus = when (tier) {
        ModelTier.Q4_K_M -> q4Status
        ModelTier.Q8_0 -> q8Status
    }

    fun isTierReady(tier: ModelTier): Boolean = statusFor(tier).exists && mmprojStatus.exists
}

object ModelStorage {
    const val CANONICAL_DIR_HINT = "/sdcard/Android/data/com.local.qwen3asr/files/model/"

    fun getModelDir(context: Context): File {
        val dir = context.getExternalFilesDir("model")
            ?: File(context.filesDir, "model")
        if (!dir.exists()) {
            dir.mkdirs()
        }
        return dir
    }

    fun inspect(context: Context): ModelInventory {
        val dir = getModelDir(context)
        return ModelInventory(
            modelDir = dir.absolutePath,
            q4Status = statFile(dir, ModelTier.Q4_K_M.fileName),
            q8Status = statFile(dir, ModelTier.Q8_0.fileName),
            mmprojStatus = statFile(dir, ModelTier.MMPROJ_FILE_NAME),
        )
    }

    private fun statFile(dir: File, name: String): ModelFileStatus {
        val f = File(dir, name)
        val ok = f.exists() && f.isFile && f.length() > 0L
        return ModelFileStatus(
            fileName = name,
            exists = ok,
            sizeBytes = if (ok) f.length() else 0L,
            path = f.absolutePath,
        )
    }
}
