package com.local.qwen3asr

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.getValue
import androidx.core.content.ContextCompat
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.ProcessLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.local.qwen3asr.ui.MainScreen
import com.local.qwen3asr.ui.theme.Qwen3AsrTheme
import com.local.qwen3asr.viewmodel.AsrViewModel

class MainActivity : ComponentActivity() {
    private val viewModel: AsrViewModel by viewModels()

    private val micPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) {
            viewModel.startRecording()
        }
    }

    private val pickAudioLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            viewModel.transcribeAudioUri(uri)
        }
    }

    private val processObserver = object : DefaultLifecycleObserver {
        override fun onStop(owner: LifecycleOwner) {
            viewModel.onAppBackgrounded()
        }

        override fun onStart(owner: LifecycleOwner) {
            viewModel.onAppForegrounded()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        ProcessLifecycleOwner.get().lifecycle.addObserver(processObserver)

        setContent {
            Qwen3AsrTheme {
                val state by viewModel.uiState.collectAsStateWithLifecycle()
                MainScreen(
                    state = state,
                    onRequestMicAndStart = ::requestMicAndStart,
                    onStopRecording = viewModel::stopRecordingAndTranscribe,
                    onImportAudioClick = {
                        pickAudioLauncher.launch(arrayOf("audio/*", "application/octet-stream"))
                    },
                    onTranscriptChange = viewModel::updateTranscriptText,
                    onClearTranscript = viewModel::clearTranscript,
                    onRestoreHistory = viewModel::restoreHistoryItem,
                    onToggleLanguageMode = viewModel::toggleLanguageMode,
                    onSelectLanguageMode = viewModel::setLanguageMode,
                    onHotwordsChange = viewModel::setHotwords,
                    onSelectModelTier = viewModel::setModelTier,
                    onThreadsChange = viewModel::setThreads,
                    onIdleUnloadToggle = viewModel::setIdleAutoUnloadEnabled,
                    onReleaseMemory = viewModel::releaseMemoryNow,
                    onRefreshModels = viewModel::refreshInventory,
                    onDismissError = viewModel::dismissError,
                )
            }
        }

        handleAudioIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleAudioIntent(intent)
    }

    override fun onDestroy() {
        ProcessLifecycleOwner.get().lifecycle.removeObserver(processObserver)
        super.onDestroy()
    }

    private fun requestMicAndStart() {
        val granted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) {
            viewModel.startRecording()
        } else {
            micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    private fun handleAudioIntent(intent: Intent?) {
        if (intent == null) return
        val uri: Uri? = when (intent.action) {
            Intent.ACTION_SEND -> {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
                } else {
                    @Suppress("DEPRECATION")
                    intent.getParcelableExtra(Intent.EXTRA_STREAM)
                }
            }
            Intent.ACTION_VIEW -> intent.data
            else -> null
        }
        if (uri != null) {
            intent.action = Intent.ACTION_MAIN
            viewModel.transcribeAudioUri(uri)
        }
    }
}
