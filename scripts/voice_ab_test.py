#!/usr/bin/env python3
"""Zero-dependency local microphone A/B audition web app for Qwen3-ASR-1.7B.

Left  (Base reference): .work/models/Qwen3-ASR-1.7B (BF16 on RTX 5060 via PyTorch)
Right (FT Q8_0 GGUF)  : .work/tools/llama-bin/llama-server.exe (CPU -ngl 0)

Binds strictly to http://127.0.0.1:7865 with zero external CDN dependencies and
strictly locks all caches/temp files inside <PROJECT_ROOT>/.work/.
"""

from __future__ import annotations

import os
import pathlib

# Strict zero-C-drive-write environment lock BEFORE importing torch/hf/qwen_asr
PROJECT_ROOT = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent)
WORK_ROOT = PROJECT_ROOT / ".work"
CACHE_ROOT = WORK_ROOT / "cache"
TMP_AUDIO_DIR = WORK_ROOT / "tmp" / "voice_ab_test"
LOG_DIR = WORK_ROOT / "logs"

_ENV_DEFAULTS = {
    "HF_HOME": str(CACHE_ROOT / "hf"),
    "HF_HUB_CACHE": str(CACHE_ROOT / "hf" / "hub"),
    "HF_DATASETS_CACHE": str(CACHE_ROOT / "hf_datasets"),
    "HF_XET_CACHE": str(CACHE_ROOT / "hf_xet"),
    "HF_ENDPOINT": "https://hf-mirror.com",
    "MODELSCOPE_HOME": str(CACHE_ROOT / "modelscope"),
    "MODELSCOPE_CACHE": str(CACHE_ROOT / "modelscope" / "cache"),
    "MODELSCOPE_CREDENTIALS_PATH": str(CACHE_ROOT / "modelscope" / "credentials"),
    "UV_CACHE_DIR": str(CACHE_ROOT / "uv"),
    "UV_PYTHON_INSTALL_DIR": str(CACHE_ROOT / "uv_python"),
    "PIP_CACHE_DIR": str(CACHE_ROOT / "pip"),
    "XDG_CACHE_HOME": str(CACHE_ROOT / "xdg"),
    "TORCH_HOME": str(CACHE_ROOT / "torch"),
    "TRITON_CACHE_DIR": str(CACHE_ROOT / "triton"),
    "NUMBA_CACHE_DIR": str(CACHE_ROOT / "numba"),
    "MPLCONFIGDIR": str(CACHE_ROOT / "mpl"),
    "TMP": str(WORK_ROOT / "tmp"),
    "TEMP": str(WORK_ROOT / "tmp"),
    "TMPDIR": str(WORK_ROOT / "tmp"),
    "PYTHONUTF8": "1",
    "PYTHONIOENCODING": "utf-8",
    "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128",
}
for _k, _v in _ENV_DEFAULTS.items():
    os.environ.setdefault(_k, _v)

for _d in (
    CACHE_ROOT / "hf" / "hub",
    CACHE_ROOT / "hf_datasets",
    CACHE_ROOT / "modelscope" / "cache",
    CACHE_ROOT / "torch",
    CACHE_ROOT / "xdg",
    WORK_ROOT / "tmp",
    TMP_AUDIO_DIR,
    LOG_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

import atexit
import concurrent.futures
import datetime as dt
import gc
import io
import json
import math
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import httpx
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from asr_eval_utils import BatchedQwen3ASR  # noqa: E402

LLAMA_SERVER = WORK_ROOT / "tools" / "llama-bin" / "llama-server.exe"
Q8_MODEL = WORK_ROOT / "exports" / "gguf_final" / "qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf"
MMPROJ = WORK_ROOT / "exports" / "gguf_final" / "mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf"
BASE_MODEL_DIR = WORK_ROOT / "models" / "Qwen3-ASR-1.7B"
LLAMA_LOG = LOG_DIR / "voice_ab_llama_server.log"

WEB_HOST = "127.0.0.1"
WEB_PORT = 7865
LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 18091
LLAMA_URL = f"http://{LLAMA_HOST}:{LLAMA_PORT}"

SAFE_WAV_RE = re.compile(r"^[A-Za-z0-9._-]+\.wav$")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB guard


def _log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _tail_file(path: pathlib.Path, max_lines: int = 30) -> str:
    if not path.exists():
        return "(log file not created)"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception as exc:
        return f"(failed to read log: {exc})"


def _is_safe_wav_name(name: str) -> bool:
    if not name or "/" in name or "\\" in name or ".." in name:
        return False
    return bool(SAFE_WAV_RE.fullmatch(name))


def _vram_stats() -> tuple[str, float, float]:
    if not torch.cuda.is_available():
        return "CPU", 0.0, 0.0
    name = torch.cuda.get_device_name(0)
    alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
    resv_mb = round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1)
    return name, alloc_mb, resv_mb


def normalize_wav_to_16k_mono(raw_bytes: bytes) -> tuple[np.ndarray, bytes, str, float]:
    """Decode WAV bytes, convert to 16kHz mono float32 & PCM16 WAV, and persist to TMP_AUDIO_DIR."""
    if not raw_bytes:
        raise ValueError("音频数据为空")
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception as exc:
        raise ValueError(f"无法解析 WAV 文件: {exc}") from exc

    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)

    if sr <= 0:
        raise ValueError(f"无效采样率: {sr}")
    if sr != 16000:
        g = math.gcd(16000, int(sr))
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)

    if wav.shape[0] < 1600:
        raise ValueError("录音过短（至少需要 0.1 秒有效音频）")

    wav = np.clip(wav, -1.0, 1.0)
    duration_s = round(float(wav.shape[0]) / 16000.0, 3)

    buf = io.BytesIO()
    sf.write(buf, wav, 16000, format="WAV", subtype="PCM_16")
    canonical_bytes = buf.getvalue()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"clip_{ts}.wav"
    out_path = TMP_AUDIO_DIR / filename
    out_path.write_bytes(canonical_bytes)
    return wav, canonical_bytes, filename, duration_s


def load_saved_wav(filename: str) -> tuple[np.ndarray, bytes, str, float]:
    """Reload a previously stored canonical WAV clip strictly inside TMP_AUDIO_DIR."""
    if not _is_safe_wav_name(filename):
        raise ValueError("非法音频文件名")
    path = (TMP_AUDIO_DIR / filename).resolve()
    if path.parent != TMP_AUDIO_DIR.resolve() or not path.is_file():
        raise FileNotFoundError(f"未找到暂存音频: {filename}")
    canonical_bytes = path.read_bytes()
    wav, sr = sf.read(io.BytesIO(canonical_bytes), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = math.gcd(16000, int(sr))
        wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
    duration_s = round(float(wav.shape[0]) / 16000.0, 3)
    return wav, canonical_bytes, filename, duration_s


class BackendManager:
    def __init__(self) -> None:
        self.base_asr: Optional[BatchedQwen3ASR] = None
        self.llama_proc: Optional[subprocess.Popen] = None
        self._llama_log_fp = None
        self.base_ready = False
        self.ft_ready = False
        self.base_load_s: Optional[float] = None
        self.llama_startup_s: Optional[float] = None
        self.base_lock = threading.Lock()
        self.ft_lock = threading.Lock()
        self._shutdown_lock = threading.Lock()
        self._cleaned = False
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    def _validate_paths(self) -> None:
        for label, path in (
            ("llama-server.exe", LLAMA_SERVER),
            ("Q8_0 GGUF", Q8_MODEL),
            ("mmproj-f16 GGUF", MMPROJ),
            ("Base Qwen3-ASR-1.7B dir", BASE_MODEL_DIR),
        ):
            if not path.exists():
                raise FileNotFoundError(f"缺少必要路径 ({label}): {path}")

    def start(self) -> None:
        self._validate_paths()
        TMP_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)

        # Launch llama-server.exe first (CPU -ngl 0), redirecting directly to file to avoid PIPE deadlock.
        _log(f"Starting llama-server.exe (CPU -ngl 0) on {LLAMA_URL} ...")
        self._llama_log_fp = open(LLAMA_LOG, "w", encoding="utf-8", errors="replace")
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        srv_cmd = [
            str(LLAMA_SERVER),
            "-m", str(Q8_MODEL),
            "--mmproj", str(MMPROJ),
            "--host", LLAMA_HOST,
            "--port", str(LLAMA_PORT),
            "-ngl", "0",
        ]
        t_llama = time.perf_counter()
        self.llama_proc = subprocess.Popen(
            srv_cmd,
            stdout=self._llama_log_fp,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

        # Concurrently load Base Qwen3-ASR-1.7B BF16 onto RTX 5060.
        _log(f"Loading Base Qwen3-ASR-1.7B (BF16) from {BASE_MODEL_DIR} onto cuda:0 ...")
        try:
            self.base_asr = BatchedQwen3ASR(BASE_MODEL_DIR)
            self.base_load_s = self.base_asr.load_time_s
            self.base_ready = True
            gpu_name, alloc_mb, resv_mb = _vram_stats()
            _log(
                f"Base model ready in {self.base_load_s}s | {gpu_name} "
                f"VRAM alloc={alloc_mb} MiB, reserved={resv_mb} MiB"
            )
        except Exception:
            self.cleanup()
            raise

        # Poll llama-server /health up to 60s.
        _log("Waiting for llama-server /health ...")
        healthy = False
        while time.perf_counter() - t_llama < 60.0:
            if self.llama_proc.poll() is not None:
                rc = self.llama_proc.returncode
                tail = _tail_file(LLAMA_LOG, 35)
                self.cleanup()
                raise RuntimeError(f"llama-server exited early (code={rc}):\n{tail}")
            try:
                resp = httpx.get(f"{LLAMA_URL}/health", timeout=2.0)
                if resp.status_code == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(0.4)

        if not healthy:
            tail = _tail_file(LLAMA_LOG, 35)
            self.cleanup()
            raise TimeoutError(f"llama-server did not become healthy within 60s:\n{tail}")

        self.llama_startup_s = round(time.perf_counter() - t_llama, 2)
        self.ft_ready = True
        _log(f"llama-server ready in {self.llama_startup_s}s (log: {LLAMA_LOG})")

    def status(self) -> dict:
        if self.llama_proc is not None and self.llama_proc.poll() is not None:
            self.ft_ready = False
        gpu_name, alloc_mb, resv_mb = _vram_stats()
        return {
            "ready": bool(self.base_ready and self.ft_ready),
            "base_ready": self.base_ready,
            "ft_ready": self.ft_ready,
            "base_model": "Qwen3-ASR-1.7B (BF16 · RTX 5060)",
            "ft_model": "qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf + mmproj-f16 (CPU -ngl 0)",
            "base_load_s": self.base_load_s,
            "llama_startup_s": self.llama_startup_s,
            "gpu_name": gpu_name,
            "vram_allocated_mb": alloc_mb,
            "vram_reserved_mb": resv_mb,
        }

    def _run_base(self, wav_f32: np.ndarray, mode: str, hotwords: str) -> dict:
        t0 = time.perf_counter()
        if not self.base_ready or self.base_asr is None:
            return {"ok": False, "error": "原厂 Base 模型未就绪", "elapsed_ms": 0}
        lang_arg = "Chinese" if mode == "zh" else None
        ctx_arg = hotwords.strip()
        try:
            with self.base_lock:
                results = self.base_asr.infer_batch(
                    [wav_f32],
                    [lang_arg],
                    [ctx_arg],
                    max_new_tokens=512,
                )
                det_lang, txt, raw = results[0]
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            return {
                "ok": True,
                "text": txt,
                "language": det_lang or "(未标注)",
                "forced": (mode == "zh"),
                "elapsed_ms": elapsed_ms,
                "raw": raw,
            }
        except Exception as exc:
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            return {"ok": False, "error": str(exc), "elapsed_ms": elapsed_ms}

    def _run_ft(self, canonical_bytes: bytes, filename: str, mode: str, hotwords: str) -> dict:
        t0 = time.perf_counter()
        if not self.ft_ready:
            return {"ok": False, "error": "微调 llama-server 未就绪", "elapsed_ms": 0}
        if self.llama_proc is not None and self.llama_proc.poll() is not None:
            self.ft_ready = False
            return {"ok": False, "error": f"llama-server 已退出 (code={self.llama_proc.returncode})", "elapsed_ms": 0}

        # Note: llama-server only accepts response_format="json" (default); do NOT pass verbose_json.
        form_data: dict[str, str] = {"temperature": "0"}
        if mode == "zh":
            form_data["language"] = "zh"
        hw = hotwords.strip()
        if hw:
            form_data["prompt"] = hw

        try:
            with self.ft_lock:
                resp = httpx.post(
                    f"{LLAMA_URL}/v1/audio/transcriptions",
                    data=form_data,
                    files={"file": (filename, canonical_bytes, "audio/wav")},
                    timeout=180.0,
                )
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            if resp.status_code != 200:
                return {
                    "ok": False,
                    "error": f"HTTP {resp.status_code}: {resp.text[:400]}",
                    "elapsed_ms": elapsed_ms,
                }
            body = resp.json()
            lang_label = "Chinese (强制 zh)" if mode == "zh" else "自动检测 (API 已剥离标签)"
            return {
                "ok": True,
                "text": body.get("text", ""),
                "language": lang_label,
                "elapsed_ms": elapsed_ms,
                "usage": body.get("usage"),
            }
        except Exception as exc:
            elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
            return {"ok": False, "error": str(exc), "elapsed_ms": elapsed_ms}

    def transcribe_both(
        self,
        wav_f32: np.ndarray,
        canonical_bytes: bytes,
        filename: str,
        mode: str,
        hotwords: str,
    ) -> dict:
        fut_base = self._executor.submit(self._run_base, wav_f32, mode, hotwords)
        fut_ft = self._executor.submit(self._run_ft, canonical_bytes, filename, mode, hotwords)
        base_res = fut_base.result()
        ft_res = fut_ft.result()
        return {"base": base_res, "ft": ft_res}

    def cleanup(self) -> None:
        with self._shutdown_lock:
            if self._cleaned:
                return
            self._cleaned = True

        self.base_ready = False
        self.ft_ready = False
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

        if self.llama_proc is not None:
            proc = self.llama_proc
            self.llama_proc = None
            if proc.poll() is None:
                _log("Terminating llama-server.exe ...")
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass

        if self._llama_log_fp is not None:
            try:
                self._llama_log_fp.flush()
                self._llama_log_fp.close()
            except Exception:
                pass
            self._llama_log_fp = None

        if self.base_asr is not None:
            _log("Releasing Base PyTorch model and CUDA cache ...")
            try:
                self.base_asr.close()
            except Exception:
                pass
            self.base_asr = None
            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        _log("Cleanup complete.")


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Qwen3-ASR-1.7B 同屏 A/B 试音台</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #171a21;
    --panel-2: #1e232d;
    --border: #2a3140;
    --text: #e6ebf2;
    --muted: #93a0b4;
    --accent: #3b82f6;
    --accent-2: #10b981;
    --warn: #f59e0b;
    --danger: #ef4444;
    --danger-bg: rgba(239, 68, 68, 0.14);
    --ok-bg: rgba(16, 185, 129, 0.14);
    --warn-bg: rgba(245, 158, 11, 0.16);
    --blue-bg: rgba(59, 130, 246, 0.14);
    --radius: 12px;
    --shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
    line-height: 1.5;
  }
  .wrap {
    max-width: 1180px;
    margin: 0 auto;
    padding: 18px 20px 36px;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 16px;
  }
  .title-block h1 {
    margin: 0;
    font-size: 19px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }
  .title-block .sub {
    color: var(--muted);
    font-size: 12.5px;
    margin-top: 2px;
  }
  .header-right {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border-radius: 999px;
    font-size: 12px;
    border: 1px solid var(--border);
    background: var(--panel);
    color: var(--muted);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--muted);
  }
  .pill.ok { color: #a7f3d0; border-color: rgba(16, 185, 129, 0.45); background: var(--ok-bg); }
  .pill.ok .dot { background: var(--accent-2); }
  .pill.err { color: #fecaca; border-color: rgba(239, 68, 68, 0.45); background: var(--danger-bg); }
  .pill.err .dot { background: var(--danger); }

  button {
    font: inherit;
    cursor: pointer;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 14px;
    background: var(--panel-2);
    color: var(--text);
    transition: background 0.15s, border-color 0.15s, transform 0.06s;
  }
  button:hover:not(:disabled) { border-color: #46536b; background: #252c38; }
  button:active:not(:disabled) { transform: translateY(1px); }
  button:disabled { opacity: 0.48; cursor: not-allowed; }

  .btn-danger {
    background: rgba(239, 68, 68, 0.16);
    border-color: rgba(239, 68, 68, 0.5);
    color: #fecaca;
    font-weight: 600;
    font-size: 12.5px;
    padding: 7px 12px;
  }
  .btn-danger:hover:not(:disabled) { background: rgba(239, 68, 68, 0.28); border-color: var(--danger); }

  .banner {
    display: none;
    margin-bottom: 14px;
    padding: 12px 14px;
    border-radius: var(--radius);
    font-size: 13.5px;
    border: 1px solid var(--border);
    background: var(--panel);
  }
  .banner.show { display: block; }
  .banner.err { background: var(--danger-bg); border-color: rgba(239,68,68,0.5); color: #fecaca; }
  .banner.done { background: var(--ok-bg); border-color: rgba(16,185,129,0.5); color: #d1fae5; }

  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
    box-shadow: var(--shadow);
    margin-bottom: 16px;
  }

  .controls-grid {
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 16px;
  }
  @media (max-width: 820px) {
    .controls-grid { grid-template-columns: 1fr; }
  }

  .rec-area {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .rec-row {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  .btn-rec {
    min-width: 170px;
    padding: 12px 18px;
    font-size: 15px;
    font-weight: 700;
    background: var(--accent);
    border-color: #60a5fa;
    color: #ffffff;
  }
  .btn-rec:hover:not(:disabled) { background: #2563eb; border-color: #93c5fd; }
  .btn-rec.recording {
    background: var(--danger);
    border-color: #f87171;
    animation: pulse 1.2s ease-in-out infinite;
  }
  @keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55); }
    50% { box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
  }
  .timer {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 17px;
    font-weight: 600;
    color: var(--text);
    min-width: 72px;
  }
  .meter {
    flex: 1;
    min-width: 120px;
    height: 10px;
    background: #0c0f14;
    border: 1px solid var(--border);
    border-radius: 999px;
    overflow: hidden;
  }
  .meter-fill {
    height: 100%;
    width: 0%;
    background: linear-gradient(90deg, #10b981 0%, #f59e0b 75%, #ef4444 100%);
    transition: width 0.05s linear;
  }

  .dropzone {
    border: 1.5px dashed #394459;
    border-radius: 10px;
    padding: 11px 14px;
    text-align: center;
    font-size: 13px;
    color: var(--muted);
    background: #12151c;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  .dropzone:hover, .dropzone.drag {
    border-color: var(--accent);
    background: rgba(59, 130, 246, 0.08);
    color: var(--text);
  }
  .dropzone input { display: none; }

  .opts-area {
    display: flex;
    flex-direction: column;
    gap: 11px;
  }
  .field-label {
    font-size: 12.5px;
    color: var(--muted);
    margin-bottom: 5px;
    display: block;
  }
  .seg {
    display: inline-flex;
    background: #101319;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 3px;
    gap: 3px;
    width: 100%;
  }
  .seg button {
    flex: 1;
    border: none;
    background: transparent;
    color: var(--muted);
    padding: 7px 10px;
    font-size: 13px;
    border-radius: 7px;
  }
  .seg button.active {
    background: var(--blue-bg);
    color: #dbeafe;
    border: 1px solid rgba(59, 130, 246, 0.5);
    font-weight: 600;
  }
  .hw-row {
    display: flex;
    gap: 8px;
  }
  .hw-row input {
    flex: 1;
    background: #101319;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 9px;
    padding: 8px 11px;
    font-size: 13.5px;
    outline: none;
  }
  .hw-row input:focus { border-color: var(--accent); }
  .opts-actions {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .status-line {
    font-size: 12.5px;
    color: var(--muted);
  }

  .replay-bar {
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
    padding: 12px 16px;
  }
  .replay-meta {
    font-size: 12.5px;
    color: var(--muted);
    min-width: 190px;
  }
  .replay-meta strong { color: var(--text); }
  audio {
    flex: 1;
    min-width: 240px;
    height: 36px;
  }

  .compare-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  @media (max-width: 820px) {
    .compare-grid { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    box-shadow: var(--shadow);
    min-height: 210px;
  }
  .card.ft { border-color: rgba(16, 185, 129, 0.45); }
  .card-head {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 10px;
  }
  .card-title {
    font-size: 15px;
    font-weight: 700;
  }
  .card-sub {
    font-size: 12px;
    color: var(--muted);
    margin-top: 2px;
  }
  .badge-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .badge {
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 999px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--text);
  }
  .badge.ok { background: var(--ok-bg); border-color: rgba(16,185,129,0.45); color: #a7f3d0; }
  .badge.warn { background: var(--warn-bg); border-color: rgba(245,158,11,0.55); color: #fde68a; font-weight: 600; }
  .badge.blue { background: var(--blue-bg); border-color: rgba(59,130,246,0.45); color: #bfdbfe; }
  .badge.err { background: var(--danger-bg); border-color: rgba(239,68,68,0.5); color: #fecaca; }
  .transcript {
    flex: 1;
    background: #101319;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px;
    font-size: 17px;
    line-height: 1.65;
    white-space: pre-wrap;
    word-break: break-word;
    min-height: 108px;
  }
  .transcript.empty { color: var(--muted); font-size: 13.5px; }
  .card-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 12px;
    color: var(--muted);
  }
  .btn-sm {
    padding: 4px 10px;
    font-size: 12px;
    border-radius: 7px;
  }

  .history h3 {
    margin: 0 0 10px;
    font-size: 13.5px;
    color: var(--muted);
    font-weight: 600;
  }
  .hist-empty { font-size: 12.5px; color: var(--muted); }
  .hist-item {
    display: grid;
    grid-template-columns: auto 1fr 1fr auto;
    gap: 10px;
    align-items: start;
    padding: 9px 10px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: #12151c;
    margin-bottom: 8px;
    font-size: 12.5px;
  }
  @media (max-width: 820px) {
    .hist-item { grid-template-columns: 1fr; }
  }
  .hist-tag { color: var(--muted); white-space: nowrap; font-family: ui-monospace, Consolas, monospace; font-size: 11.5px; }
  .hist-txt { word-break: break-word; }
  .hist-txt b { color: var(--muted); font-weight: 600; margin-right: 4px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title-block">
      <h1>Qwen3-ASR-1.7B 同屏 A/B 试音台</h1>
      <div class="sub">纯本地闭环 · 左栏原厂 BF16 (RTX 5060) vs 右栏微调 Q8_0 GGUF (llama-server CPU -ngl 0)</div>
    </div>
    <div class="header-right">
      <span id="pillBase" class="pill"><span class="dot"></span>Base GPU: 检测中</span>
      <span id="pillFt" class="pill"><span class="dot"></span>Q8_0 CPU: 检测中</span>
      <button id="btnShutdown" class="btn-danger" type="button">关闭服务并释放显存/内存</button>
    </div>
  </header>

  <div id="banner" class="banner"></div>

  <section class="panel">
    <div class="controls-grid">
      <div class="rec-area">
        <div class="rec-row">
          <button id="btnRec" class="btn-rec" type="button">开始录音</button>
          <span id="recTimer" class="timer">00:00.0</span>
          <div class="meter" title="实时麦克风音量">
            <div id="meterFill" class="meter-fill"></div>
          </div>
        </div>
        <label id="dropzone" class="dropzone" for="wavFile">
          点击选择或拖入已有 <strong>.wav</strong> 文件（自动转 16kHz 单声道 PCM16）
          <input id="wavFile" type="file" accept=".wav,audio/wav" />
        </label>
      </div>

      <div class="opts-area">
        <div>
          <span class="field-label">语种模式</span>
          <div class="seg" role="group" aria-label="语种模式">
            <button id="modeBare" class="active" type="button" data-mode="bare">自动语种 (bare)</button>
            <button id="modeZh" type="button" data-mode="zh">强制中文 (zh)</button>
          </div>
        </div>
        <div>
          <label class="field-label" for="hotwords">可选热词（测灵敏度与无回显，留空即裸跑）</label>
          <div class="hw-row">
            <input id="hotwords" type="text" placeholder="例如: Kubernetes, PyTorch, TensorRT, CrispASR（留空即裸跑）" />
            <button id="btnClearHw" type="button" class="btn-sm">清空</button>
          </div>
        </div>
        <div class="opts-actions">
          <button id="btnRerun" type="button" disabled>用当前音频重新对比</button>
          <span id="statusLine" class="status-line">就绪，点击「开始录音」或拖入 .wav 开始对比</span>
        </div>
      </div>
    </div>
  </section>

  <section class="panel replay-bar">
    <div class="replay-meta">
      <div><strong>当前录音回放</strong></div>
      <div id="audioMeta">暂无录音 · 16kHz Mono PCM16</div>
    </div>
    <audio id="player" controls preload="metadata"></audio>
  </section>

  <section class="compare-grid">
    <article class="card base">
      <div class="card-head">
        <div>
          <div class="card-title">原厂对照 · Base</div>
          <div class="card-sub">Qwen3-ASR-1.7B · BF16 · RTX 5060</div>
        </div>
        <button id="copyBase" class="btn-sm" type="button">复制</button>
      </div>
      <div class="badge-row">
        <span id="baseLang" class="badge">语种: —</span>
        <span id="baseTime" class="badge blue">耗时: —</span>
      </div>
      <div id="baseText" class="transcript empty">等待录音或上传 WAV...</div>
      <div class="card-foot">
        <span id="baseFoot">若 bare 模式下显示 English，说明原厂把中英混说误判为纯英文</span>
      </div>
    </article>

    <article class="card ft">
      <div class="card-head">
        <div>
          <div class="card-title">微调成品 · Q8_0 GGUF</div>
          <div class="card-sub">llama-server CPU (-ngl 0) · mmproj-f16</div>
        </div>
        <button id="copyFt" class="btn-sm" type="button">复制</button>
      </div>
      <div class="badge-row">
        <span id="ftLang" class="badge ok">语种: —</span>
        <span id="ftTime" class="badge blue">耗时: —</span>
        <span id="ftUsage" class="badge" style="display:none;">tokens: —</span>
      </div>
      <div id="ftText" class="transcript empty">等待录音或上传 WAV...</div>
      <div class="card-foot">
        <span id="ftFoot">走标准 OpenAI 兼容 /v1/audio/transcriptions 接口</span>
      </div>
    </article>
  </section>

  <section class="panel history">
    <h3>本次试音记录（仅缓存在当前浏览器页面，关闭即清空）</h3>
    <div id="histList" class="hist-empty">暂无记录</div>
  </section>
</div>

<script>
(() => {
  const TARGET_SR = 16000;
  let currentMode = "bare";
  let lastFilename = null;
  let lastAudioUrl = null;
  let isRecording = false;
  let isBusy = false;
  let isClosed = false;

  // Audio recorder refs
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let processorNode = null;
  let analyserNode = null;
  let pcmChunks = [];
  let recordSampleRate = 48000;
  let recStartMs = 0;
  let timerId = null;
  let meterRafId = null;
  const historyItems = [];

  const $ = (id) => document.getElementById(id);

  function showBanner(msg, cls) {
    const el = $("banner");
    el.className = "banner show " + (cls || "");
    el.textContent = msg;
  }

  function hideBanner() {
    $("banner").className = "banner";
  }

  function setStatus(msg) {
    $("statusLine").textContent = msg;
  }

  function fmtTimer(ms) {
    const totalSec = ms / 1000;
    const m = Math.floor(totalSec / 60);
    const s = Math.floor(totalSec % 60);
    const d = Math.floor((totalSec % 1) * 10);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${d}`;
  }

  function setBusy(busy) {
    isBusy = busy;
    $("btnRec").disabled = isClosed || (busy && !isRecording);
    $("btnRerun").disabled = isClosed || busy || !lastFilename;
    $("wavFile").disabled = isClosed || busy;
  }

  async function refreshHealth() {
    if (isClosed) return;
    try {
      const r = await fetch("/api/status", { cache: "no-store" });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const s = await r.json();
      const pb = $("pillBase");
      const pf = $("pillFt");
      pb.className = "pill " + (s.base_ready ? "ok" : "err");
      pb.innerHTML = `<span class="dot"></span>Base GPU: ${s.base_ready ? "就绪 (" + s.vram_reserved_mb + " MiB)" : "未就绪"}`;
      pf.className = "pill " + (s.ft_ready ? "ok" : "err");
      pf.innerHTML = `<span class="dot"></span>Q8_0 CPU: ${s.ft_ready ? "就绪" : "未就绪"}`;
    } catch (e) {
      if (!isClosed) {
        $("pillBase").className = "pill err";
        $("pillFt").className = "pill err";
        $("pillBase").innerHTML = `<span class="dot"></span>Base GPU: 连接中断`;
        $("pillFt").innerHTML = `<span class="dot"></span>Q8_0 CPU: 连接中断`;
      }
    }
  }

  // Mode toggle
  for (const btn of [$("modeBare"), $("modeZh")]) {
    btn.addEventListener("click", () => {
      currentMode = btn.dataset.mode;
      $("modeBare").classList.toggle("active", currentMode === "bare");
      $("modeZh").classList.toggle("active", currentMode === "zh");
    });
  }

  $("btnClearHw").addEventListener("click", () => {
    $("hotwords").value = "";
    $("hotwords").focus();
  });

  // Resample Float32Array linearly (clean and dependency-free) to 16kHz
  function resampleLinear(input, inRate, outRate) {
    if (inRate === outRate) return input;
    const ratio = inRate / outRate;
    const outLen = Math.max(1, Math.round(input.length / ratio));
    const output = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const pos = i * ratio;
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const s0 = input[idx] || 0;
      const s1 = input[Math.min(idx + 1, input.length - 1)] || s0;
      output[i] = s0 + (s1 - s0) * frac;
    }
    return output;
  }

  function encodeWavPcm16(samples, sampleRate) {
    const numSamples = samples.length;
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    const writeStr = (off, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + numSamples * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);           // PCM chunk size
    view.setUint16(20, 1, true);            // PCM format
    view.setUint16(22, 1, true);            // mono
    view.setUint32(24, sampleRate, true);   // sample rate
    view.setUint32(28, sampleRate * 2, true); // byte rate
    view.setUint16(32, 2, true);            // block align
    view.setUint16(34, 16, true);           // bits per sample
    writeStr(36, "data");
    view.setUint32(40, numSamples * 2, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i++, offset += 2) {
      let s = samples[i];
      if (s > 1) s = 1;
      else if (s < -1) s = -1;
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  function mergeChunks(chunks) {
    let total = 0;
    for (const c of chunks) total += c.length;
    const out = new Float32Array(total);
    let pos = 0;
    for (const c of chunks) {
      out.set(c, pos);
      pos += c.length;
    }
    return out;
  }

  function stopMeterAndTimers() {
    if (timerId !== null) { clearInterval(timerId); timerId = null; }
    if (meterRafId !== null) { cancelAnimationFrame(meterRafId); meterRafId = null; }
    $("meterFill").style.width = "0%";
  }

  function releaseAudioGraph() {
    stopMeterAndTimers();
    if (processorNode) {
      try { processorNode.disconnect(); } catch (_) {}
      processorNode.onaudioprocess = null;
      processorNode = null;
    }
    if (analyserNode) {
      try { analyserNode.disconnect(); } catch (_) {}
      analyserNode = null;
    }
    if (sourceNode) {
      try { sourceNode.disconnect(); } catch (_) {}
      sourceNode = null;
    }
    if (mediaStream) {
      for (const t of mediaStream.getTracks()) {
        try { t.stop(); } catch (_) {}
      }
      mediaStream = null;
    }
    if (audioCtx) {
      try { audioCtx.close(); } catch (_) {}
      audioCtx = null;
    }
  }

  async function startRecording() {
    hideBanner();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showBanner("当前浏览器不支持 getUserMedia 麦克风接口，请使用 Chrome/Edge 访问 http://127.0.0.1:7865，或直接拖入 .wav 文件。", "err");
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: false,
          autoGainControl: false,
        }
      });
    } catch (err) {
      showBanner("无法访问麦克风：" + err.message, "err");
      return;
    }

    const AC = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AC();
    if (audioCtx.state === "suspended") {
      try { await audioCtx.resume(); } catch (_) {}
    }
    recordSampleRate = audioCtx.sampleRate;
    pcmChunks = [];

    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    analyserNode = audioCtx.createAnalyser();
    analyserNode.fftSize = 512;
    processorNode = audioCtx.createScriptProcessor(4096, 1, 1);

    processorNode.onaudioprocess = (ev) => {
      if (!isRecording) return;
      const ch = ev.inputBuffer.getChannelData(0);
      pcmChunks.push(new Float32Array(ch));
    };

    // Keep graph alive cleanly without echoing mic audio to speakers
    const silentGain = audioCtx.createGain();
    silentGain.gain.value = 0;

    sourceNode.connect(analyserNode);
    sourceNode.connect(processorNode);
    processorNode.connect(silentGain);
    silentGain.connect(audioCtx.destination);

    isRecording = true;
    recStartMs = performance.now();
    $("btnRec").textContent = "停止并对比";
    $("btnRec").classList.add("recording");
    $("recTimer").textContent = "00:00.0";
    setStatus(`正在录音（设备采样率 ${recordSampleRate}Hz，停止后将自动重采样至 16kHz PCM16）...`);

    timerId = setInterval(() => {
      $("recTimer").textContent = fmtTimer(performance.now() - recStartMs);
    }, 80);

    const freqData = new Uint8Array(analyserNode.fftSize);
    const drawMeter = () => {
      if (!isRecording || !analyserNode) return;
      analyserNode.getByteTimeDomainData(freqData);
      let sumSq = 0;
      for (let i = 0; i < freqData.length; i++) {
        const v = (freqData[i] - 128) / 128;
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / freqData.length);
      const pct = Math.min(100, Math.round(rms * 320));
      $("meterFill").style.width = pct + "%";
      meterRafId = requestAnimationFrame(drawMeter);
    };
    meterRafId = requestAnimationFrame(drawMeter);
  }

  async function stopRecordingAndSend() {
    if (!isRecording) return;
    isRecording = false;
    $("btnRec").textContent = "开始录音";
    $("btnRec").classList.remove("recording");

    const chunks = pcmChunks.slice();
    const sr = recordSampleRate;
    pcmChunks = [];
    releaseAudioGraph();

    const merged = mergeChunks(chunks);
    const resampled = resampleLinear(merged, sr, TARGET_SR);
    if (resampled.length < 1600) {
      showBanner("录音时间太短（不足 0.1 秒），请重新录制。", "err");
      setStatus("就绪");
      return;
    }
    const wavBlob = encodeWavPcm16(resampled, TARGET_SR);
    await sendTranscribe(wavBlob, null);
  }

  $("btnRec").addEventListener("click", () => {
    if (isClosed) return;
    if (isRecording) stopRecordingAndSend();
    else startRecording();
  });

  // File input + drag-and-drop
  async function handleWavFile(file) {
    if (!file || isClosed || isBusy) return;
    hideBanner();
    const buf = await file.arrayBuffer();
    const blob = new Blob([buf], { type: "audio/wav" });
    await sendTranscribe(blob, null);
  }

  $("wavFile").addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (file) handleWavFile(file);
    ev.target.value = "";
  });

  const dz = $("dropzone");
  dz.addEventListener("dragover", (ev) => {
    ev.preventDefault();
    dz.classList.add("drag");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (ev) => {
    ev.preventDefault();
    dz.classList.remove("drag");
    const file = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (file) handleWavFile(file);
  });

  $("btnRerun").addEventListener("click", () => {
    if (!lastFilename || isClosed || isBusy) return;
    sendTranscribe(null, lastFilename);
  });

  function renderResult(data) {
    lastFilename = data.filename;
    lastAudioUrl = data.audio_url;
    $("audioMeta").textContent = `${data.filename} · ${data.duration_s.toFixed(2)}s · 16kHz Mono PCM16`;
    const player = $("player");
    if (player.getAttribute("src") !== data.audio_url) {
      player.src = data.audio_url;
      player.load();
    }

    // Left: Base
    const b = data.base || {};
    if (b.ok) {
      const langStr = b.language || "(未标注)";
      const warnEn = data.mode === "bare" && /^english$/i.test(langStr.trim());
      $("baseLang").className = "badge " + (warnEn ? "warn" : "blue");
      $("baseLang").textContent = `语种: ${langStr}${warnEn ? " ⚠️" : ""}`;
      $("baseTime").textContent = `耗时: ${b.elapsed_ms} ms`;
      $("baseText").className = "transcript" + (b.text ? "" : " empty");
      $("baseText").textContent = b.text || "(空输出)";
    } else {
      $("baseLang").className = "badge err";
      $("baseLang").textContent = "语种: 失败";
      $("baseTime").textContent = `耗时: ${b.elapsed_ms || 0} ms`;
      $("baseText").className = "transcript empty";
      $("baseText").textContent = "Base 推理出错: " + (b.error || "未知错误");
    }

    // Right: FT Q8_0
    const f = data.ft || {};
    if (f.ok) {
      $("ftLang").className = "badge ok";
      $("ftLang").textContent = `语种: ${f.language || "—"}`;
      $("ftTime").textContent = `耗时: ${f.elapsed_ms} ms`;
      if (f.usage && typeof f.usage.total_tokens === "number") {
        $("ftUsage").style.display = "inline-flex";
        $("ftUsage").textContent = `tokens: ${f.usage.input_tokens || 0}→${f.usage.output_tokens || 0}`;
      } else {
        $("ftUsage").style.display = "none";
      }
      $("ftText").className = "transcript" + (f.text ? "" : " empty");
      $("ftText").textContent = f.text || "(空输出)";
    } else {
      $("ftLang").className = "badge err";
      $("ftLang").textContent = "语种: 失败";
      $("ftTime").textContent = `耗时: ${f.elapsed_ms || 0} ms`;
      $("ftUsage").style.display = "none";
      $("ftText").className = "transcript empty";
      $("ftText").textContent = "Q8_0 推理出错: " + (f.error || "未知错误");
    }

    // Append client-side history
    historyItems.unshift({
      time: new Date().toLocaleTimeString(),
      dur: data.duration_s.toFixed(2) + "s",
      mode: data.mode,
      hw: data.hotwords || "",
      baseLang: b.ok ? (b.language || "?") : "ERR",
      baseTxt: b.ok ? (b.text || "(空)") : (b.error || "ERR"),
      ftTxt: f.ok ? (f.text || "(空)") : (f.error || "ERR"),
      url: data.audio_url,
    });
    if (historyItems.length > 15) historyItems.pop();
    renderHistory();
  }

  function renderHistory() {
    const box = $("histList");
    if (!historyItems.length) {
      box.className = "hist-empty";
      box.textContent = "暂无记录";
      return;
    }
    box.className = "";
    box.innerHTML = "";
    for (const item of historyItems) {
      const row = document.createElement("div");
      row.className = "hist-item";

      const tag = document.createElement("div");
      tag.className = "hist-tag";
      tag.textContent = `${item.time}\n${item.dur} · ${item.mode}${item.hw ? " · hw" : ""}`;

      const colB = document.createElement("div");
      colB.className = "hist-txt";
      const lb = document.createElement("b");
      lb.textContent = `Base [${item.baseLang}]:`;
      colB.appendChild(lb);
      colB.appendChild(document.createTextNode(item.baseTxt));

      const colF = document.createElement("div");
      colF.className = "hist-txt";
      const lf = document.createElement("b");
      lf.textContent = "Q8_0:";
      colF.appendChild(lf);
      colF.appendChild(document.createTextNode(item.ftTxt));

      const playBtn = document.createElement("button");
      playBtn.className = "btn-sm";
      playBtn.type = "button";
      playBtn.textContent = "回放";
      playBtn.addEventListener("click", () => {
        const p = $("player");
        p.src = item.url;
        p.play().catch(() => {});
      });

      row.append(tag, colB, colF, playBtn);
      box.appendChild(row);
    }
  }

  async function sendTranscribe(wavBlob, reuseName) {
    hideBanner();
    setBusy(true);
    setStatus("正在并行推理：左栏 RTX 5060 Base BF16  ‖  右栏 CPU Q8_0 GGUF ...");
    const params = new URLSearchParams();
    params.set("mode", currentMode);
    const hw = $("hotwords").value.trim();
    if (hw) params.set("hotwords", hw);
    if (reuseName) params.set("reuse", reuseName);

    try {
      const opts = { method: "POST" };
      if (!reuseName && wavBlob) {
        opts.headers = { "Content-Type": "audio/wav" };
        opts.body = wavBlob;
      }
      const r = await fetch("/api/transcribe?" + params.toString(), opts);
      const data = await r.json();
      if (!r.ok || !data.ok) {
        throw new Error(data.error || ("HTTP " + r.status));
      }
      renderResult(data);
      setStatus(`对比完成（模式: ${data.mode}${data.hotwords ? "，热词: " + data.hotwords : "，裸跑"}）`);
      refreshHealth();
    } catch (err) {
      showBanner("转写失败：" + err.message, "err");
      setStatus("失败，请重试");
    } finally {
      setBusy(false);
    }
  }

  function wireCopy(btnId, textId) {
    $(btnId).addEventListener("click", async () => {
      const txt = $(textId).textContent || "";
      if (!txt || $(textId).classList.contains("empty")) return;
      try {
        await navigator.clipboard.writeText(txt);
        const orig = $(btnId).textContent;
        $(btnId).textContent = "已复制";
        setTimeout(() => { $(btnId).textContent = orig; }, 1200);
      } catch (_) {}
    });
  }
  wireCopy("copyBase", "baseText");
  wireCopy("copyFt", "ftText");

  $("btnShutdown").addEventListener("click", async () => {
    if (isClosed) return;
    if (!window.confirm("确认关闭本地试音服务，并终止 llama-server 释放显存与内存？")) return;
    if (isRecording) {
      isRecording = false;
      releaseAudioGraph();
    }
    $("btnShutdown").disabled = true;
    try {
      await fetch("/api/shutdown", { method: "POST" });
    } catch (_) {}
    isClosed = true;
    setBusy(true);
    $("btnRec").disabled = true;
    $("pillBase").className = "pill";
    $("pillBase").innerHTML = `<span class="dot"></span>Base GPU: 已释放`;
    $("pillFt").className = "pill";
    $("pillFt").innerHTML = `<span class="dot"></span>Q8_0 CPU: 已关闭`;
    setStatus("服务已关闭");
    showBanner("服务已关闭，显存/内存已释放。您可以安全关闭此浏览器标签页。", "done");
  });

  refreshHealth();
  setInterval(refreshHealth, 15000);
})();
</script>
</body>
</html>
"""


def make_handler(manager: BackendManager, trigger_shutdown):
    class VoiceABHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            # Keep terminal output quiet and readable
            return

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: dict) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, data, "application/json; charset=utf-8")

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/":
                self._send_bytes(HTTPStatus.OK, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/status":
                self._send_json(HTTPStatus.OK, manager.status())
                return

            if path.startswith("/api/audio/"):
                fname = urllib.parse.unquote(path[len("/api/audio/"):])
                if not _is_safe_wav_name(fname):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "非法文件名"})
                    return
                wav_path = (TMP_AUDIO_DIR / fname).resolve()
                if wav_path.parent != TMP_AUDIO_DIR.resolve() or not wav_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "文件不存在"})
                    return
                self._send_bytes(HTTPStatus.OK, wav_path.read_bytes(), "audio/wav")
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/api/shutdown":
                self._send_json(HTTPStatus.OK, {"ok": True, "message": "shutting down"})
                trigger_shutdown()
                return

            if path == "/api/transcribe":
                mode = (qs.get("mode", ["bare"])[0] or "bare").strip().lower()
                if mode not in ("bare", "zh"):
                    mode = "bare"
                hotwords = (qs.get("hotwords", [""])[0] or "").strip()
                reuse = (qs.get("reuse", [""])[0] or "").strip()

                try:
                    if reuse:
                        wav_f32, canonical_bytes, filename, duration_s = load_saved_wav(reuse)
                    else:
                        length_hdr = self.headers.get("Content-Length")
                        if not length_hdr:
                            raise ValueError("缺少 Content-Length")
                        length = int(length_hdr)
                        if length <= 0 or length > MAX_UPLOAD_BYTES:
                            raise ValueError(f"上传体积异常: {length} bytes")
                        raw_bytes = self.rfile.read(length)
                        wav_f32, canonical_bytes, filename, duration_s = normalize_wav_to_16k_mono(raw_bytes)
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                    return
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": f"音频处理失败: {exc}"})
                    return

                pair = manager.transcribe_both(wav_f32, canonical_bytes, filename, mode, hotwords)
                _log(
                    f"[{filename} {duration_s:.2f}s mode={mode}"
                    + (f" hw={hotwords!r}" if hotwords else "")
                    + f"] Base({pair['base'].get('language', '?')},{pair['base'].get('elapsed_ms')}ms) | "
                    + f"Q8_0({pair['ft'].get('elapsed_ms')}ms)"
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "filename": filename,
                        "audio_url": f"/api/audio/{urllib.parse.quote(filename)}",
                        "duration_s": duration_s,
                        "mode": mode,
                        "hotwords": hotwords,
                        "base": pair["base"],
                        "ft": pair["ft"],
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "Not found"})

    return VoiceABHandler


def main() -> int:
    manager = BackendManager()
    shutdown_started = threading.Event()
    httpd_ref: list[ThreadingHTTPServer] = []

    def _cleanup_and_exit() -> None:
        manager.cleanup()

    atexit.register(_cleanup_and_exit)

    def trigger_shutdown() -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()

        def _worker() -> None:
            time.sleep(0.25)
            _log("Shutdown requested via /api/shutdown.")
            if httpd_ref:
                try:
                    httpd_ref[0].shutdown()
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def _on_signal(signum, _frame) -> None:
        _log(f"Received signal {signum}, shutting down cleanly ...")
        trigger_shutdown()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _on_signal)
        except Exception:
            pass

    manager.start()

    handler_cls = make_handler(manager, trigger_shutdown)
    httpd = ThreadingHTTPServer((WEB_HOST, WEB_PORT), handler_cls)
    httpd.daemon_threads = True
    httpd_ref.append(httpd)

    _log(f"READY: http://{WEB_HOST}:{WEB_PORT}")
    try:
        httpd.serve_forever(poll_interval=0.3)
    finally:
        httpd.server_close()
        manager.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
