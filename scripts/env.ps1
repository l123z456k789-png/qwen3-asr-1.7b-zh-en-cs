# Strict zero-C-drive-write environment lock for qwen3-asr-cs Phase 0
$ErrorActionPreference = "Stop"

$ProjectRoot = if ($env:QWEN3_ASR_CS_ROOT) { $env:QWEN3_ASR_CS_ROOT } else { (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
$WorkRoot = "$ProjectRoot\.work"

$env:HF_HOME = "$WorkRoot\cache\hf"
$env:HF_HUB_CACHE = "$WorkRoot\cache\hf\hub"
$env:HF_DATASETS_CACHE = "$WorkRoot\cache\hf_datasets"
$env:HF_XET_CACHE = "$WorkRoot\cache\hf_xet"
$env:HF_ENDPOINT = "https://hf-mirror.com"

$env:MODELSCOPE_HOME = "$WorkRoot\cache\modelscope"
$env:MODELSCOPE_CACHE = "$WorkRoot\cache\modelscope\cache"
$env:MODELSCOPE_CREDENTIALS_PATH = "$WorkRoot\cache\modelscope\credentials"

$env:UV_CACHE_DIR = "$WorkRoot\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$WorkRoot\cache\uv_python"
$env:PIP_CACHE_DIR = "$WorkRoot\cache\pip"
$env:XDG_CACHE_HOME = "$WorkRoot\cache\xdg"
$env:TORCH_HOME = "$WorkRoot\cache\torch"
$env:TRITON_CACHE_DIR = "$WorkRoot\cache\triton"
$env:NUMBA_CACHE_DIR = "$WorkRoot\cache\numba"
$env:MPLCONFIGDIR = "$WorkRoot\cache\mpl"
$env:TMP = "$WorkRoot\tmp"
$env:TEMP = "$WorkRoot\tmp"
$env:TMPDIR = "$WorkRoot\tmp"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$dirs = @(
    $env:HF_HOME, $env:HF_HUB_CACHE, $env:HF_DATASETS_CACHE, $env:HF_XET_CACHE,
    $env:MODELSCOPE_HOME, $env:MODELSCOPE_CACHE,
    $env:UV_CACHE_DIR, $env:UV_PYTHON_INSTALL_DIR, $env:PIP_CACHE_DIR,
    $env:XDG_CACHE_HOME, $env:TORCH_HOME, $env:TRITON_CACHE_DIR,
    $env:NUMBA_CACHE_DIR, $env:MPLCONFIGDIR, $env:TMP
)
foreach ($d in $dirs) {
    if (-not (Test-Path -LiteralPath $d)) {
        New-Item -ItemType Directory -Force -Path $d | Out-Null
    }
}
