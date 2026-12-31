@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "MODE=%~1"
if "%MODE%"=="" set "MODE=q4"

set "SCRIPT_DIR=%~dp0"
set "MODEL_DIR=%SCRIPT_DIR%..\.work\exports\gguf_final"
if not "%~2"=="" set "MODEL_DIR=%~2"
set "REMOTE_DIR=/sdcard/Android/data/com.local.qwen3asr/files/model"

set "Q4_FILE=qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf"
set "Q8_FILE=qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf"
set "MMPROJ_FILE=mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf"

set "ADB_CMD="
where adb >nul 2>nul
if not errorlevel 1 set "ADB_CMD=adb"
if not defined ADB_CMD if defined ANDROID_HOME if exist "%ANDROID_HOME%\platform-tools\adb.exe" set "ADB_CMD=%ANDROID_HOME%\platform-tools\adb.exe"
if not defined ADB_CMD if defined ANDROID_SDK_ROOT if exist "%ANDROID_SDK_ROOT%\platform-tools\adb.exe" set "ADB_CMD=%ANDROID_SDK_ROOT%\platform-tools\adb.exe"
if not defined ADB_CMD (
    echo [ERROR] adb not found in PATH, ANDROID_HOME, or ANDROID_SDK_ROOT.
    exit /b 1
)

echo [INFO] Using adb: %ADB_CMD%
echo [INFO] Mode: %MODE%
echo [INFO] Model dir: %MODEL_DIR%

if /I "%MODE%"=="q4" (
    set "FILE_LIST=%Q4_FILE% %MMPROJ_FILE%"
) else if /I "%MODE%"=="q8" (
    set "FILE_LIST=%Q8_FILE% %MMPROJ_FILE%"
) else if /I "%MODE%"=="all" (
    set "FILE_LIST=%Q4_FILE% %Q8_FILE% %MMPROJ_FILE%"
) else (
    echo [ERROR] Invalid mode "%MODE%". Use: q4, q8, or all.
    exit /b 1
)

if not defined ANDROID_SERIAL (
    set "DEV_COUNT=0"
    set "LAST_SERIAL="
    for /f "skip=1 tokens=1,2" %%A in ('"%ADB_CMD%" devices') do (
        if "%%B"=="device" (
            set /a DEV_COUNT+=1
            set "LAST_SERIAL=%%A"
        )
    )
    if !DEV_COUNT! EQU 0 (
        echo [ERROR] No online ADB device found. Connect phone and enable USB debugging.
        exit /b 2
    )
    if !DEV_COUNT! GTR 1 (
        echo [ERROR] Multiple ADB devices online ^(!DEV_COUNT!^). Set ANDROID_SERIAL before running.
        exit /b 2
    )
    set "ANDROID_SERIAL=!LAST_SERIAL!"
)

set "ADB_EXEC="%ADB_CMD%" -s %ANDROID_SERIAL%"
echo [INFO] Target device: %ANDROID_SERIAL%

set "DEV_ABI="
for /f "usebackq tokens=1" %%I in (`^""%ADB_CMD%" -s %ANDROID_SERIAL% shell getprop ro.product.cpu.abi^"`) do set "DEV_ABI=%%I"
echo [INFO] Device ABI: %DEV_ABI%
if /I not "%DEV_ABI%"=="arm64-v8a" (
    echo [ERROR] Unsupported device ABI "%DEV_ABI%". Expected arm64-v8a.
    exit /b 3
)

%ADB_EXEC% shell mkdir -p "%REMOTE_DIR%"
if errorlevel 1 (
    echo [ERROR] Failed to create remote directory: %REMOTE_DIR%
    exit /b 4
)

for %%F in (%FILE_LIST%) do (
    set "LOCAL_PATH=%MODEL_DIR%\%%F"
    if not exist "!LOCAL_PATH!" (
        echo [ERROR] Missing local model file: !LOCAL_PATH!
        exit /b 5
    )
    for %%S in ("!LOCAL_PATH!") do set "LOCAL_SIZE=%%~zS"
    set "EXISTING_SIZE="
    for /f "usebackq tokens=1" %%R in (`^""%ADB_CMD%" -s %ANDROID_SERIAL% shell stat -c %%s "%REMOTE_DIR%/%%F" 2^>nul^"`) do set "EXISTING_SIZE=%%R"
    if "!EXISTING_SIZE!"=="!LOCAL_SIZE!" (
        echo [SKIP] %%F already matches ^(!LOCAL_SIZE! bytes^)
    ) else (
        echo [INFO] Pushing %%F ^(!LOCAL_SIZE! bytes^)...
        "%ADB_CMD%" -s %ANDROID_SERIAL% push "!LOCAL_PATH!" "%REMOTE_DIR%/%%F"
        if errorlevel 1 (
            echo [ERROR] adb push failed for %%F
            exit /b 6
        )
    )
    set "REMOTE_SIZE="
    for /f "usebackq tokens=1" %%R in (`^""%ADB_CMD%" -s %ANDROID_SERIAL% shell stat -c %%s "%REMOTE_DIR%/%%F"^"`) do set "REMOTE_SIZE=%%R"
    echo [INFO] Verify %%F: local=!LOCAL_SIZE! remote=!REMOTE_SIZE!
    if not "!LOCAL_SIZE!"=="!REMOTE_SIZE!" (
        echo [ERROR] Size mismatch for %%F: local=!LOCAL_SIZE! remote=!REMOTE_SIZE!
        exit /b 7
    )
)

echo [OK] All model files pushed and byte-verified in %REMOTE_DIR%.
exit /b 0
