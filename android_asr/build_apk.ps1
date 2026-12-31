param(
    [switch]$SkipNativeBuild,
    [switch]$SkipCleanCheck,
    [switch]$Offline,
    [string]$JavaHome = $env:JAVA_HOME,
    [string]$AndroidHome = $(if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { $env:ANDROID_SDK_ROOT }),
    [string]$AndroidNdkHome = $env:ANDROID_NDK_HOME
)

$ErrorActionPreference = 'Stop'

$AndroidDir = $PSScriptRoot
$RepoRoot = (Resolve-Path (Join-Path $AndroidDir '..')).Path
$BuildRoot = Join-Path $RepoRoot '.work\android_build'
$NativeBuildDir = Join-Path $BuildRoot 'native-arm64'
$JniLibsDir = Join-Path $BuildRoot 'jniLibs\arm64-v8a'
$TmpDir = Join-Path $BuildRoot 'tmp'
$GradleHome = Join-Path $BuildRoot 'gradle-home'
$AndroidUserHome = Join-Path $BuildRoot 'android-home'
$ExportsDir = Join-Path $RepoRoot '.work\exports'

New-Item -ItemType Directory -Force -Path $NativeBuildDir, $JniLibsDir, $TmpDir, $GradleHome, $AndroidUserHome, $ExportsDir | Out-Null

# Strict zero-C-drive-write lock (resolve SDK/JDK from parameters or environment variables)
if (-not $JavaHome) { throw 'JAVA_HOME is not set. Pass -JavaHome or set $env:JAVA_HOME.' }
if (-not $AndroidHome) { throw 'ANDROID_HOME / ANDROID_SDK_ROOT is not set. Pass -AndroidHome or set the environment variable.' }
if (-not $AndroidNdkHome) {
    $ndkRoot = Join-Path $AndroidHome 'ndk'
    if (Test-Path -LiteralPath $ndkRoot) {
        $latestNdk = Get-ChildItem -LiteralPath $ndkRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($latestNdk) { $AndroidNdkHome = $latestNdk.FullName }
    }
}
if (-not $SkipNativeBuild -and -not $AndroidNdkHome) { throw 'ANDROID_NDK_HOME is not set and no NDK was found under ANDROID_HOME\ndk.' }

$env:JAVA_HOME = $JavaHome
$env:ANDROID_HOME = $AndroidHome
$env:ANDROID_SDK_ROOT = $AndroidHome
if ($AndroidNdkHome) { $env:ANDROID_NDK_HOME = $AndroidNdkHome }
$env:GRADLE_USER_HOME = $GradleHome
$env:ANDROID_USER_HOME = $AndroidUserHome
Remove-Item Env:\ANDROID_PREFS_ROOT -ErrorAction SilentlyContinue
$env:TMP = $TmpDir
$env:TEMP = $TmpDir
$env:TMPDIR = $TmpDir
$env:JAVA_TOOL_OPTIONS = "-Djava.io.tmpdir=`"$TmpDir`""

if (-not $SkipNativeBuild) {
    $cmake = Join-Path $env:ANDROID_HOME 'cmake\3.22.1\bin\cmake.exe'
    $ninja = Join-Path $env:ANDROID_HOME 'cmake\3.22.1\bin\ninja.exe'
    $strip = Join-Path $env:ANDROID_NDK_HOME 'toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe'

    & $cmake `
        -S (Join-Path $AndroidDir 'app\src\main\cpp') `
        -B $NativeBuildDir `
        -G Ninja `
        -DCMAKE_MAKE_PROGRAM=$ninja `
        -DCMAKE_TOOLCHAIN_FILE=(Join-Path $env:ANDROID_NDK_HOME 'build\cmake\android.toolchain.cmake') `
        -DANDROID_ABI=arm64-v8a `
        -DANDROID_PLATFORM=android-26 `
        -DANDROID_STL=c++_static `
        -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON `
        -DCMAKE_BUILD_TYPE=Release `
        -DLLAMA_CPP_DIR=(Join-Path $RepoRoot '.work\tools\llama.cpp')
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

    & $cmake --build $NativeBuildDir --target qwen3asr_jni qwen3asr_cli_arm64 --parallel 12
    if ($LASTEXITCODE -ne 0) { throw "Native build failed ($LASTEXITCODE)" }

    & $strip --strip-unneeded -o (Join-Path $JniLibsDir 'libqwen3asr_jni.so') (Join-Path $NativeBuildDir 'libqwen3asr_jni.so')
    if ($LASTEXITCODE -ne 0) { throw "Strip failed ($LASTEXITCODE)" }
}

Push-Location $AndroidDir
try {
    $gradleArgs = @(':app:testDebugUnitTest', ':app:assembleRelease', '--no-daemon')
    if ($Offline) { $gradleArgs += '--offline' }
    & (Join-Path $AndroidDir 'gradlew.bat') @gradleArgs
    if ($LASTEXITCODE -ne 0) { throw "Gradle build failed ($LASTEXITCODE)" }
} finally {
    Pop-Location
}

$apkSrc = Join-Path $AndroidDir 'app\build\outputs\apk\release\app-release.apk'
$apkDst = Join-Path $ExportsDir 'qwen3-asr-arm64.apk'
Copy-Item -LiteralPath $apkSrc -Destination $apkDst -Force

$hash = (Get-FileHash -LiteralPath $apkDst -Algorithm SHA256).Hash.ToLower()
$size = (Get-Item -LiteralPath $apkDst).Length
Write-Host "[OK] APK exported: $apkDst ($size bytes, $([math]::Round($size/1MB, 2)) MB)"
Write-Host "[OK] SHA-256: $hash"

if (-not $SkipCleanCheck) {
    Write-Host "[CHECK] USERPROFILE\.gradle exists: $(Test-Path (Join-Path $env:USERPROFILE '.gradle'))"
    Write-Host "[CHECK] USERPROFILE\.m2 exists: $(Test-Path (Join-Path $env:USERPROFILE '.m2'))"
}
