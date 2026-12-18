param(
    [string]$RepoDir = "",
    [string]$DataDir = ""
)

$ErrorActionPreference = "Stop"
$SkillRoot = Split-Path -Parent $PSScriptRoot
if (-not $RepoDir) { $RepoDir = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $SkillRoot)) }
if (-not $DataDir) { $DataDir = Join-Path $RepoDir "data" }
[System.IO.File]::WriteAllText((Join-Path $HOME ".myclipper_home"), $RepoDir)

$VenvDir = Join-Path $RepoDir ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "[MyClipper] Creating Python virtual environment (reusing system packages) at $VenvDir..."
    python -m venv --system-site-packages $VenvDir
}

Write-Host "[MyClipper] Installing dependencies (requirements + OpenCV 4.x + Playwright + pysubs2)..."
& $VenvPy -m pip install -q -r (Join-Path $RepoDir "requirements.txt")
& $VenvPy -m pip install -q "opencv-python-headless<5" playwright pysubs2 faster-whisper yt-dlp onnxruntime
& $VenvPy -m playwright install chromium
& $VenvPy -m pip install -q --no-deps -e $RepoDir

Write-Host "[MyClipper] Installing bundled neon_glow_caps template -> $DataDir\templates\neon_glow_caps"
$SrcTmpl = Join-Path $SkillRoot "assets\neon_glow_caps"
$DstParent = Join-Path $DataDir "templates"
New-Item -ItemType Directory -Force -Path $DstParent | Out-Null
Copy-Item -Path $SrcTmpl -Destination $DstParent -Recurse -Force
$SharedSrc = Join-Path $RepoDir "templates-catalog\_shared"
if (Test-Path $SharedSrc) {
    Copy-Item -Path $SharedSrc -Destination $DstParent -Recurse -Force
}

Write-Host "[MyClipper] Verifying neon_glow_caps template & running doctor..."
Push-Location $RepoDir
try {
    & $VenvPy scripts\template_factory.py verify (Join-Path $DstParent "neon_glow_caps")
} finally {
    Pop-Location
}
& $VenvPy (Join-Path $PSScriptRoot "myclipper_cli.py") --repo $RepoDir --data-dir $DataDir doctor
