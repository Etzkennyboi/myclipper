#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_DIR="${MYCLIPPER_REPO:-$(cd "$SKILL_ROOT/../../.." && pwd)}"
DATA_DIR="${MYCLIPPER_DATA_DIR:-$REPO_DIR/data}"
echo "$REPO_DIR" > "$HOME/.myclipper_home"
VENV_DIR="$REPO_DIR/.venv"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[MyClipper] Creating Python virtual environment (reusing system packages) at $VENV_DIR..."
  python3 -m venv --system-site-packages "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"
echo "[MyClipper] Installing dependencies (requirements + OpenCV 4.x + Playwright + pysubs2)..."
"$PY" -m pip install -q -r "$REPO_DIR/requirements.txt"
"$PY" -m pip install -q "opencv-python-headless<5" playwright pysubs2 faster-whisper yt-dlp onnxruntime
"$PY" -m playwright install chromium
"$PY" -m pip install -q --no-deps -e "$REPO_DIR"

echo "[MyClipper] Installing bundled neon_glow_caps template -> $DATA_DIR/templates/neon_glow_caps"
mkdir -p "$DATA_DIR/templates"
cp -R "$SKILL_ROOT/assets/neon_glow_caps" "$DATA_DIR/templates/"
if [ -d "$REPO_DIR/templates-catalog/_shared" ]; then
  cp -R "$REPO_DIR/templates-catalog/_shared" "$DATA_DIR/templates/"
fi

echo "[MyClipper] Verifying neon_glow_caps template & running doctor..."
(cd "$REPO_DIR" && "$PY" scripts/template_factory.py verify "$DATA_DIR/templates/neon_glow_caps")
"$PY" "$SCRIPT_DIR/myclipper_cli.py" --repo "$REPO_DIR" --data-dir "$DATA_DIR" doctor
