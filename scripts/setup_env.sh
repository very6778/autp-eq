#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY_BIN="${PY_BIN:-python3.11}"
if ! command -v "$PY_BIN" >/dev/null 2>&1; then
  PY_BIN="python3"
fi

echo "[setup] using python: $PY_BIN"

if [ ! -d ".venv" ]; then
  "$PY_BIN" -m venv .venv
fi

source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

chmod +x scripts/mps_env.sh

python scripts/check_mps.py

cat <<'EOF'

[setup] done.

Recommended shell env for MPS stability on 16 GB unified memory:
  source scripts/mps_env.sh

Next:
  python scripts/download_datasets.py --all
EOF
