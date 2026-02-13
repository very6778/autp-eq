#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

AGGRESSIVE="${1:-}"

echo "[cleanup] removing temporary generated audio..."
rm -rf data/processed/degraded

echo "[cleanup] removing archive leftovers..."
rm -rf data/raw/archives

if [ "$AGGRESSIVE" = "--aggressive-raw" ]; then
  echo "[cleanup] aggressive mode: removing raw source datasets..."
  rm -rf data/raw/VCTK-Corpus-0.92 data/raw/musan data/raw/RIRS_NOISES
fi

echo "[cleanup] done."
echo "[kept] data/labels, data/processed/features, data/processed/target_curves, checkpoints"
