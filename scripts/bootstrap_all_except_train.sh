#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate
source scripts/mps_env.sh

RAW_DIR="data/raw"
ARCHIVE_DIR="$RAW_DIR/archives"
mkdir -p "$RAW_DIR" "$ARCHIVE_DIR"

download_if_missing() {
  local target_dir="$1"
  local archive_path="$2"
  local url="$3"
  local extract_cmd="$4"

  if [ -d "$target_dir" ]; then
    echo "[skip] dataset exists: $target_dir"
    return
  fi

  echo "[download] $url"
  curl -L -o "$archive_path" "$url"
  echo "[extract] $archive_path -> $RAW_DIR"
  eval "$extract_cmd"
  rm -f "$archive_path"
  echo "[cleanup] removed $archive_path"
}

# VCTK
download_if_missing \
  "$RAW_DIR/VCTK-Corpus-0.92" \
  "$ARCHIVE_DIR/VCTK-Corpus-0.92.zip" \
  "https://datashare.is.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip" \
  "unzip -q \"$ARCHIVE_DIR/VCTK-Corpus-0.92.zip\" -d \"$RAW_DIR\""

# MUSAN
download_if_missing \
  "$RAW_DIR/musan" \
  "$ARCHIVE_DIR/musan.tar.gz" \
  "https://www.openslr.org/resources/17/musan.tar.gz" \
  "tar -xzf \"$ARCHIVE_DIR/musan.tar.gz\" -C \"$RAW_DIR\""

# RIRS_NOISES
download_if_missing \
  "$RAW_DIR/RIRS_NOISES" \
  "$ARCHIVE_DIR/rirs_noises.zip" \
  "https://www.openslr.org/resources/28/rirs_noises.zip" \
  "unzip -q \"$ARCHIVE_DIR/rirs_noises.zip\" -d \"$RAW_DIR\""

echo "[next] run data prep (train hariç tamamı)..."
./scripts/prepare_all_except_train.sh

