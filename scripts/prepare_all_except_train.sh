#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate
source scripts/mps_env.sh

LOW_STORAGE_MODE="${LOW_STORAGE_MODE:-1}"
AGGRESSIVE_RAW_CLEANUP="${AGGRESSIVE_RAW_CLEANUP:-0}"

echo "[1/6] Link local datasets if available..."
python scripts/link_local_datasets.py

echo "[2/6] Validate required local dataset paths..."
REQ_VCTK="data/raw/VCTK-Corpus-0.92"
REQ_MUSAN="data/raw/musan"
REQ_RIRS="data/raw/RIRS_NOISES"
MISSING=0
for p in "$REQ_VCTK" "$REQ_MUSAN" "$REQ_RIRS"; do
  if [ ! -d "$p" ]; then
    echo "[error] missing dataset path: $p"
    MISSING=1
  fi
done

if [ "$MISSING" -ne 0 ]; then
  cat <<'EOF'

Missing local datasets. This script will not auto-download.

Provide local paths (or symlink/copy) for:
  data/raw/VCTK-Corpus-0.92
  data/raw/musan
  data/raw/RIRS_NOISES

Options:
1) Retry local link scan with custom roots:
   python scripts/link_local_datasets.py --search-roots "/path1,/path2"
2) Explicitly download datasets (manual choice):
   python scripts/download_datasets.py --all

Then rerun:
  ./scripts/prepare_all_except_train.sh
EOF
  exit 1
fi

echo "[3/6] Build clean manifest..."
python scripts/build_manifest_from_vctk.py \
  --target-train-hours 8 \
  --target-val-hours 1 \
  --target-test-hours 1

echo "[4/6] Generate synthetic paired data..."
python scripts/generate_synthetic_pairs.py

echo "[5/6] Prepare labels/features..."
python src/prepare_labels.py --paired-manifest data/paired_manifest.csv

echo "[6/6] Final readiness check..."
python scripts/check_data_ready.py

if [ "$LOW_STORAGE_MODE" = "1" ]; then
  echo "[cleanup] low-storage mode enabled"
  if [ "$AGGRESSIVE_RAW_CLEANUP" = "1" ]; then
    ./scripts/cleanup_temp_data.sh --aggressive-raw
  else
    ./scripts/cleanup_temp_data.sh
  fi
fi

cat <<'EOF'

[ready] All materials are prepared.
Only training step remains:
  python src/train.py --train-jsonl data/labels/train.jsonl --val-jsonl data/labels/val.jsonl
EOF
