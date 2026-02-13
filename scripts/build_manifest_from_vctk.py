#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import soundfile as sf


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vctk-root", default="data/raw/VCTK-Corpus-0.92")
    ap.add_argument("--out-manifest", default="data/clean_manifest.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-train-hours", type=float, default=8.0)
    ap.add_argument("--target-val-hours", type=float, default=1.0)
    ap.add_argument("--target-test-hours", type=float, default=1.0)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    return ap.parse_args()


def find_audio_files(vctk_root: Path) -> list[Path]:
    candidates = [
        vctk_root / "wav48_silence_trimmed",
        vctk_root / "wav48",
    ]
    files: list[Path] = []
    for c in candidates:
        if c.exists():
            files.extend(sorted(c.rglob("*.flac")))
            files.extend(sorted(c.rglob("*.wav")))
    return sorted(set(files))


def speaker_from_path(p: Path) -> str:
    return p.parent.name


def duration_seconds(path: Path) -> float:
    info = sf.info(str(path))
    return float(info.frames) / float(info.samplerate)


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    vctk_root = Path(args.vctk_root)
    out_manifest = Path(args.out_manifest)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    files = find_audio_files(vctk_root)
    if not files:
        raise FileNotFoundError(f"No VCTK audio files found under {vctk_root}")

    by_speaker: dict[str, list[Path]] = defaultdict(list)
    for f in files:
        by_speaker[speaker_from_path(f)].append(f)

    speakers = sorted(by_speaker.keys())
    rng.shuffle(speakers)
    n = len(speakers)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    split_speakers = {
        "train": set(speakers[:n_train]),
        "val": set(speakers[n_train : n_train + n_val]),
        "test": set(speakers[n_train + n_val :]),
    }

    target_seconds = {
        "train": args.target_train_hours * 3600.0,
        "val": args.target_val_hours * 3600.0,
        "test": args.target_test_hours * 3600.0,
    }
    used_seconds = {"train": 0.0, "val": 0.0, "test": 0.0}

    rows: list[dict[str, str]] = []
    idx = 0
    for split in ("train", "val", "test"):
        for speaker in sorted(split_speakers[split]):
            for path in by_speaker[speaker]:
                if used_seconds[split] >= target_seconds[split]:
                    break
                dur = duration_seconds(path)
                utt_id = f"{speaker}_{path.stem}_{idx:07d}"
                idx += 1
                rows.append(
                    {
                        "id": utt_id,
                        "speaker_id": speaker,
                        "split": split,
                        "clean_wav": str(path.resolve()),
                        "duration_sec": f"{dur:.6f}",
                    }
                )
                used_seconds[split] += dur

    with out_manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "speaker_id", "split", "clean_wav", "duration_sec"])
        w.writeheader()
        w.writerows(rows)

    print(f"[ok] wrote: {out_manifest}")
    for split in ("train", "val", "test"):
        print(f"[{split}] seconds={used_seconds[split]:.1f} hours={used_seconds[split]/3600.0:.2f}")
    print("\n[next] create synthetic paired data:")
    print("python scripts/generate_synthetic_pairs.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
