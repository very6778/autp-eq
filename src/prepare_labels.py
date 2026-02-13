#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from audio_utils import (
    compute_ltas_db,
    fit_band_gains_from_curve,
    interp_log_freq,
    load_mono,
    smooth_one_third_octave,
)


def parse_band_centers(text: str) -> np.ndarray:
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("band-centers cannot be empty")
    return np.array(vals, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paired-manifest", default="data/paired_manifest.csv")
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--n-fft", type=int, default=1024)
    ap.add_argument("--hop-length", type=int, default=256)
    ap.add_argument("--vad-top-db", type=int, default=35)
    ap.add_argument("--feature-bins", type=int, default=256)
    ap.add_argument("--feature-min-hz", type=float, default=60.0)
    ap.add_argument("--feature-max-hz", type=float, default=10000.0)
    ap.add_argument("--band-centers", default="80,160,315,630,1250,2500,4000,6300,8000,10000")
    ap.add_argument("--sigma-oct", type=float, default=1.0 / 6.0)
    ap.add_argument("--gain-min-db", type=float, default=-6.0)
    ap.add_argument("--gain-max-db", type=float, default=6.0)
    ap.add_argument("--feature-dir", default="data/processed/features")
    ap.add_argument("--curve-dir", default="data/processed/target_curves")
    ap.add_argument("--label-dir", default="data/labels")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    band_centers = parse_band_centers(args.band_centers)
    paired_manifest = Path(args.paired_manifest)
    feature_dir = Path(args.feature_dir)
    curve_dir = Path(args.curve_dir)
    label_dir = Path(args.label_dir)
    feature_dir.mkdir(parents=True, exist_ok=True)
    curve_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    with paired_manifest.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows in {paired_manifest}")

    by_split: dict[str, list[dict[str, object]]] = defaultdict(list)
    stats = {"n_total": 0, "n_failed": 0}

    for row in tqdm(rows, desc="prepare_labels"):
        utt_id = row["id"]
        split = row["split"]
        speaker_id = row["speaker_id"]
        input_wav = row["input_wav"]
        target_wav = row["target_wav"]

        try:
            x = load_mono(input_wav, sr=args.sample_rate)
            y = load_mono(target_wav, sr=args.sample_rate)
            freqs_x, ltas_x = compute_ltas_db(
                x,
                sr=args.sample_rate,
                n_fft=args.n_fft,
                hop_length=args.hop_length,
                vad_top_db=args.vad_top_db,
            )
            freqs_y, ltas_y = compute_ltas_db(
                y,
                sr=args.sample_rate,
                n_fft=args.n_fft,
                hop_length=args.hop_length,
                vad_top_db=args.vad_top_db,
            )
            if len(freqs_x) != len(freqs_y):
                raise RuntimeError("mismatched frequency axis")

            sm_x = smooth_one_third_octave(ltas_x, freqs_x)
            sm_y = smooth_one_third_octave(ltas_y, freqs_y)
            diff = sm_y - sm_x

            freq_grid, x_feat = interp_log_freq(
                sm_x,
                freqs_x,
                out_bins=args.feature_bins,
                f_min=args.feature_min_hz,
                f_max=args.feature_max_hz,
            )
            _, diff_curve = interp_log_freq(
                diff,
                freqs_x,
                out_bins=args.feature_bins,
                f_min=args.feature_min_hz,
                f_max=args.feature_max_hz,
            )

            gains = fit_band_gains_from_curve(
                diff_curve,
                freq_grid_hz=freq_grid,
                band_centers_hz=band_centers,
                sigma_oct=args.sigma_oct,
                gain_min_db=args.gain_min_db,
                gain_max_db=args.gain_max_db,
            )

            feat_path = feature_dir / f"{utt_id}.npy"
            curve_path = curve_dir / f"{utt_id}.npy"
            np.save(feat_path, x_feat.astype(np.float32))
            np.save(curve_path, diff_curve.astype(np.float32))

            by_split[split].append(
                {
                    "id": utt_id,
                    "split": split,
                    "speaker_id": speaker_id,
                    "x_feat": str(feat_path.resolve()),
                    "target_curve": str(curve_path.resolve()),
                    "eq_gain_db": gains.tolist(),
                }
            )
            stats["n_total"] += 1
        except Exception as exc:
            stats["n_failed"] += 1
            print(f"[warn] failed id={utt_id}: {exc}")

    for split, entries in by_split.items():
        out = label_dir / f"{split}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=True) + "\n")
        print(f"[ok] wrote {out} n={len(entries)}")

    stats["splits"] = {k: len(v) for k, v in by_split.items()}
    with (label_dir / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[ok] stats: {stats}")
    print("\n[next] run readiness check:")
    print("python scripts/check_data_ready.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
