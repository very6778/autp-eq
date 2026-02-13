#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-manifest", default="data/clean_manifest.csv")
    ap.add_argument("--out-manifest", default="data/paired_manifest.csv")
    ap.add_argument("--out-dir", default="data/processed/degraded")
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--musan-root", default="data/raw/musan")
    ap.add_argument("--rirs-root", default="data/raw/RIRS_NOISES")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def load_audio(path: str, sr: int) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def list_audio(root: Path) -> list[Path]:
    if not root.exists():
        return []
    out: list[Path] = []
    for ext in ("*.wav", "*.flac"):
        out.extend(root.rglob(ext))
    return sorted(out)


def normalize_peak(y: np.ndarray, peak: float = 0.95) -> np.ndarray:
    max_abs = float(np.max(np.abs(y))) + 1e-8
    if max_abs <= peak:
        return y
    return y * (peak / max_abs)


def apply_tilt(y: np.ndarray, sr: int, slope_db_per_oct: float) -> np.ndarray:
    n = len(y)
    spec = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    freqs = np.maximum(freqs, 20.0)
    gain_db = slope_db_per_oct * np.log2(freqs / 1000.0)
    gain = np.power(10.0, gain_db / 20.0)
    out = np.fft.irfft(spec * gain, n=n)
    return out.astype(np.float32)


def apply_bandlimit(y: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
    low_sr = rng.choice([8000, 12000, 16000])
    down = librosa.resample(y, orig_sr=sr, target_sr=low_sr, res_type="soxr_hq")
    up = librosa.resample(down, orig_sr=low_sr, target_sr=sr, res_type="soxr_hq")
    return up[: len(y)].astype(np.float32)


def sample_noise(noise_files: list[Path], n: int, sr: int, rng: random.Random) -> np.ndarray | None:
    if not noise_files:
        return None
    p = rng.choice(noise_files)
    noise = load_audio(str(p), sr=sr)
    if len(noise) < n:
        reps = int(np.ceil(n / max(1, len(noise))))
        noise = np.tile(noise, reps)
    if len(noise) > n:
        start = rng.randint(0, len(noise) - n)
        noise = noise[start : start + n]
    return noise


def add_noise(y: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    y_rms = np.sqrt(np.mean(np.square(y)) + 1e-8)
    n_rms = np.sqrt(np.mean(np.square(noise)) + 1e-8)
    target_n_rms = y_rms / np.power(10.0, snr_db / 20.0)
    noise_scaled = noise * (target_n_rms / (n_rms + 1e-8))
    return (y + noise_scaled).astype(np.float32)


def apply_rir(y: np.ndarray, rir: np.ndarray) -> np.ndarray:
    rir = rir / (np.sqrt(np.sum(rir * rir)) + 1e-8)
    out = fftconvolve(y, rir, mode="full")
    return out[: len(y)].astype(np.float32)


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    clean_manifest = Path(args.clean_manifest)
    out_manifest = Path(args.out_manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    noise_files = list_audio(Path(args.musan_root))
    rir_files = list_audio(Path(args.rirs_root))
    print(f"[info] noise_files={len(noise_files)} rir_files={len(rir_files)}")

    rows_out: list[dict[str, str]] = []
    with clean_manifest.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            utt_id = row["id"]
            split = row["split"]
            speaker_id = row["speaker_id"]
            clean_path = row["clean_wav"]

            y = load_audio(clean_path, sr=args.sample_rate)
            degraded = np.copy(y)

            if rng.random() < 0.95:
                degraded = apply_bandlimit(degraded, sr=args.sample_rate, rng=rng)
            if rng.random() < 0.8:
                slope = rng.uniform(-4.0, 4.0)
                degraded = apply_tilt(degraded, sr=args.sample_rate, slope_db_per_oct=slope)
            if rir_files and rng.random() < 0.5:
                rir = load_audio(str(rng.choice(rir_files)), sr=args.sample_rate)
                degraded = apply_rir(degraded, rir)
            if noise_files and rng.random() < 0.8:
                noise = sample_noise(noise_files, len(degraded), sr=args.sample_rate, rng=rng)
                if noise is not None:
                    snr = rng.uniform(12.0, 30.0)
                    degraded = add_noise(degraded, noise, snr_db=snr)

            degraded = normalize_peak(degraded, peak=0.95)

            out_wav = out_dir / f"{utt_id}.wav"
            sf.write(str(out_wav), degraded, samplerate=args.sample_rate, subtype="PCM_16")

            rows_out.append(
                {
                    "id": utt_id,
                    "speaker_id": speaker_id,
                    "split": split,
                    "input_wav": str(out_wav.resolve()),
                    "target_wav": str(Path(clean_path).resolve()),
                }
            )

    with out_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "speaker_id", "split", "input_wav", "target_wav"])
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"[ok] wrote paired manifest: {out_manifest}")
    print("\n[next] prepare labels/features:")
    print("python src/prepare_labels.py --paired-manifest data/paired_manifest.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
