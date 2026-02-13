#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audio_utils import (
    apply_curve_eq_stft,
    compute_ltas_db,
    curve_from_band_gains,
    interp_log_freq,
    load_mono,
    smooth_one_third_octave,
    write_wav,
)
from models.tiny_cnn_mlp import TinyCNNMLP


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--input-wav", required=True)
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--n-fft", type=int, default=1024)
    ap.add_argument("--hop-length", type=int, default=256)
    ap.add_argument("--vad-top-db", type=int, default=35)
    ap.add_argument("--output-json", default="outputs/eq_params.json")
    ap.add_argument("--output-wav", default="outputs/enhanced.wav")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    return ap.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS not available")
        return torch.device("mps")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> int:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    band_centers = np.array(ckpt["band_centers_hz"], dtype=np.float32)
    feature_bins = int(ckpt["feature_bins"])
    feature_min_hz = float(ckpt["feature_min_hz"])
    feature_max_hz = float(ckpt["feature_max_hz"])
    sigma_oct = float(ckpt["sigma_oct"])

    model = TinyCNNMLP(feature_bins=feature_bins, n_bands=len(band_centers))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    device = choose_device(args.device)
    model.to(device)

    y = load_mono(args.input_wav, sr=args.sample_rate)
    freqs, ltas = compute_ltas_db(
        y,
        sr=args.sample_rate,
        n_fft=args.n_fft,
        hop_length=args.hop_length,
        vad_top_db=args.vad_top_db,
    )
    sm = smooth_one_third_octave(ltas, freqs)
    freq_grid, feat = interp_log_freq(
        sm,
        freqs,
        out_bins=feature_bins,
        f_min=feature_min_hz,
        f_max=feature_max_hz,
    )

    x = torch.from_numpy(feat.astype(np.float32))[None, None, :].to(device)
    with torch.no_grad():
        pred = model(x)[0].cpu().numpy().astype(np.float32)

    curve = curve_from_band_gains(pred, freq_grid, band_centers, sigma_oct=sigma_oct)
    y_out = apply_curve_eq_stft(y, sr=args.sample_rate, curve_db=curve, curve_freq_hz=freq_grid)

    out_json = Path(args.output_json)
    out_wav = Path(args.output_wav)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "input_wav": str(Path(args.input_wav).resolve()),
                "band_centers_hz": band_centers.tolist(),
                "eq_gain_db": pred.tolist(),
            },
            f,
            indent=2,
        )
    write_wav(out_wav, y_out, sr=args.sample_rate)
    print(f"[ok] wrote {out_json}")
    print(f"[ok] wrote {out_wav}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
