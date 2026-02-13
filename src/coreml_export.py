#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from models.tiny_cnn_mlp import TinyCNNMLP


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--output", default="checkpoints/tiny_autoeq.mlpackage")
    ap.add_argument("--minimum-deployment-target", default="macOS13")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import coremltools as ct
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("coremltools is required") from exc

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    feature_bins = int(ckpt["feature_bins"])
    n_bands = len(ckpt["band_centers_hz"])

    model = TinyCNNMLP(feature_bins=feature_bins, n_bands=n_bands)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    example = torch.randn(1, 1, feature_bins)
    traced = torch.jit.trace(model, example)

    input_type = ct.TensorType(name="features", shape=example.shape)
    mlmodel = ct.convert(
        traced,
        inputs=[input_type],
        minimum_deployment_target=getattr(ct.target, args.minimum_deployment_target),
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_path))
    print(f"[ok] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
