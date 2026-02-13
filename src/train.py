#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from audio_utils import gaussian_band_basis
from models.tiny_cnn_mlp import TinyCNNMLP


def parse_band_centers(text: str) -> np.ndarray:
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("band-centers cannot be empty")
    return np.array(vals, dtype=np.float32)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", default="data/labels/train.jsonl")
    ap.add_argument("--val-jsonl", default="data/labels/val.jsonl")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--feature-bins", type=int, default=256)
    ap.add_argument("--feature-min-hz", type=float, default=60.0)
    ap.add_argument("--feature-max-hz", type=float, default=10000.0)
    ap.add_argument("--band-centers", default="80,160,315,630,1250,2500,4000,6300,8000,10000")
    ap.add_argument("--sigma-oct", type=float, default=1.0 / 6.0)
    ap.add_argument("--loss-param-weight", type=float, default=1.0)
    ap.add_argument("--loss-spec-weight", type=float, default=0.5)
    ap.add_argument("--loss-smooth-weight", type=float, default=0.1)
    ap.add_argument("--save-dir", default="checkpoints")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--precision", default="auto", choices=["auto", "fp32", "fp16", "bf16"])
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--mps-memory-fraction", type=float, default=0.85)
    return ap.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


class LabelDataset(Dataset):
    def __init__(self, jsonl_path: str) -> None:
        self.rows: list[dict[str, object]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.rows.append(json.loads(line))
        if not self.rows:
            raise RuntimeError(f"No data in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        x = np.load(row["x_feat"]).astype(np.float32)
        c = np.load(row["target_curve"]).astype(np.float32)
        g = np.array(row["eq_gain_db"], dtype=np.float32)
        return {
            "x": torch.from_numpy(x[None, :]),  # [1, bins]
            "curve": torch.from_numpy(c),  # [bins]
            "gain": torch.from_numpy(g),  # [n_bands]
        }


@dataclass
class LossWeights:
    param: float
    spec: float
    smooth: float


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        return torch.device("cuda")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS not available")
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if precision == "auto":
        return torch.float16
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    return None


def spectral_weight(freq_grid: np.ndarray) -> torch.Tensor:
    # Light emphasis in 2-6 kHz region for speech presence.
    logf = np.log(np.maximum(freq_grid, 1.0))
    center = np.log(3200.0)
    sigma = 0.45
    w = 1.0 + 0.5 * np.exp(-0.5 * ((logf - center) / sigma) ** 2)
    return torch.from_numpy(w.astype(np.float32))


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    basis: torch.Tensor,
    weights: LossWeights,
    curve_weight: torch.Tensor,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            tgt_gain = batch["gain"].to(device)
            tgt_curve = batch["curve"].to(device)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred_gain = model(x)
                pred_curve = pred_gain @ basis.T

                l_param = F.l1_loss(pred_gain, tgt_gain)
                l_spec = torch.mean(torch.abs((pred_curve - tgt_curve) * curve_weight[None, :]))
                l_smooth = torch.mean(torch.abs(pred_gain[:, 1:] - pred_gain[:, :-1]))
                loss = weights.param * l_param + weights.spec * l_spec + weights.smooth * l_smooth
            total += float(loss.item()) * x.size(0)
            n += x.size(0)
    return total / max(n, 1)


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    train_ds = LabelDataset(args.train_jsonl)
    val_ds = LabelDataset(args.val_jsonl)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )

    band_centers = parse_band_centers(args.band_centers)
    n_bands = len(band_centers)
    model = TinyCNNMLP(feature_bins=args.feature_bins, n_bands=n_bands)
    device = choose_device(args.device)
    model.to(device)
    print(f"[device] {device}")
    amp_dtype = resolve_amp_dtype(args.precision, device)
    print(f"[precision] {args.precision} amp_dtype={amp_dtype}")
    if device.type == "mps" and args.mps_memory_fraction > 0:
        try:
            torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
            print(f"[mps] set_per_process_memory_fraction={args.mps_memory_fraction}")
        except Exception as exc:
            print(f"[mps] memory fraction setup skipped: {exc}")

    freq_grid = np.geomspace(args.feature_min_hz, args.feature_max_hz, args.feature_bins).astype(np.float32)
    basis_np = gaussian_band_basis(freq_grid, band_centers, sigma_oct=args.sigma_oct)
    basis = torch.from_numpy(basis_np).to(device)  # [bins, bands]
    cweight = spectral_weight(freq_grid).to(device)

    weights = LossWeights(
        param=args.loss_param_weight,
        spec=args.loss_spec_weight,
        smooth=args.loss_smooth_weight,
    )

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    grad_accum_steps = max(1, args.grad_accum_steps)
    global_step = 0
    reached_max_steps = False
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        n = 0
        optim.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            x = batch["x"].to(device)
            tgt_gain = batch["gain"].to(device)
            tgt_curve = batch["curve"].to(device)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                pred_gain = model(x)
                pred_curve = pred_gain @ basis.T
                l_param = F.l1_loss(pred_gain, tgt_gain)
                l_spec = torch.mean(torch.abs((pred_curve - tgt_curve) * cweight[None, :]))
                l_smooth = torch.mean(torch.abs(pred_gain[:, 1:] - pred_gain[:, :-1]))
                loss = weights.param * l_param + weights.spec * l_spec + weights.smooth * l_smooth

            loss_scaled = loss / grad_accum_steps
            if use_scaler:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            if step % grad_accum_steps == 0 or step == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optim)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if use_scaler:
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                optim.zero_grad(set_to_none=True)
                global_step += 1
                if args.log_interval > 0 and global_step % args.log_interval == 0:
                    elapsed = time.time() - t0
                    sps = global_step / max(elapsed, 1e-6)
                    print(f"[step {global_step}] epoch={epoch} train_loss={loss.item():.4f} steps_per_sec={sps:.3f}")
                if args.max_steps > 0 and global_step >= args.max_steps:
                    reached_max_steps = True
                    break

            running += float(loss.item()) * x.size(0)
            n += x.size(0)

        train_loss = running / max(n, 1)
        val_loss = evaluate(model, val_loader, basis, weights, cweight, device, amp_dtype)
        print(f"[epoch {epoch:03d}] step={global_step} train={train_loss:.4f} val={val_loss:.4f}")
        if device.type == "mps":
            torch.mps.empty_cache()

        ckpt = {
            "model_state": model.state_dict(),
            "feature_bins": args.feature_bins,
            "feature_min_hz": args.feature_min_hz,
            "feature_max_hz": args.feature_max_hz,
            "band_centers_hz": band_centers.tolist(),
            "sigma_oct": args.sigma_oct,
        }
        torch.save(ckpt, save_dir / "last.pt")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, save_dir / "best.pt")
        if reached_max_steps:
            break

    elapsed = time.time() - t0
    print(f"[done] best_val={best_val:.4f} steps={global_step} elapsed_sec={elapsed:.1f} ckpt={save_dir / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
