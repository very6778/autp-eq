#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="JacobLinCool/VoiceBank-DEMAND-16k")
    ap.add_argument("--out-root", default="data/raw/voicebank_hf_wav")
    ap.add_argument("--manifest-out", default="data/paired_manifest.csv")
    ap.add_argument("--train-limit", type=int, default=0, help="0 means full train split")
    ap.add_argument("--val-limit", type=int, default=0, help="0 means full test split")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()


def sanitize_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_")


def guess_speaker(text: str) -> str:
    m = re.search(r"(p[0-9]{3})", text.lower())
    if m:
        return m.group(1)
    parts = text.split("_")
    if parts:
        return parts[0][:16]
    return "unknown"


def extract_audio(audio_obj: object) -> tuple[np.ndarray, int]:
    if not isinstance(audio_obj, dict):
        raise RuntimeError(f"Unexpected audio object type: {type(audio_obj)}")
    if audio_obj.get("array") is not None:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
    elif audio_obj.get("path"):
        arr, sr = sf.read(audio_obj["path"])
        arr = np.asarray(arr, dtype=np.float32)
    else:
        raise RuntimeError("Audio dict missing both array and path")
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    return arr.astype(np.float32), int(sr)


def write_audio(path: Path, audio: np.ndarray, sr: int, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr, subtype="PCM_16")


def main() -> int:
    args = parse_args()
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Missing dependency: datasets. Install with "
            "'pip install datasets huggingface_hub'."
        ) from exc
    out_root = Path(args.out_root)
    manifest_out = Path(args.manifest_out)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)

    split_map = [("train", "train", args.train_limit), ("test", "val", args.val_limit)]
    rows: list[dict[str, str]] = []

    for hf_split, out_split, limit in split_map:
        ds = load_dataset(args.repo_id, split=hf_split)
        n_limit = len(ds) if limit <= 0 else min(limit, len(ds))
        print(f"[split] hf={hf_split} out={out_split} rows={n_limit}/{len(ds)}")
        for idx in range(n_limit):
            item = ds[idx]
            raw_id = str(item.get("id", f"{hf_split}_{idx:06d}"))
            safe_id = sanitize_id(raw_id) or f"{hf_split}_{idx:06d}"
            utt_id = f"{out_split}_{idx:06d}_{safe_id}"

            noisy, sr_noisy = extract_audio(item["noisy"])
            clean, sr_clean = extract_audio(item["clean"])
            if sr_noisy != sr_clean:
                raise RuntimeError(f"Sampling-rate mismatch at idx={idx}: {sr_noisy} vs {sr_clean}")

            in_path = out_root / out_split / "input" / f"{utt_id}.wav"
            tgt_path = out_root / out_split / "target" / f"{utt_id}.wav"
            write_audio(in_path, noisy, sr_noisy, overwrite=args.overwrite)
            write_audio(tgt_path, clean, sr_clean, overwrite=args.overwrite)

            rows.append(
                {
                    "id": utt_id,
                    "input_wav": str(in_path),
                    "target_wav": str(tgt_path),
                    "split": out_split,
                    "speaker_id": guess_speaker(raw_id),
                }
            )

    with manifest_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "input_wav", "target_wav", "split", "speaker_id"],
        )
        writer.writeheader()
        writer.writerows(rows)

    n_train = sum(1 for r in rows if r["split"] == "train")
    n_val = sum(1 for r in rows if r["split"] == "val")
    print(f"[ok] manifest={manifest_out} train={n_train} val={n_val} total={len(rows)}")
    print("[next] python src/prepare_labels.py --paired-manifest data/paired_manifest.csv --sample-rate 16000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
