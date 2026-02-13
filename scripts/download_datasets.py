#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import tarfile
import urllib.request
import zipfile
from pathlib import Path


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}")
    if dest.exists():
        print(f"[info] replacing existing archive: {dest}")
    # Direct full download for deterministic behavior.
    curl = subprocess.run(
        ["bash", "-lc", "command -v curl >/dev/null 2>&1"],
        capture_output=True,
        text=True,
    )
    if curl.returncode == 0:
        cmd = ["curl", "-L", "-o", str(dest), url]
        subprocess.run(cmd, check=True)
    else:
        urllib.request.urlretrieve(url, str(dest))
    print(f"[saved] {dest}")


def extract_tar(path: Path, out_dir: Path) -> None:
    print(f"[extract] {path} -> {out_dir}")
    with tarfile.open(path, "r:gz") as tf:
        tf.extractall(path=out_dir)


def extract_zip(path: Path, out_dir: Path) -> None:
    print(f"[extract] {path} -> {out_dir}")
    with zipfile.ZipFile(path, "r") as zf:
        zf.extractall(path=out_dir)


def maybe_remove(path: Path, keep: bool) -> None:
    if keep:
        return
    try:
        path.unlink(missing_ok=True)
        print(f"[cleanup] removed archive: {path}")
    except Exception as exc:
        print(f"[warn] failed to remove {path}: {exc}")


def download_vctk(root: Path, keep_archives: bool) -> None:
    print("[dataset] VCTK 0.92")
    out_dir = root
    vctk_dir = out_dir / "VCTK-Corpus-0.92"
    if vctk_dir.exists():
        print(f"[skip] exists: {vctk_dir}")
        return
    archive = root / "archives" / "VCTK-Corpus-0.92.zip"
    url = "https://datashare.is.ed.ac.uk/bitstream/handle/10283/3443/VCTK-Corpus-0.92.zip"
    download_file(url, archive)
    extract_zip(archive, out_dir)
    maybe_remove(archive, keep=keep_archives)


def download_musan(root: Path, keep_archives: bool) -> None:
    print("[dataset] MUSAN")
    out_dir = root
    musan_dir = out_dir / "musan"
    if musan_dir.exists():
        print(f"[skip] exists: {musan_dir}")
        return
    archive = root / "archives" / "musan.tar.gz"
    download_file("https://www.openslr.org/resources/17/musan.tar.gz", archive)
    extract_tar(archive, out_dir)
    maybe_remove(archive, keep=keep_archives)


def download_rirs(root: Path, keep_archives: bool) -> None:
    print("[dataset] RIRS_NOISES")
    out_dir = root
    rirs_dir = out_dir / "RIRS_NOISES"
    if rirs_dir.exists():
        print(f"[skip] exists: {rirs_dir}")
        return
    archive = root / "archives" / "rirs_noises.zip"
    download_file("https://www.openslr.org/resources/28/rirs_noises.zip", archive)
    extract_zip(archive, out_dir)
    maybe_remove(archive, keep=keep_archives)


def print_manual_sources(root: Path) -> None:
    print("\n[manual optional datasets]")
    print("Place these under data/raw/manual if you want paired real-device training:")
    print("- DAPS: https://zenodo.org/records/4660670")
    print("- DR-VCTK subset: https://datashare.ed.ac.uk/handle/10283/3038")
    print("- DR-VCTK full: https://zenodo.org/records/6680539")
    print(f"Suggested path: {root / 'manual'}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw", help="Raw data root directory")
    ap.add_argument("--vctk", action="store_true")
    ap.add_argument("--musan", action="store_true")
    ap.add_argument("--rirs", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--keep-archives", action="store_true", help="Do not delete archives after extraction")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    do_all = args.all or not (args.vctk or args.musan or args.rirs)
    if args.vctk or do_all:
        download_vctk(root, keep_archives=args.keep_archives)
    if args.musan or do_all:
        download_musan(root, keep_archives=args.keep_archives)
    if args.rirs or do_all:
        download_rirs(root, keep_archives=args.keep_archives)
    print_manual_sources(root)

    print("\n[next] build clean manifest:")
    print("python scripts/build_manifest_from_vctk.py --target-train-hours 8 --target-val-hours 1 --target-test-hours 1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
