#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="data/raw")
    ap.add_argument(
        "--search-roots",
        default="/Users/sait/Downloads,/Users/sait/Documents,/Volumes",
        help="Comma separated roots to scan for local datasets",
    )
    return ap.parse_args()


def find_first_dir(roots: list[Path], name: str, maxdepth: int = 6) -> Path | None:
    for root in roots:
        if not root.exists():
            continue
        try:
            for p in root.rglob(name):
                if p.is_dir():
                    depth = len(p.relative_to(root).parts)
                    if depth <= maxdepth:
                        return p
        except Exception:
            continue
    return None


def ensure_symlink(dst: Path, src: Path) -> None:
    if dst.exists():
        print(f"[skip] exists: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src)
    print(f"[link] {dst} -> {src}")


def main() -> int:
    args = parse_args()
    raw_root = Path(args.raw_root)
    roots = [Path(x.strip()) for x in args.search_roots.split(",") if x.strip()]

    mapping = {
        "VCTK-Corpus-0.92": raw_root / "VCTK-Corpus-0.92",
        "musan": raw_root / "musan",
        "RIRS_NOISES": raw_root / "RIRS_NOISES",
    }

    found_any = False
    for name, dst in mapping.items():
        if dst.exists():
            print(f"[skip] exists: {dst}")
            continue
        src = find_first_dir(roots, name=name)
        if src is None:
            print(f"[miss] not found: {name}")
            continue
        ensure_symlink(dst, src)
        found_any = True

    if not found_any:
        print("[info] no local datasets linked")
    else:
        print("[ok] linked local datasets where available")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
