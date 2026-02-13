#!/usr/bin/env python3
import os
import platform
import sys

import torch


def main() -> int:
    print(f"python: {sys.version.split()[0]}")
    print(f"platform: {platform.platform()}")
    print(f"torch: {torch.__version__}")
    print(f"mps_available: {torch.backends.mps.is_available()}")
    print(f"mps_built: {torch.backends.mps.is_built()}")

    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
            print("mps_empty_cache: ok")
        except Exception as exc:
            print(f"mps_empty_cache: failed ({exc})")

    high = os.getenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO")
    low = os.getenv("PYTORCH_MPS_LOW_WATERMARK_RATIO")
    fallback = os.getenv("PYTORCH_ENABLE_MPS_FALLBACK")
    print(f"env.PYTORCH_ENABLE_MPS_FALLBACK={fallback}")
    print(f"env.PYTORCH_MPS_HIGH_WATERMARK_RATIO={high}")
    print(f"env.PYTORCH_MPS_LOW_WATERMARK_RATIO={low}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
