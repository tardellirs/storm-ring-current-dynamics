"""Compare regenerated figures in figs/ with the committed versions, pixel by pixel.

Byte identity does not hold across CPU architectures (the last digits of optimizer
and font-rasterizer output differ), so each PNG must instead match the committed
one in all but a small fraction of pixels. Usage: python tools/compare_figures.py [--max-frac 0.002]
"""
import argparse
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def committed(path):
    blob = subprocess.run(["git", "show", f"HEAD:{path}"], capture_output=True, check=True).stdout
    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"), dtype=np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-frac", type=float, default=0.002, help="largest fraction of differing pixels")
    ap.add_argument("--tol", type=int, default=8, help="per-channel difference counted as equal")
    a = ap.parse_args()
    bad = 0
    for p in sorted(Path("figs").glob("*.png")):
        new = np.asarray(Image.open(p).convert("RGB"), dtype=np.int16)
        old = committed(p.as_posix())
        if new.shape != old.shape:
            print(f"FAIL {p}: size {new.shape} != {old.shape}")
            bad += 1
            continue
        frac = float((np.abs(new - old).max(axis=2) > a.tol).mean())
        status = "ok  " if frac <= a.max_frac else "FAIL"
        bad += status == "FAIL"
        print(f"{status} {p}: {frac:.2e} of pixels differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
