#!/usr/bin/env python3
"""Analyse the overhead maps (train vs test) - analysis script 1 of 2.

Per map: intensity statistics, sharpness per 320 m block (Laplacian energy,
reveals blurry low-resolution layers), seam strength per row/column (stitching
lines between DEM layers) and shading-gradient statistics. Then a train->test
comparison, so domain differences between the two regions are visible.

Outputs in --out: maps_report.json, map_features.npz (sharpness grids),
map_sharpness.png (if matplotlib is installed).

Usage:
  python analyze_maps.py --data-root /scratch/lunarx/public_release --out /scratch/lunarx/runs/data_report
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 150_000_000
BLOCK = 64  # map pixels per block (320 m)


# ---------------------------------------------------------------- maps


def map_features(path):
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    h, w = a.shape
    # Laplacian energy as a sharpness measure (crater rims, rocks).
    lap = np.abs(4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:])
    hb, wb = (h - 2) // BLOCK, (w - 2) // BLOCK
    sharp = lap[: hb * BLOCK, : wb * BLOCK].reshape(hb, BLOCK, wb, BLOCK).mean((1, 3))
    # Seams: unusually large jumps between neighbouring rows/columns, averaged
    # along the whole line, relative to the typical jump.
    dr = np.abs(np.diff(a, axis=0)).mean(1)
    dc = np.abs(np.diff(a, axis=1)).mean(0)
    seam_rows = dr / np.median(dr)
    seam_cols = dc / np.median(dc)
    # Shading: sun from the east -> east-facing slopes bright. Mean horizontal
    # gradient of brightness reflects slope statistics.
    gx = np.diff(a, axis=1)
    return {
        "size_px": [w, h],
        "intensity": {
            "mean": float(a.mean()),
            "std": float(a.std()),
            "p1_p50_p99": [float(x) for x in np.percentile(a, [1, 50, 99])],
        },
        "sharpness": {
            "median": float(np.median(sharp)),
            "p10_p90": [float(x) for x in np.percentile(sharp, [10, 90])],
            "blurry_block_fraction": float((sharp < 0.5 * np.median(sharp)).mean()),
        },
        "seams": {
            "rows_over_3x": int((seam_rows > 3).sum()),
            "cols_over_3x": int((seam_cols > 3).sum()),
            "max_row_ratio": float(seam_rows.max()),
            "max_col_ratio": float(seam_cols.max()),
        },
        "shading_gradient": {"abs_mean": float(np.abs(gx).mean()), "std": float(gx.std())},
    }, sharp


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True, help="folder containing train/ and test/")
    ap.add_argument("--out", default="runs/data_report")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report, sharp = {}, {}
    for part in ["train", "test"]:
        print(f"{part}: map features", flush=True)
        report[part], sharp[part] = map_features(Path(a.data_root) / part / "map/map.png")
    tr, te = report["train"], report["test"]
    report["train_to_test"] = {
        "intensity_mean_change": te["intensity"]["mean"] - tr["intensity"]["mean"],
        "sharpness_median_ratio": te["sharpness"]["median"] / tr["sharpness"]["median"],
        "blurry_fraction_train_test": [tr["sharpness"]["blurry_block_fraction"], te["sharpness"]["blurry_block_fraction"]],
        "shading_gradient_ratio": te["shading_gradient"]["abs_mean"] / tr["shading_gradient"]["abs_mean"],
    }
    (out / "maps_report.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(out / "map_features.npz", train_sharpness=sharp["train"], test_sharpness=sharp["test"])
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 8))
        vmax = max(np.percentile(sharp["train"], 99), np.percentile(sharp["test"], 99))
        for i, part in enumerate(["train", "test"]):
            ax[i].imshow(sharp[part], cmap="magma", vmin=0, vmax=vmax)
            ax[i].set_title(f"{part} map sharpness (320 m blocks)")
            ax[i].axis("off")
        fig.tight_layout()
        fig.savefig(out / "map_sharpness.png", dpi=120)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed: skipped plot", flush=True)
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}/maps_report.json and map_features.npz", flush=True)


if __name__ == "__main__":
    main()
