#!/usr/bin/env python3
"""Analyse the ground panoramas (train vs test) - analysis script 2 of 2.

For a sample of panoramas per split (read from the polar.py cache if given,
else from the PNGs): skyline profile per 0.7 deg azimuth bin (black sky makes
it exact), skyline height / relief / number of distinct peaks, fraction of the
view where the skyline is the far horizon, sky fraction, terrain brightness
and contrast, and a lighting-direction proxy (azimuth of the brightest
terrain). Then the train->test shifts, largest first.

Outputs in --out: panoramas_report.json, pano_features.npz (per-panorama
features incl. skylines, usable as model inputs), pano_feature_shift.png.

Usage:
  python analyze_panoramas.py --data-root /scratch/lunarx/public_release \
      --cache-dir /scratch/lunarx/runs/polar/cache --out /scratch/lunarx/runs/data_report
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = 150_000_000
COLS = 512  # skyline azimuth bins


# ---------------------------------------------------------------- panoramas


def load_panos(data_root, part, cache_dir, sample, seed):
    """(ids, uint8 array N x rows x width with north at column 0)."""
    rng = np.random.default_rng(seed)
    if cache_dir:
        metas = sorted(Path(cache_dir).glob(f"{part}_pano_*.json"))
        if metas:
            meta = json.loads(metas[0].read_text())
            arr = np.load(metas[0].with_suffix(".npy"), mmap_mode="r")
            ids = meta["ids"]
            pick = np.sort(rng.choice(len(ids), min(sample, len(ids)), replace=False))
            return [ids[i] for i in pick], np.stack([np.asarray(arr[i]) for i in pick])
    files = sorted((Path(data_root) / part / "panoramas").glob("*.png"))
    pick = np.sort(rng.choice(len(files), min(sample, len(files)), replace=False))
    ims = []
    for i in pick:
        im = Image.open(files[i]).convert("L").resize((2048, 208), Image.Resampling.BOX)
        ims.append(np.roll(np.asarray(im), -1024, axis=1))
    return [files[i].name for i in pick], np.stack(ims)


def pano_features(a):
    """Features for one cached panorama (rows x width, north at column 0)."""
    h, w = a.shape
    f = w / (2 * math.pi)
    terr = a > 22
    run = terr[:-1] & terr[1:]
    found = run.any(0)
    top = np.where(found, run.argmax(0), h // 2).astype(np.float32)
    elev = np.degrees(np.arctan((h / 2 - (top + 0.5)) / f))
    sky = np.median(elev.reshape(COLS, -1), axis=1)
    # Distinct skyline peaks: local maxima more than 1 deg above their surroundings.
    k = 15
    pad = np.concatenate([sky[-k:], sky, sky[:k]])
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
    peaks = int(((sky == win.max(1)) & (sky - win.min(1) > 1.0)).sum())
    # Terrain brightness just below the horizon, by azimuth.
    r0 = h // 2 + 2
    band = a[r0 : r0 + 12].astype(np.float32)
    lit = band.mean(0).reshape(COLS, -1).mean(1)
    ang = 2 * np.pi * (np.arange(COLS) + 0.5) / COLS
    c1 = (lit * np.exp(-1j * ang)).sum() / COLS
    terrain = a[h // 2 + 2 :]
    return {
        "skyline": sky.astype(np.float32),
        "sky_max_deg": float(sky.max()),
        "sky_mean_deg": float(sky.mean()),
        "sky_relief_deg": float(sky.max() - sky.min()),
        "sky_peaks": peaks,
        "flat_fraction": float((sky < 0.3).mean()),  # skyline at the far horizon
        "sky_fraction": float((a <= 22).mean()),
        "terrain_brightness": float(terrain.mean()),
        "terrain_contrast": float(terrain.std()),
        # Clockwise azimuth (deg from north) of the brightest terrain, and how
        # strongly brightness varies with azimuth (lighting direction proxy).
        "lit_azimuth_deg": float(np.degrees(np.angle(c1)) % 360),
        "lit_strength": float(2 * abs(c1) / max(lit.mean(), 1e-6)),
    }


def summarise(rows):
    keys = [k for k in rows[0] if k != "skyline"]
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=np.float64)
        if k == "lit_azimuth_deg":
            ang = np.radians(v)
            mean = np.degrees(np.angle(np.exp(1j * ang).mean())) % 360
            spread = float(np.abs(np.exp(1j * ang).mean()))  # 1 = all identical
            out[k] = {"circular_mean": float(mean), "concentration": spread}
            hist, _ = np.histogram(v, bins=12, range=(0, 360))
            out[k]["histogram_30deg"] = hist.tolist()
        else:
            out[k] = {
                "mean": float(v.mean()),
                "std": float(v.std()),
                "p10_p50_p90": [float(x) for x in np.percentile(v, [10, 50, 90])],
            }
    return out


def shift_table(tr, te):
    """Standardised train->test differences, largest first."""
    out = []
    for k, a in tr.items():
        if isinstance(a, dict) and "mean" in a and "std" in a:
            b = te[k]
            d = (b["mean"] - a["mean"]) / max(a["std"], 1e-9)
            out.append({"feature": k, "train_mean": a["mean"], "test_mean": b["mean"], "shift_in_train_stds": round(d, 2)})
    return sorted(out, key=lambda r: -abs(r["shift_in_train_stds"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True, help="folder containing train/ and test/")
    ap.add_argument("--cache-dir", help="polar.py panorama cache folder (faster); falls back to PNGs")
    ap.add_argument("--out", default="runs/data_report")
    ap.add_argument("--sample", type=int, default=1000, help="panoramas per split")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report, panos = {}, {}
    for part in ["train", "test"]:
        print(f"{part}: panorama features", flush=True)
        ids, arr = load_panos(a.data_root, part, a.cache_dir, a.sample, a.seed)
        rows = [pano_features(x) for x in arr]
        panos[part] = (ids, rows)
        report[part] = {"n": len(rows), **summarise(rows)}
    report["largest_train_to_test_shifts"] = shift_table(report["train"], report["test"])
    (out / "panoramas_report.json").write_text(json.dumps(report, indent=2))
    save = {}
    for part, (ids, rows) in panos.items():
        save[f"{part}_ids"] = np.array(ids)
        save[f"{part}_skylines"] = np.stack([r["skyline"] for r in rows])
        for k in rows[0]:
            if k != "skyline":
                save[f"{part}_{k}"] = np.array([r[k] for r in rows])
    np.savez_compressed(out / "pano_features.npz", **save)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        feats = ["sky_max_deg", "sky_relief_deg", "sky_peaks", "flat_fraction", "terrain_brightness", "lit_azimuth_deg"]
        fig, axs = plt.subplots(2, 3, figsize=(13, 7))
        for ax, k in zip(axs.flat, feats):
            for part, color in [("train", "tab:blue"), ("test", "tab:orange")]:
                ax.hist([r[k] for r in panos[part][1]], bins=30, alpha=0.55, density=True, label=part, color=color)
            ax.set_title(k)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "pano_feature_shift.png", dpi=120)
        plt.close(fig)
    except ImportError:
        print("matplotlib not installed: skipped plot", flush=True)
    print(json.dumps({"largest_train_to_test_shifts": report["largest_train_to_test_shifts"], "lighting": {p: report[p]["lit_azimuth_deg"] for p in ["train", "test"]}}, indent=2))
    print(f"\nWrote {out}/panoramas_report.json and pano_features.npz", flush=True)


if __name__ == "__main__":
    main()
