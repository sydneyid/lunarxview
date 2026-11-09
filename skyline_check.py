#!/usr/bin/env python3
"""Local, GPU-free check of the horizon premise and the azimuth convention.

1. Fit the horizon model's height network to the training map with the
   shape-from-shading loss only (no panoramas, no labels).
2. Extract the real skyline (topmost terrain pixel per column) from a few
   labelled panoramas.
3. Ray-cast skylines from the fitted heights at the TRUE positions and at
   random positions, for both column directions, and report correlations
   with the large-scale tilt removed (shading cannot determine a tilt).
4. Zero-shot search: rank of the true spot among a 100 m grid over the map.

Usage (defaults match example_train_images/):
    python skyline_check.py --device mps
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from geometry import Geometry
from horizon import HEIGHT_LEVELS, MOON_RADIUS_M, HorizonModel
from polar import GRAY_MEAN, GRAY_STD, pad_map

Image.MAX_IMAGE_PIXELS = 150_000_000
A, K = 512, 160


def fit_heights(map_path, cfg, steps, dev):
    a = np.asarray(Image.open(map_path).convert("L"), dtype=np.float32) / 255
    m = ((torch.from_numpy(a) - GRAY_MEAN) / GRAY_STD)[None, None]
    real = m.shape[-2:]
    mp, _ = pad_map(m)
    torch.manual_seed(0)
    model = HorizonModel(cfg, pretrained=True).to(dev).train()
    opt = torch.optim.AdamW(model.height.parameters(), lr=3e-4)
    for s in range(steps + 1):
        f = model.map_features(mp.to(dev))
        loss = model.aux_loss(f, mp.to(dev), real, 0, False)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        if s % 40 == 0:
            print(f"height fit step {s}: shading correlation {1 - loss.item():.3f}", flush=True)
    return f[0].detach().float().cpu(), mp.shape[-2:]


def real_skyline(path, threshold=22, run_rows=6):
    from scipy.ndimage import median_filter

    a = median_filter(np.asarray(Image.open(path).convert("L")).astype(np.float32), size=(5, 3))
    h, w = a.shape
    terr = a > threshold
    run = np.ones_like(terr)
    for s in range(run_rows):
        run[: h - s] &= terr[s:]
    run[h - run_rows + 1 :] = False
    top = np.where(run.any(0), run.argmax(0), h // 2)
    elev = np.degrees(np.arctan((h / 2 - (top + 0.5)) / (w / (2 * math.pi))))
    elev = np.roll(elev, -(w // 2))  # dataset: centre column = north
    e = np.linspace(0, w, A + 1).astype(int)
    return np.array([np.median(elev[e[i] : e[i + 1]]) for i in range(A)])


def render_skylines(hp, g, padded, xy, sign, r_max=6000.0):
    r = 10.0 * (r_max / 10.0) ** torch.linspace(0, 1, K)
    az = sign * 2 * math.pi * (torch.arange(A) + 0.5) / A
    lvl = (torch.maximum(r * (r[1] / r[0] - 1), 2 * math.pi * r / A) / 20).log2().floor().clamp(0, HEIGHT_LEVELS - 1).long()
    out = []
    for s in range(0, len(xy), 256):
        p = torch.as_tensor(xy[s : s + 256], dtype=torch.float32)
        n = len(p)
        u0, v0 = (p[:, 0] - g.xmin) / g.gx - 0.5, (g.ymax - p[:, 1]) / g.gy - 0.5
        u = u0[:, None, None] + az.sin()[None, :, None] * (r / g.gx)[None, None]
        v = v0[:, None, None] - az.cos()[None, :, None] * (r / g.gy)[None, None]
        grid = torch.stack([2 * (u + 0.5) / padded[1] - 1, 2 * (v + 0.5) / padded[0] - 1], -1)
        hs = torch.zeros(n, A, K)
        for l in range(HEIGHT_LEVELS):
            ring = (lvl == l).nonzero().squeeze(1)
            if len(ring):
                gs = grid[:, :, ring].reshape(1, n * A, len(ring), 2)
                hs[:, :, ring] = F.grid_sample(hp[l], gs, align_corners=False).reshape(n, A, len(ring))
        g0 = torch.stack([2 * (u0 + 0.5) / padded[1] - 1, 2 * (v0 + 0.5) / padded[0] - 1], -1)
        h0 = F.grid_sample(hp[0], g0.view(1, n, 1, 2), align_corners=False).view(n, 1, 1)
        inside = (u >= -0.5) & (u <= g.width - 0.5) & (v >= -0.5) & (v <= g.height - 0.5)
        e = torch.atan((hs - h0 - 2.5 - r**2 / (2 * MOON_RADIUS_M)) / r)
        out.append(torch.rad2deg(torch.where(inside, e, torch.full_like(e, -math.pi / 2)).max(2).values))
    return torch.cat(out).numpy()


def detilt(x):
    f = np.fft.rfft(x, axis=-1)
    f[..., :2] = 0  # mean and first harmonic (a planar tilt)
    return np.fft.irfft(f, n=x.shape[-1], axis=-1)


def corr(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", default="example_train_images/map.png")
    ap.add_argument("--metadata", default="example_train_images/train_map_metadata.json")
    ap.add_argument("--labels", default="example_train_images/labels.csv")
    ap.add_argument("--panoramas", default="example_train_images/panoramas")
    ap.add_argument("--config", default="configs/horizon.json")
    ap.add_argument("--steps", type=int, default=120, help="shading-fit steps")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    meta = json.loads(Path(a.metadata).read_text())
    b = meta["bounds_metres"]
    with Image.open(a.map) as im:
        w, h = im.size
    g = Geometry(b["xmin"], b["xmax"], b["ymin"], b["ymax"], w, h)
    heights, padded = fit_heights(a.map, cfg, a.steps, a.device)
    hp = [heights] + [F.max_pool2d(heights, 2**l) for l in range(1, HEIGHT_LEVELS)]
    labels = {r["panorama_id"]: (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(a.labels))}
    paths = sorted(p for p in Path(a.panoramas).glob("*.png") if p.name in labels)
    if not paths:
        raise SystemExit("No labelled panoramas found")
    real = detilt(np.stack([real_skyline(p) for p in paths]))
    truth = np.array([labels[p.name] for p in paths])
    rng = np.random.default_rng(0)
    rand = np.c_[rng.uniform(g.xmin + 200, g.xmax - 200, 300), rng.uniform(g.ymin + 200, g.ymax - 200, 300)]
    print(f"\n{len(paths)} panoramas; skylines compared with the planar tilt removed")
    best = None
    for name, sign in [("clockwise (N->E->S->W)", 1), ("anticlockwise (N->W->S->E)", -1)]:
        rt = detilt(render_skylines(hp, g, padded, truth, sign))
        rr = detilt(render_skylines(hp, g, padded, rand, sign))
        prof = np.array([np.mean([corr(real[i], np.roll(rt[i], s)) for i in range(len(paths))]) for s in range(A)])
        s = int(prof.argmax())
        off = (s if s <= A / 2 else s - A) * 360 / A
        beats = np.mean([(corr(real[i][None], rr) < corr(real[i], rt[i])).mean() for i in range(len(paths))])
        print(f"{name:28s} corr at true position {prof[0]:+.3f} | best common rotation {off:+6.1f} deg | true beats {100 * beats:.0f}% of random positions")
        if best is None or beats > best[1]:
            best = (sign, beats, name)
    print(f"\n-> use pano_clockwise={'true' if best[0] == 1 else 'false'} ({best[2]})")
    print("\nZero-shot whole-map search (100 m grid, physics only, no training):")
    xs = np.arange(g.xmin + 50, g.xmax, 100.0)
    ys = np.arange(g.ymin + 50, g.ymax, 100.0)
    G = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    RG = detilt(render_skylines(hp, g, padded, G, best[0]))
    for i, p in enumerate(paths):
        c = corr(real[i : i + 1], RG)
        near = np.linalg.norm(G - truth[i], axis=1) < 150
        print(f"  {p.name}: true spot in top {100 * (c > c[near].max()).mean():5.2f}% of {len(G)} grid points; best match {np.linalg.norm(G[c.argmax()] - truth[i]):6.0f} m away")


if __name__ == "__main__":
    main()
