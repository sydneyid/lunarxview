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

--compare fits three terrain variants and scores them on HELD-OUT panoramas
(a middle band of the labelled ones; panoramas within --holdout-buffer-m of
it are not used for fitting):
  lambert           shading loss with plain Lambert, no shadows (old)
  hapke+shadows     Hapke-like reflectance + cast shadows
  +skylines         the above, then also fitted to the real skylines of the
                    non-held-out panoramas (skyline supervision)

Usage (defaults match example_train_images/):
    python skyline_check.py --device mps
    python skyline_check.py --device mps --compare
"""
import warnings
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
from polar import normalize_map, pad_map

Image.MAX_IMAGE_PIXELS = 150_000_000
A, K = 512, 160


def fit_heights(map_path, cfg, steps, dev, g=None, sky_xy=None, sky_real=None, sky_steps=0, sky_weight=0.5):
    """Shading-only fit for `steps`, then (optionally) `sky_steps` more with a
    skyline loss at positions sky_xy against real skylines sky_real (deg)."""
    a = np.asarray(Image.open(map_path).convert("L"), dtype=np.float32) / 255
    m = torch.from_numpy(normalize_map(a).astype(np.float32))[None, None]
    real = m.shape[-2:]
    mp, _ = pad_map(m)
    mp = mp.to(dev)
    torch.manual_seed(0)
    model = HorizonModel(cfg, pretrained=True).to(dev).train()
    opt = torch.optim.AdamW(model.height.parameters(), lr=3e-4)
    target = None if sky_real is None else torch.as_tensor(sky_real, dtype=torch.float32, device=dev)
    for s in range(steps + sky_steps + 1):
        f = model.map_features(mp)
        shade = model.aux_loss(f, mp, real, 0, False)
        loss, msg = shade, ""
        if s > steps and target is not None:
            hp = [f[0]] + [F.max_pool2d(f[0], 2**l) for l in range(1, HEIGHT_LEVELS)]
            rend, cover = render_skylines(hp, g, mp.shape[-2:], sky_xy, 1, with_cover=True)
            w = cover**2
            err = F.huber_loss(rend, target, reduction="none", delta=1.0)
            sky = (w * err).sum() / w.sum()
            loss = shade + sky_weight * sky
            msg = f" skyline loss {sky.item():.3f}"
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        if s % 40 == 0:
            print(f"  fit step {s}: shading correlation {1 - shade.item():.3f}{msg}", flush=True)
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


def render_skylines(hp, g, padded, xy, sign, r_max=6000.0, with_cover=False):
    dev = hp[0].device
    r = 10.0 * (r_max / 10.0) ** torch.linspace(0, 1, K, device=dev)
    az = sign * 2 * math.pi * (torch.arange(A, device=dev) + 0.5) / A
    lvl = (torch.maximum(r * (r[1] / r[0] - 1), 2 * math.pi * r / A) / 20).log2().floor().clamp(0, HEIGHT_LEVELS - 1).long()
    out, covers = [], []
    for s in range(0, len(xy), 256):
        p = torch.as_tensor(xy[s : s + 256], dtype=torch.float32, device=dev)
        n = len(p)
        u0, v0 = (p[:, 0] - g.xmin) / g.gx - 0.5, (g.ymax - p[:, 1]) / g.gy - 0.5
        u = u0[:, None, None] + az.sin()[None, :, None] * (r / g.gx)[None, None]
        v = v0[:, None, None] - az.cos()[None, :, None] * (r / g.gy)[None, None]
        grid = torch.stack([2 * (u + 0.5) / padded[1] - 1, 2 * (v + 0.5) / padded[0] - 1], -1)
        hs = torch.zeros(n, A, K, device=dev)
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
        covers.append(inside.float().mean(2))
    if with_cover:
        return torch.cat(out), torch.cat(covers)
    return torch.cat(out).detach().cpu().numpy()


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
    ap.add_argument("--compare", action="store_true", help="compare terrain variants on held-out panoramas")
    ap.add_argument("--skyline-steps", type=int, default=200)
    ap.add_argument("--holdout-fraction", type=float, default=0.25)
    ap.add_argument("--holdout-buffer-m", type=float, default=3000.0)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    meta = json.loads(Path(a.metadata).read_text())
    b = meta["bounds_metres"]
    with Image.open(a.map) as im:
        w, h = im.size
    g = Geometry(b["xmin"], b["xmax"], b["ymin"], b["ymax"], w, h)
    if a.compare:
        return compare(a, cfg, g)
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


def load_labelled(a):
    labels = {r["panorama_id"]: (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(a.labels))}
    paths = sorted(p for p in Path(a.panoramas).glob("*.png") if p.name in labels)
    if not paths:
        raise SystemExit("No labelled panoramas found")
    return paths, np.array([labels[p.name] for p in paths])


def score(hp, g, padded, real_raw, truth, rand):
    """Metrics on raw skylines and with the planar tilt removed."""
    rt = render_skylines(hp, g, padded, truth, 1)
    rr = render_skylines(hp, g, padded, rand, 1)
    out = {}
    for name, f in [("raw", lambda x: x - x.mean(-1, keepdims=True)), ("detilted", detilt)]:
        R, T, RR = f(real_raw), f(rt), f(rr)
        c = corr(R, T)
        beats = np.mean([(corr(R[i][None], RR) < c[i]).mean() for i in range(len(R))])
        out[name] = (c.mean(), beats)
    out["abs_err_deg"] = float(np.mean(np.abs(rt - real_raw)))
    return out


def compare(a, cfg, g):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        paths, truth = load_labelled(a)
        real = np.stack([real_skyline(p) for p in paths])
    ys = truth[:, 1]
    lo, hi = np.quantile(ys, [0.5 - a.holdout_fraction / 2, 0.5 + a.holdout_fraction / 2])
    held = (ys >= lo) & (ys <= hi)
    fit = (ys < lo - a.holdout_buffer_m) | (ys > hi + a.holdout_buffer_m)
    print(f"{len(paths)} labelled panoramas: {held.sum()} held out (y {lo:.0f}..{hi:.0f} m), "
          f"{fit.sum()} used for skyline fitting (> {a.holdout_buffer_m:.0f} m from the held-out band)")
    if held.sum() < 3 or fit.sum() < 3:
        print("Too few panoramas for a held-out comparison; download more (e.g. 100).")
    rng = np.random.default_rng(0)
    rand = np.c_[rng.uniform(g.xmin + 200, g.xmax - 200, 300), rng.uniform(g.ymin + 200, g.ymax - 200, 300)]
    variants = [
        ("lambert", {"hapke_weight": 0.0, "cast_shadows": False}, False),
        ("hapke+shadows", {"hapke_weight": cfg.get("hapke_weight", 0.9), "cast_shadows": True}, False),
        ("hapke+shadows+skylines", {"hapke_weight": cfg.get("hapke_weight", 0.9), "cast_shadows": True}, True),
    ]
    rows = []
    for name, over, use_sky in variants:
        print(f"\n[{name}]", flush=True)
        c = {**cfg, **over}
        kw = dict(g=g, sky_xy=truth[fit], sky_real=real[fit], sky_steps=a.skyline_steps) if use_sky and fit.sum() else {}
        h, padded = fit_heights(a.map, c, a.steps, a.device, **kw)
        hp = [h] + [F.max_pool2d(h, 2**l) for l in range(1, HEIGHT_LEVELS)]
        rows.append((name, score(hp, g, padded, real[held], truth[held], rand), score(hp, g, padded, real[fit], truth[fit], rand) if fit.sum() else None))
    print("\nHELD-OUT panoramas (not used for any fitting):")
    print(f"{'variant':24s} {'corr raw':>9s} {'beats rnd raw':>14s} {'corr detilted':>14s} {'beats rnd det.':>15s} {'mean |err| deg':>15s}")
    for name, s, _ in rows:
        print(f"{name:24s} {s['raw'][0]:9.3f} {100 * s['raw'][1]:13.0f}% {s['detilted'][0]:14.3f} {100 * s['detilted'][1]:14.0f}% {s['abs_err_deg']:15.2f}")
    if rows[-1][2] is not None:
        print("\nFIT panoramas (sanity check: skyline fitting should help most here):")
        for name, _, s in rows:
            print(f"{name:24s} {s['raw'][0]:9.3f} {100 * s['raw'][1]:13.0f}% {s['detilted'][0]:14.3f} {100 * s['detilted'][1]:14.0f}% {s['abs_err_deg']:15.2f}")


if __name__ == "__main__":
    main()
