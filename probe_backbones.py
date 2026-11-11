#!/usr/bin/env python3
"""Frozen-backbone probe for the panorama branch (no training).

Question it answers: which pretrained backbone gives panorama features that
recognise the SAME PLACE across DIFFERENT LIGHTING, before we spend GPU time
retraining with it?

For every labelled panorama (from the polar.py cache: 2048x208 grayscale,
north at column 0) each backbone produces a frozen feature map. It is pooled
into a north-aligned descriptor (one L2-normalised vector per azimuth bin,
matching how our models compare panoramas), plus a rotation-free global
descriptor for reference. For each panorama we retrieve the most similar
OTHER panorama and check whether it was taken nearby. Nearby panoramas were
usually rendered at different local times (different sun), so this tests
lighting-robust place recognition. Results are also split by whether the
query's true nearest neighbour is lit from a very different direction.

Backbones: resnet34 (current, ImageNet-supervised), resnet50, convnext_tiny,
convnext_base (torchvision, supervised), dinov2_vits14_reg / vitb14_reg /
vitl14_reg (self-supervised, torch.hub), dinov3_vits16 / vitb16 / vitl16
(self-supervised; Meta's weights are gated: pass --dinov3-weights-dir with
the downloaded .pth files).

Usage (Apollo):
  python probe_backbones.py --cache-dir /scratch/lunarx/runs/horizon_v3/cache \\
      --labels /scratch/lunarx/runs/horizon_v3/train.csv /scratch/lunarx/runs/horizon_v3/val.csv \\
      --out /scratch/lunarx/runs/probe --backbones resnet34 convnext_base dinov2_vitb14_reg dinov2_vitl14_reg
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BINS = 64  # azimuth bins of the north-aligned descriptor (5.6 deg)


# ------------------------------------------------------------------ backbones


def build_backbone(name, dev, dinov3_dir=None):
    """Return (forward(x)->(B,C,h,w) feature map, patch/stride in px)."""
    import torchvision.models as tvm

    if name.startswith("resnet"):
        net = getattr(tvm, name)(weights="DEFAULT").eval().to(dev)

        def fwd(x):
            n = net
            x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
            return n.layer4(n.layer3(n.layer2(n.layer1(x))))

        return fwd, 32
    if name.startswith("convnext"):
        net = getattr(tvm, name)(weights="DEFAULT").eval().to(dev)
        return (lambda x: net.features(x)), 32
    if name.startswith("dinov2"):
        net = torch.hub.load("facebookresearch/dinov2", name).eval().to(dev)
        patch = 14
    elif name.startswith("dinov3"):
        if not dinov3_dir:
            raise SystemExit(f"{name}: pass --dinov3-weights-dir (Meta's DINOv3 weights are gated)")
        files = sorted(Path(dinov3_dir).glob(f"{name}_pretrain*.pth"))
        if not files:
            raise SystemExit(f"{name}: no {name}_pretrain*.pth in {dinov3_dir}")
        net = torch.hub.load("facebookresearch/dinov3", name, weights=str(files[0])).eval().to(dev)
        patch = 16
    else:
        raise SystemExit(f"unknown backbone {name}")

    def fwd(x):
        h, w = x.shape[-2] // patch, x.shape[-1] // patch
        tok = net.forward_features(x)["x_norm_patchtokens"]  # (B, h*w, C)
        return tok.reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2)

    return fwd, patch


# ------------------------------------------------------------------ data


def read_labels(paths):
    rows = {}
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                rows[r["panorama_id"]] = (float(r["x"]), float(r["y"]))
    return rows


def lighting_azimuth(a):
    """Clockwise azimuth (deg) of the brightest terrain just below the horizon."""
    h, w = a.shape
    band = a[h // 2 + 2 : h // 2 + 14].astype(np.float32).mean(0)
    lit = band.reshape(512, -1).mean(1)
    ang = 2 * np.pi * (np.arange(512) + 0.5) / 512
    return float(np.degrees(np.angle((lit * np.exp(-1j * ang)).sum())) % 360)


def prepare_input(a, patch, scale, per_image_norm):
    """uint8 (208, 2048) -> (1, 3, H, W) float, H/W multiples of patch, with
    circular padding of 4 patches on each side (cropped from the features)."""
    x = torch.from_numpy(a.astype(np.float32) / 255)[None, None]
    h = max(patch, round(a.shape[0] * scale / patch) * patch)
    w = round(a.shape[1] * scale / patch) * patch
    x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    if per_image_norm:
        x = (x - x.mean()) / x.std().clamp_min(1e-6) * 0.226 + 0.449
    x = x.expand(-1, 3, -1, -1)  # grayscale -> 3 identical channels
    x = (x - IMNET_MEAN) / IMNET_STD
    pad = 4 * patch
    return F.pad(x, (pad, pad, 0, 0), mode="circular")


def descriptors(fmap, crop):
    """Feature map (B,C,h,w) -> north-aligned and global L2-normalised descriptors."""
    f = fmap[..., crop:-crop].float()
    col = f.mean(2)  # pool rows -> (B, C, w)
    binned = F.adaptive_avg_pool1d(col, BINS)  # (B, C, BINS)
    aligned = F.normalize(binned, dim=1).flatten(1) / math.sqrt(BINS)
    glob = F.normalize(f.mean((2, 3)), dim=1)
    return aligned, glob


# ------------------------------------------------------------------ metrics


def evaluate(desc, xy, light, radii, dev):
    """Leave-one-out retrieval among the probe panoramas."""
    d = desc.to(dev).half()
    p = torch.as_tensor(xy, dtype=torch.float32, device=dev)
    n = len(p)
    top1 = torch.empty(n, dtype=torch.long)
    top5 = torch.empty(n, 5, dtype=torch.long)
    nn_dist = torch.empty(n)
    nn_idx = torch.empty(n, dtype=torch.long)
    for s in range(0, n, 1024):
        sim = (d[s : s + 1024] @ d.T).float()
        dist = torch.cdist(p[s : s + 1024], p)
        ar = torch.arange(s, min(n, s + 1024), device=dev)
        sim[ar - s, ar] = -1e9  # exclude self
        dist[ar - s, ar] = 1e12
        top5[s : s + 1024] = sim.topk(5, dim=1).indices.cpu()
        top1[s : s + 1024] = top5[s : s + 1024, 0]
        dmin, imin = dist.min(1)
        nn_dist[s : s + 1024], nn_idx[s : s + 1024] = dmin.cpu(), imin.cpu()
    xy = np.asarray(xy)
    d1 = np.linalg.norm(xy[top1.numpy()] - xy, axis=1)
    d5 = np.linalg.norm(xy[top5.numpy()] - xy[:, None], axis=2).min(1)
    dl = np.abs((np.asarray(light)[nn_idx.numpy()] - np.asarray(light) + 180) % 360 - 180)
    out = {}
    for r in radii:
        ok = nn_dist.numpy() <= r  # queries that HAVE a neighbour within r
        diff = ok & (dl > 90)
        same = ok & (dl <= 45)
        out[f"{r:g}m"] = {
            "answerable": int(ok.sum()),
            "R@1": float((d1[ok] <= r).mean()) if ok.any() else None,
            "R@5": float((d5[ok] <= r).mean()) if ok.any() else None,
            "R@1_neighbour_lit_differently(>90deg)": float((d1[diff] <= r).mean()) if diff.any() else None,
            "R@1_neighbour_lit_similarly(<=45deg)": float((d1[same] <= r).mean()) if same.any() else None,
            "n_lit_differently": int(diff.sum()),
            "chance_R@1": float(np.mean([(np.linalg.norm(xy - xy[i], axis=1) <= r).sum() - 1 for i in np.where(ok)[0]]) / (len(xy) - 1)),
        }
    out["median_top1_distance_m"] = float(np.median(d1))
    return out


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir", required=True, help="polar.py cache folder with train_pano_*.npy/.json")
    ap.add_argument("--labels", nargs="+", required=True, help="CSV(s) with panorama_id,x,y (e.g. train.csv val.csv)")
    ap.add_argument("--out", default="runs/probe")
    ap.add_argument("--backbones", nargs="+", default=["resnet34", "convnext_base", "dinov2_vitb14_reg", "dinov2_vitl14_reg"])
    ap.add_argument("--scale", type=float, nargs="+", default=[1.0, 2.0], help="input scale(s) relative to 2048x208")
    ap.add_argument("--max-panos", type=int, default=0, help="subsample for a quick run (0 = all)")
    ap.add_argument("--per-image-norm", action="store_true", help="standardise each panorama's brightness first")
    ap.add_argument("--radii", type=float, nargs="+", default=[100, 250, 500])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--dinov3-weights-dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    a = ap.parse_args()
    dev = a.device
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta_path = sorted(Path(a.cache_dir).glob("train_pano_*.json"))[0]
    meta = json.loads(meta_path.read_text())
    arr = np.load(meta_path.with_suffix(".npy"), mmap_mode="r")
    labels = read_labels(a.labels)
    idx = [i for i, pid in enumerate(meta["ids"]) if pid in labels]
    if a.max_panos and len(idx) > a.max_panos:
        idx = sorted(np.random.default_rng(0).choice(idx, a.max_panos, replace=False).tolist())
    ids = [meta["ids"][i] for i in idx]
    xy = [labels[p] for p in ids]
    light = [lighting_azimuth(np.asarray(arr[i])) for i in idx]
    print(f"{len(ids)} labelled panoramas; device {dev}", flush=True)

    results = {}
    for name in a.backbones:
        try:
            fwd, patch = build_backbone(name, dev, a.dinov3_weights_dir)
        except Exception as e:  # missing weights / no internet: report and continue
            print(f"{name}: skipped ({e})", flush=True)
            results[name] = {"error": str(e)}
            continue
        for scale in a.scale:
            key = f"{name}@x{scale:g}"
            t0 = time.time()
            al, gl = [], []
            with torch.no_grad(), torch.autocast(dev if dev in ("cuda", "cpu") else "cpu", dtype=torch.bfloat16, enabled=dev == "cuda"):
                for s in range(0, len(idx), a.batch):
                    x = torch.cat([prepare_input(np.asarray(arr[i]), patch, scale, a.per_image_norm) for i in idx[s : s + a.batch]]).to(dev)
                    fm = fwd(x)
                    crop = 4 * patch // (x.shape[-1] // fm.shape[-1])
                    da, dg = descriptors(fm, crop)
                    al.append(da.cpu())
                    gl.append(dg.cpu())
            al, gl = torch.cat(al), torch.cat(gl)
            res = {
                "north_aligned": evaluate(al, xy, light, a.radii, dev),
                "global": evaluate(gl, xy, light, a.radii, dev),
                "feature_dim": int(al.shape[1] // BINS),
                "seconds": round(time.time() - t0, 1),
            }
            results[key] = res
            rad = f"{a.radii[min(1, len(a.radii) - 1)]:g}m"
            r = res["north_aligned"][rad]

            def fmt(v):
                return "n/a" if v is None else f"{v:.3f}"

            print(
                f"{key:28s} R@1({rad}) {fmt(r['R@1'])}  R@5 {fmt(r['R@5'])}  "
                f"lit-differently R@1 {fmt(r['R@1_neighbour_lit_differently(>90deg)'])} "
                f"(n={r['n_lit_differently']}) | chance {r['chance_R@1']:.4f} | global R@1 "
                f"{fmt(res['global'][rad]['R@1'])} | {res['seconds']}s",
                flush=True,
            )
            (out / "probe_results.json").write_text(json.dumps(results, indent=2))
        del fwd
        if dev == "cuda":
            torch.cuda.empty_cache()
    print(f"\nWrote {out / 'probe_results.json'}", flush=True)


if __name__ == "__main__":
    main()
