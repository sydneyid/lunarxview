#!/usr/bin/env python3
"""North-aligned polar cross-view model for Lunar X-view (see POLAR.md).

Panorama branch: ResNet-34 on the full 360 deg strip (north rolled to column 0,
circular padding) -> attention over rows -> one descriptor per azimuth bin.

Map branch: ResNet-34 + FPN over the WHOLE map once -> feature pyramid. Any
candidate (x, y) is described by sampling that pyramid on a log-polar grid
(azimuth bins aligned with the panorama, radius r_min..r_max), plus an
"inside map" mask channel, then a small head with attention over radius.
Because the CNN runs once per map, scoring a candidate is cheap, so the whole
map can be searched densely and refined to metre level.
"""
import argparse
import json
import math
import os
import random
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet34_Weights, resnet34

from baseline import (
    competition_penalty,
    digest,
    dump,
    excluded_ids,
    files,
    geometry,
    metrics,
    read_rows,
    refine_points,
    visualise,
    write_csv,
)
from geometry import grid, split_records
from validate_submission import validate_submission

Image.MAX_IMAGE_PIXELS = 150_000_000
GRAY_MEAN, GRAY_STD = 0.449, 0.226
FEAT_STRIDE = 8  # map feature stride in pixels (level 0 of the pyramid)
LEVELS = 4  # pyramid levels: stride 8, 16, 32, 64 px
PAD_TO = FEAT_STRIDE * 2 ** (LEVELS - 1)  # map padded to a multiple of this


# ----------------------------------------------------------------------------
# Data preparation: split + panorama cache
# ----------------------------------------------------------------------------


def _load_pano(args):
    path, w, h = args
    with Image.open(path) as f:
        im = f.convert("L")
    src = im.size
    a = np.asarray(im.resize((w, h), Image.Resampling.BOX))
    # Dataset: the central column of each panorama faces map north.
    # Roll so north sits at column 0; column c then looks at azimuth bin c.
    return np.roll(a, -(w // 2), axis=1), src


def cache_paths(cfg, part):
    d = Path(cfg["output_dir"]) / "cache"
    tag = f"{part}_pano_{cfg['pano_width']}x{cfg['pano_height']}"
    return d / f"{tag}.npy", d / f"{tag}.json"


def build_cache(cfg, part):
    root = Path(cfg["data_root"])
    arr_path, meta_path = cache_paths(cfg, part)
    lookup = files(root, part)
    ids = sorted(lookup)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("complete") and meta["ids"] == ids:
            print(f"{part}: panorama cache up to date ({len(ids)})", flush=True)
            return
    arr_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = cfg["pano_width"], cfg["pano_height"]
    out = np.lib.format.open_memmap(arr_path, "w+", np.uint8, (len(ids), h, w))
    sizes = set()
    t0 = time.time()
    with ProcessPoolExecutor(max(1, cfg["workers"])) as ex:
        jobs = ((lookup[i], w, h) for i in ids)
        for n, (a, src) in enumerate(ex.map(_load_pano, jobs, chunksize=16)):
            out[n] = a
            sizes.add(src)
            if n % 500 == 0:
                print(f"{part}: cached {n + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    out.flush()
    del out
    dump(meta_path, {"ids": ids, "source_sizes": sorted(sizes), "complete": True})
    print(f"{part}: panorama cache written to {arr_path}", flush=True)


SPLIT_KEYS = ["split_buffer_m", "val_fraction", "exclude_train_ids", "val_band"]


def split_keys(cfg):
    k = {key: cfg.get(key) for key in SPLIT_KEYS}
    k["val_band"] = k["val_band"] or "top"
    return k


def split_rows(rows, buffer_m, fraction, band):
    """Spatial train/val split along y.

    "top": validation is the northernmost `fraction` of panoramas (original
    baseline). "middle": validation is a band of `fraction` of panoramas
    centred on the median y, with a `buffer_m` gap on BOTH sides, so
    validation panoramas see as much surrounding map as typical test ones.
    Returns train, val, unused (buffer) rows and the val y-range.
    """
    if band == "top":
        tr, va, gap, cut = split_records(rows, buffer_m, fraction)
        return tr, va, gap, [cut, max(r["y"] for r in rows)]
    if band != "middle":
        raise ValueError("val_band must be 'top' or 'middle'")
    ys = sorted(r["y"] for r in rows)
    n = len(ys)
    lo = ys[int(n * (0.5 - fraction / 2))]
    hi = ys[min(n - 1, int(n * (0.5 + fraction / 2)))]
    va = [r for r in rows if lo <= r["y"] <= hi]
    tr = [r for r in rows if r["y"] < lo - buffer_m or r["y"] > hi + buffer_m]
    used = {r["panorama_id"] for r in va + tr}
    gap = [r for r in rows if r["panorama_id"] not in used]
    if not tr or not va:
        raise ValueError("Empty spatial split; inspect coordinate coverage")
    return tr, va, gap, [lo, hi]


def prepare(cfg):
    root = Path(cfg["data_root"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(root / "train/labels.csv")
    ids = {r["panorama_id"] for r in rows}
    have = set(files(root, "train"))
    if ids != have:
        raise ValueError(
            f"labels/files mismatch: {sorted(ids - have)[:5]} unlabelled files {sorted(have - ids)[:5]}"
        )
    excluded = excluded_ids(cfg)
    if excluded - ids:
        raise ValueError(f"exclude_train_ids not in labels: {sorted(excluded - ids)}")
    keys = split_keys(cfg)
    tr, va, gap, band = split_rows(rows, cfg["split_buffer_m"], cfg["val_fraction"], keys["val_band"])
    dropped = sorted(r["panorama_id"] for r in tr + gap if r["panorama_id"] in excluded)
    tr = [r for r in tr if r["panorama_id"] not in excluded]
    write_csv(out / "train.csv", tr)
    write_csv(out / "val.csv", va)
    dump(
        out / "prepare.json",
        {
            "train": len(tr),
            "val": len(va),
            "buffer_unused": len(gap),
            "val_band": keys["val_band"],
            "val_y_range": band,
            "excluded_from_training": dropped,
            "labels_sha256": digest(root / "train/labels.csv"),
            "split_keys": keys,
        },
    )
    print(
        f"split ({keys['val_band']}): train={len(tr)} val={len(va)} buffer={len(gap)} "
        f"val y {band[0]:.0f}..{band[1]:.0f} m excluded={dropped}",
        flush=True,
    )
    for part in ["train", "test"]:
        build_cache(cfg, part)


def skyline_from_pano(a, cols, threshold=22, run_rows=2):
    """Skyline elevation (deg) per azimuth bin from a cached uint8 panorama
    (rows x width, north at column 0): topmost row that starts a run of
    terrain-bright pixels (the sky is black). NaN where none is found."""
    h, w = a.shape
    terr = a > threshold
    run = terr[: h - run_rows + 1].copy()
    for s in range(1, run_rows):
        run &= terr[s : h - run_rows + 1 + s]
    found = run.any(0)
    top = run.argmax(0).astype(np.float32)
    f = w / (2 * math.pi)
    elev = np.degrees(np.arctan((h / 2 - (top + 0.5)) / f))
    elev[~found] = np.nan
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmedian(elev.reshape(cols, -1), axis=1).astype(np.float32)


class Panos(Dataset):
    """Cached, north-at-column-0 panoramas, with optional photometric augmentation."""

    def __init__(self, cfg, part, ids, augment=False, skyline_cols=0):
        arr_path, meta_path = cache_paths(cfg, part)
        meta = json.loads(meta_path.read_text())
        if not meta.get("complete"):
            raise ValueError(f"Incomplete {part} cache; run prepare")
        pos = {i: n for n, i in enumerate(meta["ids"])}
        self.index = [pos[i] for i in ids]
        self.path = arr_path
        self.augment = augment
        self.cfg = cfg
        self.skyline_cols = skyline_cols
        self.arr = None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if self.arr is None:
            self.arr = np.load(self.path, mmap_mode="r")
        raw = np.array(self.arr[self.index[i]])
        x = torch.from_numpy(raw.astype(np.float32) / 255)[None]
        if self.augment:
            # Panorama lighting varies with local time while the map is always lit
            # from the east, so make the panorama branch robust to exposure,
            # gamma, a sun-side brightness gradient and sensor noise.
            # Ranges reach the test-set extremes seen by analyze_panoramas.py:
            # terrain down to ~50% brightness, side-lighting strength up to ~0.9.
            r = torch.rand(6)
            w = x.shape[-1]
            az = torch.arange(w) * (2 * math.pi / w)
            lo, hi = self.cfg.get("pano_log_gain_range", [-0.3, 0.3])
            side = self.cfg.get("pano_sidelight_max", 0.3)
            gain = math.exp(lo + (hi - lo) * r[0].item()) * (
                1 + side * r[1].item() * torch.cos(az - 2 * math.pi * r[2].item())
            )
            x = x.clamp_min(0) ** math.exp((r[3].item() - 0.5) * 0.8) * gain
            x = (x + torch.randn_like(x) * 0.02 * r[4].item()).clamp(0, 1)
        x = (x - GRAY_MEAN) / GRAY_STD
        if self.skyline_cols:  # extracted before augmentation
            return x, torch.from_numpy(skyline_from_pano(raw, self.skyline_cols))
        return x


# ----------------------------------------------------------------------------
# Map handling
# ----------------------------------------------------------------------------


def normalize_map(a):
    """Standardise a map by ITS OWN median and robust spread (IQR / 1.349).

    The test map is darker (median 100 vs 121) with a much wider dark range
    but the same highlights, so fixed global constants would hand the height
    network inputs unlike anything seen in training."""
    med = float(np.median(a))
    q1, q3 = np.percentile(a, [25, 75])
    return (a - med) / max(float(q3 - q1) / 1.349, 1e-6)


def load_map(root, part, per_map_norm=True):
    with Image.open(root / part / "map/map.png") as f:
        a = np.asarray(f.convert("L"), dtype=np.float32) / 255
    a = normalize_map(a) if per_map_norm else (a - GRAY_MEAN) / GRAY_STD
    return torch.from_numpy(a.astype(np.float32))[None, None]


def augment_map(m, gen):
    """Map appearance augmentation (training only), on a standardised map:
    non-linear tone curve (gamma), a smooth large-scale brightness field,
    occasional mild blur and noise; then re-standardised. Global brightness
    and contrast need no augmentation because every map is standardised."""
    r = torch.rand(5, generator=gen).tolist()
    u = torch.sigmoid(m)
    u = u.clamp(1e-4, 1 - 1e-4) ** math.exp((r[0] - 0.5) * 0.8)
    x = torch.logit(u)
    h, w = x.shape[-2:]
    field = torch.randn(1, 1, 6, max(2, round(6 * w / h)), generator=gen).to(x.device)
    x = x + 0.4 * r[1] * F.interpolate(field, size=(h, w), mode="bicubic", align_corners=False)
    if r[2] < 0.3:
        x = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
    x = x + 0.05 * r[3] * torch.randn(x.shape, generator=gen).to(x.device)
    return (x - x.median()) / x.std().clamp_min(1e-6)


def to_pixels(g, xy):
    """Metres -> fractional pixel-centre coords (u right, v down)."""
    xy = torch.as_tensor(xy, dtype=torch.float32)
    return torch.stack(
        [(xy[:, 0] - g.xmin) / g.gx - 0.5, (g.ymax - xy[:, 1]) / g.gy - 0.5], 1
    )


def dihedral(m, uv, k, flip):
    """Mirror east-west (optional), then rotate the map k*90 deg clockwise.
    Returns the transformed image and pixel coords in it."""
    h, w = m.shape[-2:]
    u, v = uv[:, 0], uv[:, 1]
    if flip:
        m = m.flip(-1)
        u = (w - 1) - u
    for _ in range(k):
        u, v = (h - 1) - v, u
        h, w = w, h
    if k:
        m = torch.rot90(m, -k, dims=(-2, -1))
    return m, torch.stack([u, v], 1)


def pano_dihedral(p, k, flip, cfg):
    """Apply to the panorama the view change matching dihedral(map)."""
    if flip:
        p = p.flip(-1)
    if k:
        d = 1 if cfg["pano_clockwise"] else -1
        p = torch.roll(p, d * k * p.shape[-1] // 4, dims=-1)
    return p


def pad_map(m):
    h, w = m.shape[-2:]
    return F.pad(m, (0, -w % PAD_TO, 0, -h % PAD_TO)), (h, w)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------


def backbone(pretrained):
    net = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
    conv = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    with torch.no_grad():  # grayscale input == same image on all RGB channels
        conv.weight.copy_(net.conv1.weight.sum(1, keepdim=True))
    net.conv1 = conv
    net.fc = nn.Identity()
    return net


def stages(net, x):
    x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
    c2 = net.layer2(net.layer1(x))
    c3 = net.layer3(c2)
    return c2, c3, net.layer4(c3)


class CircConv(nn.Module):
    """3x3 conv over (rows, azimuth) with wrap-around padding in azimuth."""

    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=(1, 0), bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(self.bn(self.conv(F.pad(x, (1, 1, 0, 0), mode="circular"))) + x)


class Head(nn.Module):
    """(N, C_in, rows, bins) -> attention-pool rows -> L2-normalised (N, bin_dim*bins)."""

    def __init__(self, cin, c, d):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.blocks = nn.Sequential(CircConv(c), CircConv(c))
        self.attn = nn.Conv2d(c, 1, 1)
        self.out = nn.Conv1d(c, d, 3, padding=1, padding_mode="circular")

    def forward(self, x):
        x = self.blocks(self.proj(x))
        x = (x * self.attn(x).softmax(2)).sum(2)
        return F.normalize(self.out(x).flatten(1), dim=1)


class PolarModel(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()
        self.cfg = cfg
        c, d, fc = cfg["head_dim"], cfg["bin_dim"], cfg["map_feat_dim"]
        self.pano_net = backbone(pretrained)
        self.pano_head = Head(512, c, d)
        self.map_net = backbone(pretrained)
        self.lat = nn.ModuleList(nn.Conv2d(n, fc, 1) for n in [128, 256, 512])
        self.smooth = nn.Sequential(nn.Conv2d(fc, fc, 3, padding=1, bias=False), nn.BatchNorm2d(fc), nn.ReLU())
        self.map_head = Head(fc + 1, c, d)
        bins = cfg["bins"]
        r = cfg["r_min_m"] * (cfg["r_max_m"] / cfg["r_min_m"]) ** torch.linspace(0, 1, cfg["radii"])
        # Pick a pyramid level per ring so azimuth samples are about one feature
        # apart (anti-aliasing for distant rings).
        arc_px = 2 * math.pi * r / bins / 5.0
        lvl = (arc_px / FEAT_STRIDE).log2().round().clamp(0, LEVELS - 1).long()
        sign = 1 if cfg["pano_clockwise"] else -1
        az = sign * 2 * math.pi * (torch.arange(bins) + 0.5) / bins
        self.register_buffer("radius", r, persistent=False)
        self.register_buffer("level", lvl, persistent=False)
        self.register_buffer("sin", az.sin(), persistent=False)
        self.register_buffer("cos", az.cos(), persistent=False)

    # -- panorama --
    def pano(self, x):
        if x.shape[-1] != 32 * self.cfg["bins"]:
            raise ValueError("pano_width must equal 32 * bins")
        x = F.pad(x, (64, 64, 0, 0), mode="circular")
        return self.pano_head(stages(self.pano_net, x)[2][..., 2:-2])

    # -- map --
    def map_level0(self, m):
        c2, c3, c4 = stages(self.map_net, m)
        f = self.lat[0](c2)
        for lat, c in zip(self.lat[1:], [c3, c4]):
            f = f + F.interpolate(lat(c), size=f.shape[-2:], mode="bilinear", align_corners=False)
        return self.smooth(f)

    def map_features(self, m, tile=None, margin=512):
        """m: (1,1,H,W) padded to PAD_TO. Returns the feature pyramid."""
        h, w = m.shape[-2:]
        if tile is None or (h <= tile + 2 * margin and w <= tile + 2 * margin):
            f = self.map_level0(m)
        else:
            f = None
            for y0 in range(0, h, tile):
                for x0 in range(0, w, tile):
                    ya, yb = max(0, y0 - margin), min(h, y0 + tile + margin)
                    xa, xb = max(0, x0 - margin), min(w, x0 + tile + margin)
                    t = self.map_level0(m[..., ya:yb, xa:xb])
                    if f is None:
                        f = t.new_zeros(1, t.shape[1], h // FEAT_STRIDE, w // FEAT_STRIDE)
                    s = FEAT_STRIDE
                    ye, xe = min(h, y0 + tile), min(w, x0 + tile)
                    f[..., y0 // s : ye // s, x0 // s : xe // s] = t[
                        ..., (y0 - ya) // s : (ye - ya) // s, (x0 - xa) // s : (xe - xa) // s
                    ]
        return [f] + [F.avg_pool2d(f, 2**l) for l in range(1, LEVELS)]

    def polar(self, feats, uv, padded_hw, real_hw):
        """Sample the pyramid on a log-polar grid around pixel coords uv (N,2)."""
        hp, wp = padded_hw
        h, w = real_hw
        rpx = self.radius / 5.0  # metres -> pixels (5 m/px)
        u = uv[:, 0, None, None] + rpx[None, :, None] * self.sin[None, None]
        v = uv[:, 1, None, None] - rpx[None, :, None] * self.cos[None, None]
        grid_ = torch.stack([2 * (u + 0.5) / wp - 1, 2 * (v + 0.5) / hp - 1], -1)
        n, r, a = u.shape
        out = feats[0].new_zeros(n, feats[0].shape[1], r, a)
        for l, f in enumerate(feats):
            rings = (self.level == l).nonzero().squeeze(1)
            if len(rings):
                g = grid_[:, rings].reshape(1, n * len(rings), a, 2).to(f.dtype)
                s = F.grid_sample(f, g, mode="bilinear", padding_mode="zeros", align_corners=False)
                out[:, :, rings] = s.reshape(f.shape[1], n, len(rings), a).permute(1, 0, 2, 3)
        inside = ((u >= -0.5) & (u <= w - 0.5) & (v >= -0.5) & (v <= h - 0.5)).to(out.dtype)
        return torch.cat([out, inside[:, None]], 1)

    def map_desc(self, feats, uv, padded_hw, real_hw):
        return self.map_head(self.polar(feats, uv, padded_hw, real_hw))


def make_model(cfg, pretrained=False):
    """'polar' (appearance features, default) or 'horizon' (rendered geometry)."""
    if cfg.get("model", "polar") == "horizon":
        import horizon
        from horizon import HorizonModel

        need = ["geometry_loss", "geometry_score", "skyline_loss", "shade", "cast_shadow"]
        missing = [n for n in need if not hasattr(HorizonModel, n)]
        if missing:
            raise RuntimeError(
                f"{horizon.__file__} is older than polar.py (missing {missing}). "
                "Copy polar.py, horizon.py and configs/ from the same version."
            )

        return HorizonModel(cfg, pretrained)
    return PolarModel(cfg, pretrained)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------


def group_batches(xy, cfg, rng):
    """Sample4Geo-style batches: groups of nearby panoramas so that the hardest
    negatives (other places a few hundred metres away) share a batch."""
    n = len(xy)
    g, k = cfg["group_size"], min(32, n - 1)
    nbrs = []
    t = torch.as_tensor(xy, dtype=torch.float32)
    for s in range(0, n, 2048):
        d = torch.cdist(t[s : s + 2048], t)
        dd, ii = d.topk(k + 1, largest=False)
        for row_d, row_i in zip(dd.tolist(), ii.tolist()):
            nbrs.append([j for dj, j in zip(row_d[1:], row_i[1:]) if dj <= cfg["group_radius_m"]])
    used = np.zeros(n, bool)
    groups = []
    for i in rng.permutation(n):
        if used[i]:
            continue
        free = [j for j in nbrs[i] if not used[j]]
        rng.shuffle(free)
        grp = [i] + free[: g - 1]
        used[grp] = True
        groups.append(grp)
    rng.shuffle(groups)
    flat = [i for grp in groups for i in grp]
    b = cfg["batch_size"]
    return [flat[s : s + b] for s in range(0, len(flat), b) if len(flat[s : s + b]) >= 2]


def near_points(xy, g, cfg, gen):
    n, m = len(xy), cfg["near_per_pano"]
    lo, hi = cfg["near_negative_m"]
    d = lo * (hi / lo) ** torch.rand(n, m, generator=gen)
    a = 2 * math.pi * torch.rand(n, m, generator=gen)
    p = xy[:, None] + torch.stack([d * a.sin(), d * a.cos()], -1)
    p[..., 0] = p[..., 0].clamp(g.xmin + g.gx / 2, g.xmax - g.gx / 2)
    p[..., 1] = p[..., 1].clamp(g.ymin + g.gy / 2, g.ymax - g.gy / 2)
    return p.reshape(-1, 2)


def info_nce(q, gal, qxy, gxy, cfg):
    """Multi-positive InfoNCE both ways. Gallery = true map points (first B)
    followed by near-miss points. Items between the positive and negative
    radius are ignored."""
    b = len(q)
    z = q @ gal.T / cfg["temperature"]
    d = torch.cdist(qxy, gxy)
    pos = d <= cfg["positive_radius_m"]
    keep = pos | (d >= cfg["negative_radius_m"])

    def nce(z, pos, keep):
        return (
            torch.logsumexp(z.masked_fill(~keep, -torch.inf), 1)
            - torch.logsumexp(z.masked_fill(~pos, -torch.inf), 1)
        ).mean()

    return (nce(z, pos, keep) + nce(z[:, :b].T, pos[:, :b].T, keep[:, :b].T)) / 2


def autocast(cfg):
    on = cfg["amp"] and cfg["device"].startswith("cuda")
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=on)


def zone_mask(g, y_lo, y_hi, device):
    """(1,1,H,W) map-pixel mask: 1 where the row's y lies in [y_lo, y_hi]."""
    y = g.ymax - (torch.arange(g.height, device=device, dtype=torch.float32) + 0.5) * g.gy
    rows = ((y >= y_lo) & (y <= y_hi)).float()
    return rows.view(1, 1, -1, 1).expand(1, 1, g.height, g.width).contiguous()


def block_zone(feats, zone, padded_hw):
    """Detach map features inside the zone so panorama-based losses cannot
    shape them (the shading loss still uses the undetached features)."""
    out = []
    for f in feats:
        s = padded_hw[0] // f.shape[-2]
        z = F.max_pool2d(zone, s) if s > 1 else zone
        out.append(torch.where(z.to(torch.bool), f.detach(), f))
    return out


def train_step(model, map_img, g, panos, xy, cfg, gen, augment=True, skyline=None, zone=None):
    dev = cfg["device"]
    k, flip = 0, False
    if augment and cfg["dihedral_aug"]:
        k = int(torch.randint(4, (1,), generator=gen))
        flip = bool(torch.randint(2, (1,), generator=gen))
    near = near_points(xy, g, cfg, gen)
    gxy = torch.cat([xy, near])
    m, uv = dihedral(map_img, to_pixels(g, gxy).to(map_img.device), k, flip)
    if augment and cfg.get("map_aug", False):
        m = augment_map(m, gen)
    real = m.shape[-2:]
    m, _ = pad_map(m)
    if zone is not None:
        zone, _ = dihedral(zone, uv[:1], k, flip)
        zone, _ = pad_map(zone)
    p = pano_dihedral(panos, k, flip, cfg).to(dev, non_blocking=True)
    with autocast(cfg):
        feats = model.map_features(m.to(dev))
        used = feats if zone is None else block_zone(feats, zone.to(dev), m.shape[-2:])
        gal = model.map_desc(used, uv.to(dev), m.shape[-2:], real).float()
        q = model.pano(p).float()
    loss = info_nce(q, gal, xy.to(dev), gxy.to(dev), cfg)
    if hasattr(model, "aux_loss") and cfg.get("shading_weight", 0) > 0:
        loss = loss + cfg["shading_weight"] * model.aux_loss(feats, m, real, k, flip)
    if hasattr(model, "geometry_loss") and cfg.get("geometry_weight", 0) > 0:
        loss = loss + cfg["geometry_weight"] * model.geometry_loss(len(xy))
    if skyline is not None and cfg.get("skyline_weight", 0) > 0:
        sky = pano_dihedral(skyline, k, flip, cfg).to(dev)
        loss = loss + cfg["skyline_weight"] * model.skyline_loss(len(xy), sky)
    return loss


def build_optimizer(model, cfg, steps):
    def is_backbone(n):
        return bool({"pano_net", "map_net"} & set(n.split(".")))

    back = [p for n, p in model.named_parameters() if is_backbone(n)]
    rest = [p for n, p in model.named_parameters() if not is_backbone(n)]
    opt = torch.optim.AdamW(
        [
            {"params": back, "lr": cfg["learning_rate"] * cfg["backbone_lr_scale"]},
            {"params": rest, "lr": cfg["learning_rate"]},
        ],
        weight_decay=cfg["weight_decay"],
    )
    warm = max(1, int(cfg["warmup_epochs"] * steps / max(1, cfg["epochs"])))

    def f(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm))))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)


def train(cfg, resume=None, smoke=False):
    out = Path(cfg["output_dir"])
    root = Path(cfg["data_root"])
    prep = out / "prepare.json"
    if not prep.exists():
        raise ValueError("Run prepare first")
    p = json.loads(prep.read_text())
    stored = {**{"val_band": "top"}, **p["split_keys"]}
    stored["val_band"] = stored["val_band"] or "top"
    if stored != split_keys(cfg):
        raise ValueError("Split settings changed; run prepare again")
    rows = read_rows(out / "train.csv")
    if excluded_ids(cfg) & {r["panorama_id"] for r in rows}:
        raise ValueError("Excluded panoramas in train.csv; run prepare again")
    val = read_rows(out / "val.csv")
    if smoke:
        rows, val = rows[:16], val[:8]
    dev = cfg["device"]
    g = geometry(root, "train", cfg)
    map_img = load_map(root, "train", cfg.get("per_map_norm", False)).to(dev)
    zone = None
    margin = cfg.get("val_zone_margin_m")
    if margin is not None and "val_y_range" in p:
        lo, hi = p["val_y_range"]
        zone = zone_mask(g, lo - margin, hi + margin, dev)
        frac = zone.mean().item()
        print(
            f"no-supervision zone: y {lo - margin:.0f}..{hi + margin:.0f} m ({100 * frac:.0f}% of the map): "
            "panorama losses cannot shape the map there; validation terrain comes from shading only",
            flush=True,
        )
    xy_all = torch.tensor([[r["x"], r["y"]] for r in rows], dtype=torch.float32)
    use_sky = cfg.get("skyline_weight", 0) > 0 and cfg.get("model") == "horizon"
    ds = Panos(
        cfg,
        "train",
        [r["panorama_id"] for r in rows],
        augment=cfg["photometric_aug"],
        skyline_cols=cfg["geo_cols"] if use_sky else 0,
    )
    rng = np.random.default_rng(cfg["seed"])
    steps_per_epoch = len(group_batches(xy_all.numpy(), cfg, np.random.default_rng(0)))
    epochs = 1 if smoke else cfg["epochs"]
    model = make_model(cfg, cfg["pretrained"] and not resume).to(dev)
    opt, sched = build_optimizer(model, cfg, steps_per_epoch * epochs)
    start, best = 0, float("inf")
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best = ck["epoch"] + 1, ck["best"]
        rng = np.random.default_rng(cfg["seed"] + start)
    elif (out / "last.pt").exists() and not smoke:
        raise ValueError("Checkpoint exists; use --resume or a new --output-dir")
    if cfg.get("init_checkpoint") and not resume:
        # Warm start (e.g. from a trained horizon model before render-and-compare
        # was added): load matching weights, new modules keep their init.
        sd = torch.load(cfg["init_checkpoint"], map_location="cpu", weights_only=False)["model"]
        own = model.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in sd]
        model.load_state_dict(sd, strict=False)
        print(f"init from {cfg['init_checkpoint']}: {len(sd)} tensors loaded, {len(missing)} new", flush=True)
    gen = torch.Generator().manual_seed(cfg["seed"] + start)
    for epoch in range(start, epochs):
        model.train()
        batches = group_batches(xy_all.numpy(), cfg, rng)
        if smoke:
            batches = batches[:2]
        dl = DataLoader(
            ds,
            batch_sampler=batches,
            num_workers=cfg["workers"],
            pin_memory=dev.startswith("cuda"),
            persistent_workers=False,
        )
        losses, t0 = [], time.time()
        for step, (batch, bidx) in enumerate(zip(dl, batches)):
            panos, sky = batch if isinstance(batch, (list, tuple)) else (batch, None)
            loss = train_step(model, map_img, g, panos, xy_all[bidx], cfg, gen, skyline=sky, zone=zone)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if step % 20 == 0:
                el = time.time() - t0
                print(
                    f"epoch={epoch} step={step}/{len(batches)} loss={loss.item():.4f} "
                    f"{el / (step + 1):.2f}s/step",
                    flush=True,
                )
        result = None
        last = epoch == epochs - 1
        if smoke or last or (epoch + 1) % cfg["eval_every"] == 0:
            result = evaluate(model, root, val, cfg, "smoke" if smoke else "validation")
        score = result["competition_score_per_10000"] if result else None
        improved = score is not None and score < best
        if improved:
            best = score
        ck = {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "epoch": epoch,
            "best": best,
            "config": cfg,
        }
        torch.save(ck, out / "checkpoint.tmp")
        (out / "checkpoint.tmp").replace(out / "last.pt")
        if improved:
            torch.save(ck, out / "checkpoint.tmp")
            (out / "checkpoint.tmp").replace(out / "best.pt")
        with open(out / "history.jsonl", "a") as f:
            f.write(json.dumps({"epoch": epoch, "loss": float(np.mean(losses)), "seconds": time.time() - t0, "validation": result}) + "\n")
        print(f"epoch={epoch} loss={np.mean(losses):.4f} time={time.time() - t0:.0f}s best={best}", flush=True)


# ----------------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------------


class MapIndex:
    """Map features for one map, ready to describe arbitrary points."""

    def __init__(self, model, root, part, cfg):
        self.model, self.cfg = model, cfg
        self.g = geometry(root, part, cfg)
        m = load_map(root, part, cfg.get("per_map_norm", False))
        self.real = m.shape[-2:]
        m, _ = pad_map(m)
        self.padded = m.shape[-2:]
        with torch.no_grad(), autocast(cfg):
            self.feats = model.map_features(m.to(cfg["device"]), tile=cfg.get("map_tile"))

    @torch.no_grad()
    def render(self, xy):
        """Rendered geometry panoramas (N, 3, rows, cols) at metre positions xy."""
        uv = to_pixels(self.g, xy).to(self.cfg["device"])
        return self.model.render(self.feats, uv, self.padded, self.real)

    @torch.no_grad()
    def describe(self, xy):
        out = []
        dev, b = self.cfg["device"], self.cfg["candidate_batch"]
        uv = to_pixels(self.g, xy)
        for s in range(0, len(uv), b):
            with autocast(self.cfg):
                out.append(self.model.map_desc(self.feats, uv[s : s + b].to(dev), self.padded, self.real).half())
        return torch.cat(out)


def spread_topk(sims, xy, k, min_sep):
    """Top-k candidates per query, skipping ones within min_sep of a better one."""
    idx = sims.topk(min(sims.shape[1], 8 * k), dim=1).indices.cpu().numpy()
    tops = np.empty((len(idx), k, 2))
    for i, row in enumerate(idx):
        pick = []
        for j in row:
            if all(np.hypot(*(xy[j] - xy[p])) >= min_sep for p in pick):
                pick.append(j)
                if len(pick) == k:
                    break
        pick += [pick[-1]] * (k - len(pick))
        tops[i] = xy[pick]
    return tops


def from_pixels(g, uv):
    return torch.stack([g.xmin + (uv[:, 0] + 0.5) * g.gx, g.ymax - (uv[:, 1] + 0.5) * g.gy], 1)


def geometry_refine(model, index, geo, pred, cfg, part):
    """Render-and-compare refinement (horizon model).

    1. Re-score fine grids around each coarse candidate by the discrepancy
       between the panorama's predicted geometry and the geometry rendered at
       each grid point (not by descriptor similarity).
    2. Gradient descent on the camera position itself through the
       differentiable renderer, keeping the best position seen.
    """
    g, dev = index.g, cfg["device"]
    lo = np.array([g.xmin + g.gx / 2, g.ymin + g.gy / 2])
    hi = np.array([g.xmax - g.gx / 2, g.ymax - g.gy / 2])
    qc = cfg["geometry_query_chunk"]
    for level, (radius, stride) in enumerate(cfg["refine_levels"]):
        # geometry_refine_topk=1 only sharpens the coarse top-1 guess; larger
        # values let the geometry score re-rank the coarse candidates.
        kt = cfg.get("geometry_refine_topk", pred["tops"].shape[1])
        cen = pred["tops"][:, :kt] if level == 0 else pred["xy"][:, None]
        for s in range(0, len(geo), qc):
            pts, uniq, inv = refine_points(cen[s : s + qc], radius, stride, lo, hi)
            gq = geo[s : s + qc].to(dev)
            rend = torch.cat([index.render(uniq[j : j + cfg["candidate_batch"]]) for j in range(0, len(uniq), cfg["candidate_batch"])])
            inv = torch.from_numpy(inv).to(dev)
            with torch.no_grad():
                sc = torch.stack([model.geometry_score(gq[i : i + 1].expand(inv.shape[1], -1, -1, -1), rend[inv[i]]) for i in range(len(gq))])
            pred["xy"][s : s + qc] = pts[np.arange(len(pts)), sc.argmin(1).cpu().numpy()]
        print(f"{part}: geometric refine level {level + 1} (+-{radius} m @ {stride} m) done", flush=True)
    steps = cfg.get("gradient_steps", 0)
    if steps:
        b = cfg["gradient_query_chunk"]
        for s in range(0, len(geo), b):
            gq = geo[s : s + b].to(dev)
            uv = to_pixels(g, pred["xy"][s : s + b]).to(dev).requires_grad_(True)
            opt = torch.optim.Adam([uv], lr=cfg["gradient_lr_px"])
            best_uv = uv.detach().clone()
            best = torch.full((len(gq),), float("inf"), device=dev)
            with torch.enable_grad():
                for _ in range(steps + 1):
                    d = model.geometry_score(gq, model.render(index.feats, uv, index.padded, index.real))
                    better = d.detach() < best
                    best = torch.where(better, d.detach(), best)
                    best_uv[better] = uv.detach()[better]
                    opt.zero_grad()
                    d.sum().backward()
                    opt.step()
                    with torch.no_grad():
                        uv[:, 0].clamp_(0, index.real[1] - 1)
                        uv[:, 1].clamp_(0, index.real[0] - 1)
            pred["xy"][s : s + b] = from_pixels(g, best_uv.cpu()).numpy()
        print(f"{part}: gradient refinement ({steps} steps) done", flush=True)
    return pred["xy"]


def adapt_to_map(model, root, part, cfg):
    """Label-free test-time adaptation: fine-tune the height network on this
    map's shading (no positions or panoramas involved). Changes the
    in-memory model only."""
    steps = cfg.get("adapt_steps", 0)
    if not steps or part not in cfg.get("adapt_parts", ["test"]) or not hasattr(model, "height"):
        return
    dev = cfg["device"]
    m = load_map(root, part, cfg.get("per_map_norm", False))
    real = m.shape[-2:]
    m, _ = pad_map(m)
    m = m.to(dev)
    model.eval()  # keep BatchNorm statistics fixed
    opt = torch.optim.AdamW(model.height.parameters(), lr=cfg.get("adapt_lr", 1e-4), weight_decay=0)
    t0 = time.time()
    with torch.enable_grad():
        for s in range(steps):
            with autocast(cfg):
                feats = model.map_features(m)
            loss = model.aux_loss(feats, m, real, 0, False)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.height.parameters(), 5)
            opt.step()
            if s % 25 == 0 or s == steps - 1:
                print(f"{part}: adapt step {s}: shading correlation {1 - loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)


@torch.no_grad()
def search(model, root, part, ids, cfg, refine=True):
    model.eval()
    dev = cfg["device"]
    t0 = time.time()
    adapt_to_map(model, root, part, cfg)
    index = MapIndex(model, root, part, cfg)
    g = index.g
    centres = np.asarray(grid(g, cfg["search_stride_m"]))
    print(f"{part}: describing {len(centres):,} grid points at {cfg['search_stride_m']} m", flush=True)
    gal = index.describe(centres)
    print(f"{part}: map indexed in {time.time() - t0:.0f}s", flush=True)
    dl = DataLoader(Panos(cfg, part, ids), batch_size=cfg["eval_batch_size"], num_workers=cfg["workers"])
    geometric = refine and cfg.get("refine_mode") == "geometry" and hasattr(model, "geometry_score")
    qs, geos = [], []
    for step, p in enumerate(dl):
        with autocast(cfg):
            if geometric:
                d, geo = model.pano_with_geometry(p.to(dev))
                geos.append(geo.half().cpu())
            else:
                d = model.pano(p.to(dev))
            qs.append(d.half())
        if step % 20 == 0:
            print(f"{part}: queries {min(len(ids), (step + 1) * cfg['eval_batch_size'])}/{len(ids)}", flush=True)
    q = torch.cat(qs)
    # Hubness correction (CSLS, Conneau et al. 2018): a map point that is
    # similar to many panoramas gets its score lowered by its mean similarity
    # to its csls_k most similar panoramas. Uses only the (unlabelled) query
    # descriptors, so it is valid on the test set too.
    hub = torch.zeros(len(gal), device=dev)
    kc = min(cfg.get("csls_k", 0), len(q))
    if kc > 0:
        for s in range(0, len(gal), 4096):
            hub[s : s + 4096] = (gal[s : s + 4096] @ q.T).float().topk(kc, dim=1).values.mean(1)
        print(f"{part}: hub correction applied (csls_k={kc})", flush=True)
    k = cfg["topk"]
    tops = []
    for s in range(0, len(q), cfg["eval_batch_size"]):
        sims = (q[s : s + cfg["eval_batch_size"]] @ gal.T).float() - 0.5 * hub
        tops.append(spread_topk(sims, centres, k, 2 * cfg["search_stride_m"]))
    del gal
    tops = np.concatenate(tops)
    pred = tops[:, 0].copy()
    if geometric:
        pred = geometry_refine(model, index, torch.cat(geos), {"tops": tops, "xy": pred}, cfg, part)
    elif refine and cfg["refine_levels"]:
        lo = np.array([g.xmin + g.gx / 2, g.ymin + g.gy / 2])
        hi = np.array([g.xmax - g.gx / 2, g.ymax - g.gy / 2])
        for level, (radius, stride) in enumerate(cfg["refine_levels"]):
            cen = tops if level == 0 else pred[:, None]
            for s in range(0, len(q), 256):
                pts, uniq, inv = refine_points(cen[s : s + 256], radius, stride, lo, hi)
                d = index.describe(uniq)
                inv = torch.from_numpy(inv).to(dev)
                sc = (d[inv].float() @ q[s : s + 256, :, None].float()).squeeze(-1)
                pred[s : s + 256] = pts[np.arange(len(pts)), sc.argmax(1).cpu().numpy()]
            print(f"{part}: refine level {level + 1} (+-{radius} m @ {stride} m) done", flush=True)
    print(f"{part}: search finished in {time.time() - t0:.0f}s", flush=True)
    return pred, tops, centres


def skyline_type(raw):
    """'enclosed' (no flat far horizon or at most one distinct skyline peak:
    smooth slopes all round, the hardest case) or 'open'."""
    sky = skyline_from_pano(raw, 512)
    sky = np.where(np.isfinite(sky), sky, 0.0)
    k = 15
    pad = np.concatenate([sky[-k:], sky, sky[:k]])
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
    peaks = int(((sky == win.max(1)) & (sky - win.min(1) > 1.0)).sum())
    flat = float((sky < 0.3).mean())
    return "enclosed" if (flat == 0.0 or peaks <= 1) else "open"


def breakdown(ids, pred, truth, cfg):
    arr_path, meta_path = cache_paths(cfg, "train")
    pos = {i: n for n, i in enumerate(json.loads(meta_path.read_text())["ids"])}
    arr = np.load(arr_path, mmap_mode="r")
    kinds = np.array([skyline_type(np.asarray(arr[pos[i]])) for i in ids])
    err = np.linalg.norm(pred - truth, axis=1)
    out = {}
    for kind in ["enclosed", "open"]:
        sel = kinds == kind
        if sel.any():
            e = err[sel]
            out[kind] = {
                "n": int(sel.sum()),
                "competition_score_per_10000": float(competition_penalty(e).mean() * 10000),
                "median_m": float(np.median(e)),
                "within_100m": float((e <= 100).mean()),
                "within_1000m": float((e <= 1000).mean()),
            }
    return out


def evaluate(model, root, rows, cfg, name="validation", refine=True):
    ids = [r["panorama_id"] for r in rows]
    truth = np.array([[r["x"], r["y"]] for r in rows])
    pred, tops, centres = search(model, root, "train", ids, cfg, refine)
    result = metrics(pred, truth, tops, centres, cfg)
    result["coarse_only"] = metrics(tops[:, 0], truth, tops, centres, cfg)["success_rates"]
    result["by_skyline_type"] = breakdown(ids, pred, truth, cfg)
    out = Path(cfg["output_dir"])
    dump(out / f"{name}_metrics.json", result)
    write_csv(out / f"{name}_predictions.csv", [{"panorama_id": i, "x": float(p[0]), "y": float(p[1])} for i, p in zip(ids, pred)])
    visualise(root, truth, pred, cfg, out / f"{name}_map.png")
    print(json.dumps({k: result[k] for k in ["competition_score_per_10000", "median_m", "success_rates", "retrieval_recall", "by_skyline_type"]}, indent=2), flush=True)
    return result


# ----------------------------------------------------------------------------
# Benchmark (no dataset needed)
# ----------------------------------------------------------------------------


def benchmark(cfg, steps, train_n=8037, val_n=2162, test_n=10000):
    """Time training steps and map search on synthetic inputs of the real sizes."""
    dev = cfg["device"]
    from geometry import Geometry

    g = Geometry(-3990, 3980, -9855, 9855, 1594, 3942)
    gt = Geometry(-5310, 5370, -26990, 26980, 2136, 10794)
    model = make_model(cfg, False).to(dev)
    opt, _ = build_optimizer(model, cfg, 1000)
    gen = torch.Generator().manual_seed(0)
    b = cfg["batch_size"]
    map_img = torch.randn(1, 1, g.height, g.width, device=dev)
    times = []
    for i in range(steps + 2):
        panos = torch.randn(b, 1, cfg["pano_height"], cfg["pano_width"])
        xy = torch.stack([torch.empty(b).uniform_(-3000, 3000), torch.empty(b).uniform_(-9000, 9000)], 1)
        sync(dev)
        t = time.time()
        loss = train_step(model, map_img, g, panos, xy, cfg, gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sync(dev)
        if i >= 2:  # skip warm-up
            times.append(time.time() - t)
        print(f"train step {i}: {time.time() - t:.2f}s", flush=True)
    step_s = float(np.median(times))
    model.eval()
    res = {}
    with torch.inference_mode():
        for name, gg, nq in [("val(train map)", g, val_n), ("test", gt, test_n)]:
            m = torch.randn(1, 1, gg.height, gg.width)
            sync(dev)
            t = time.time()
            with autocast(cfg):
                feats = model.map_features(pad_map(m)[0].to(dev), tile=cfg["map_tile"])
            sync(dev)
            t_map = time.time() - t
            n = 4 * cfg["candidate_batch"]
            uv = torch.rand(n, 2) * torch.tensor([gg.width, gg.height])
            pp = pad_map(m)[0].shape[-2:]
            t = time.time()
            for s in range(0, n, cfg["candidate_batch"]):
                with autocast(cfg):
                    model.map_desc(feats, uv[s : s + cfg["candidate_batch"]].to(dev), pp, (gg.height, gg.width))
            sync(dev)
            per_pt = (time.time() - t) / n
            p = torch.randn(cfg["eval_batch_size"], 1, cfg["pano_height"], cfg["pano_width"]).to(dev)
            t = time.time()
            with autocast(cfg):
                model.pano(p)
            sync(dev)
            per_q = (time.time() - t) / len(p)
            grid_n = len(grid(gg, cfg["search_stride_m"]))
            refine_n = nq * sum(
                (len(range(-int(r // s), int(r // s) + 1)) ** 2) * (cfg["topk"] if i == 0 else 1)
                for i, (r, s) in enumerate(cfg["refine_levels"])
            )
            total = t_map + per_pt * (grid_n + refine_n) + per_q * nq
            res[name] = {
                "map_cnn_s": round(t_map, 1),
                "grid_points": grid_n,
                "refine_points": refine_n,
                "ms_per_point": round(per_pt * 1e3, 3),
                "ms_per_query": round(per_q * 1e3, 2),
                "search_total_min": round(total / 60, 1),
            }
    batches = math.ceil(train_n / b)
    epoch_s = batches * step_s
    report = {
        "device": dev,
        "batch_size": b,
        "s_per_step": round(step_s, 3),
        "steps_per_epoch": batches,
        "train_min_per_epoch": round(epoch_s / 60, 1),
        "search": res,
        "full_run_hours": round(
            (cfg["epochs"] * epoch_s + (cfg["epochs"] // cfg["eval_every"]) * res["val(train map)"]["search_total_min"] * 60) / 3600,
            2,
        ),
    }
    print(json.dumps(report, indent=2), flush=True)
    return report


def sync(dev):
    if dev.startswith("cuda"):
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["prepare", "train", "smoke", "validate", "infer", "benchmark"])
    ap.add_argument("--config", default="configs/polar.json")
    ap.add_argument("--data-root")
    ap.add_argument("--output-dir")
    ap.add_argument("--device", help="auto, cpu, mps, cuda or cuda:N")
    ap.add_argument("--checkpoint")
    ap.add_argument("--resume")
    ap.add_argument("--steps", type=int, default=5, help="benchmark: timed training steps")
    ap.add_argument(
        "--split",
        choices=["val", "train"],
        default="val",
        help="validate: 'train' scores 2000 random training panoramas (overfitting check)",
    )
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON", help="override config values")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for kv in a.set:
        k, v = kv.split("=", 1)
        if k not in cfg:
            raise ValueError(f"Unknown config key {k}")
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            # Plain words (e.g. refine_mode=descriptor) are strings: shells and
            # Run:ai often strip the quotes JSON would need.
            cfg[k] = v
    for k in ["data_root", "output_dir", "device"]:
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if cfg["device"] == "auto":
        cfg["device"] = (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
    print(f"Using device: {cfg['device']}", flush=True)
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if a.command == "benchmark":
        benchmark(cfg, a.steps)
        return
    for k in ["data_root", "output_dir"]:
        cfg[k] = str(Path(cfg[k]).expanduser().resolve())
    if Path(cfg["data_root"]) in [Path(cfg["output_dir"]), *Path(cfg["output_dir"]).parents]:
        raise ValueError("output_dir must be outside the data directory")
    root = Path(cfg["data_root"])
    if a.command == "prepare":
        prepare(cfg)
        return
    if a.command in ["train", "smoke"]:
        train(cfg, a.resume, a.command == "smoke")
        return
    path = Path(a.checkpoint or Path(cfg["output_dir"]) / "best.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for k in ["model", "bins", "radii", "r_min_m", "r_max_m", "pano_width", "pano_height", "bin_dim", "head_dim", "map_feat_dim", "pano_clockwise", "geo_rows", "geo_cols"]:
        if ck["config"].get(k) != cfg.get(k):
            raise ValueError(f"Checkpoint config mismatch: {k}")
    if bool(ck["config"].get("per_map_norm", False)) != bool(cfg.get("per_map_norm", False)):
        raise ValueError(
            "Checkpoint was trained with per_map_norm="
            f"{bool(ck['config'].get('per_map_norm', False))}; pass --set per_map_norm="
            f"{str(bool(ck['config'].get('per_map_norm', False))).lower()}"
        )
    model = make_model(cfg).to(cfg["device"])
    model.load_state_dict(ck["model"])
    if a.command == "validate":
        rows = read_rows(Path(cfg["output_dir"]) / f"{a.split}.csv")
        if a.split == "train":
            rows = random.Random(0).sample(rows, min(2000, len(rows)))
        evaluate(model, root, rows, cfg, "validation" if a.split == "val" else "train_check")
        return
    ids = sorted(files(root, "test"))
    pred, _, _ = search(model, root, "test", ids, cfg)
    out = Path(cfg["output_dir"])
    sub = out / "test_submission.json"
    dump(sub, {i: {"x": float(p[0]), "y": float(p[1])} for i, p in zip(ids, pred)})
    validate_submission(sub, root / "test/panoramas")
    dump(out / "test_submission.provenance.json", {"checkpoint_sha256": digest(path), "config": cfg, "n": len(ids)})
    print(f"Submission JSON: {sub}", flush=True)


if __name__ == "__main__":
    main()
