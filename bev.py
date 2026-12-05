#!/usr/bin/env python3
"""Dense bird's-eye-view (BEV) correlation localiser (critique R1).

OrienterNet / Censible-style metric localisation adapted to this data:

  1. Panorama -> features: a ResNet-18 + FPN on the ground band of the
     panorama (half resolution, 3456 x 184 px: from just above the horizon
     to the bottom row, ~8 m from the camera), circular padding in azimuth.
  2. Lift to a polar BEV: each image row is spread over K log-spaced range
     bins (8-256 m) with a learned depth distribution whose prior is the
     flat-ground geometry of a level camera 2.5 m above ground
     (range = 2.5 / tan(depression)). Learning the distribution lets slopes
     and occlusion move features to the right range.
  3. Polar -> Cartesian: resample onto a north-up 65 x 65 grid of 5 m cells
     (+/-160 m) around the camera. North is known (centre column), so no
     rotation search is needed. A small head gives BEV features + confidence.
  4. Map -> features: a U-Net over the (per-map normalised) 5 m/px map.
  5. Matching: the BEV template is correlated with the map features at every
     position (FFT over the whole map at inference). Training uses a
     softmax over all positions in a ~800 m map crop around the truth, i.e.
     the network is trained to make the true position win against every
     nearby alternative (exactly the coarse-to-5 m problem the score rewards).

Commands:
  python bev.py cache    --data-root DATA --out RUN                 # half-res ground-band cache
  python bev.py train    --data-root DATA --out RUN --split-dir SPLIT
  python bev.py validate --data-root DATA --out RUN --split-dir SPLIT
  python bev.py infer    --data-root DATA --out RUN                 # test_submission.json
SPLIT is a folder with train.csv / val.csv (e.g. a polar.py run folder with
val_band "middle"); validation panoramas are searched over the WHOLE
training map, like the test set.

Architectures (--arch):
  cnn   ResNet-18 + FPN panorama encoder and a U-Net map encoder (original).
  dino  Frozen DINOv2 on both panorama and map with light trainable heads;
        the panorama features are FiLM-conditioned on the sun direction
        measured from the sun disc in each panorama (the map is always lit
        from azimuth 90 deg, elevation 20 deg). The map head is deliberately
        small so it cannot memorise the one training map.

Search-time rules taken from the data: no panorama lies within ~500 m of a
map border (--border-m), and validation can add the test map as a
distractor (--val-distractor) so false matches on an unseen region are
measured, not guessed.
"""
import argparse
import copy
import csv
import json
import math
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

Image.MAX_IMAGE_PIXELS = None
RES = 5.0
CAM_H = 2.5
PW, PH_FULL = 3456, 353  # half-resolution panorama (north at the centre column)
ROW0, ROW1 = 168, 352  # ground band rows kept (horizon at 176.5)
BAND_H = ROW1 - ROW0  # 184
G = 65  # BEV grid cells (5 m): +/-160 m
K = 48  # polar range bins
R_MIN, R_MAX = 8.0, 256.0
MAP_LIGHT_AZ = 90.0  # the map's fixed illumination azimuth (degrees, clockwise from north)
# North-south mirror of a panorama: azimuth t -> 180 - t (column j takes column PW/2 - 1 - j).
MIRROR_COLS = (PW // 2 - 1 - np.arange(PW)) % PW


# ============================================================ data


def _load_band(args):
    path = args
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((PW, PH_FULL), Image.Resampling.BOX))
    return a[ROW0:ROW1]


def cache_panoramas(pano_dir, dest_stem, workers):
    """Half-resolution ground bands of every PNG in pano_dir -> dest_stem.npy/.json."""
    files = sorted(Path(pano_dir).glob("*.png"))
    ids = [p.name for p in files]
    dest_stem = Path(dest_stem)
    dest_stem.parent.mkdir(parents=True, exist_ok=True)
    meta = dest_stem.with_suffix(".json")
    if meta.exists() and json.loads(meta.read_text()).get("ids") == ids:
        print(f"{dest_stem.name}: band cache up to date", flush=True)
        return
    arr = np.lib.format.open_memmap(dest_stem.with_suffix(".npy"), "w+", np.uint8, (len(ids), BAND_H, PW))
    t0 = time.time()
    with ProcessPoolExecutor(max(1, workers)) as ex:
        for i, a in enumerate(ex.map(_load_band, files, chunksize=16)):
            arr[i] = a
            if i % 1000 == 0:
                print(f"{dest_stem.name}: {i + 1}/{len(ids)} ({time.time() - t0:.0f}s)", flush=True)
    arr.flush()
    meta.write_text(json.dumps({"ids": ids}))


def build_cache(root, out, part, workers):
    cache_panoramas(Path(root) / part / "panoramas", Path(out) / "cache" / f"{part}_band", workers)
    cache_sun(Path(root) / part / "panoramas", Path(out) / "cache" / f"{part}_band", workers)


SUN_MIN_PX = 8  # smallest saturated blob accepted as the sun disc (full-res pixels)


def _sun_of(path):
    """Sun azimuth/elevation from the saturated sun disc in the sky of a
    full-resolution panorama: [az_deg, el_deg, found]."""
    from scipy import ndimage

    with Image.open(path) as im:
        a = np.asarray(im.convert("L"))
    H, W = a.shape
    lab, n = ndimage.label(a[: H // 2 - 4] >= 250)
    if n:
        sizes = ndimage.sum(np.ones(lab.shape), lab, range(1, n + 1))
        k = int(np.argmax(sizes))
        if sizes[k] >= SUN_MIN_PX:
            r, c = ndimage.center_of_mass(lab == k + 1)
            return [float(((c + 0.5 - W / 2) * 360 / W) % 360), float((H / 2 - (r + 0.5)) * 360 / W), 1.0]
    return [0.0, 0.0, 0.0]


def sun_path(cache_stem):
    return Path(str(cache_stem) + "_sun.json")


def cache_sun(pano_dir, cache_stem, workers):
    """Per-panorama sun direction -> <cache_stem>_sun.json (skipped when up to date)."""
    pano_dir = Path(pano_dir)
    if not pano_dir.exists():
        return
    files = sorted(pano_dir.glob("*.png"))
    ids = [p.name for p in files]
    dest = sun_path(cache_stem)
    if dest.exists() and json.loads(dest.read_text()).get("ids") == ids:
        return
    t0 = time.time()
    with ProcessPoolExecutor(max(1, workers)) as ex:
        sun = list(ex.map(_sun_of, files, chunksize=16))
    found = sum(s[2] for s in sun)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"ids": ids, "sun": sun}))
    print(f"{Path(cache_stem).name}: sun disc found in {found:.0f}/{len(ids)} panoramas ({time.time() - t0:.0f}s)", flush=True)


def load_sun(cache_stem):
    p = sun_path(cache_stem)
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return dict(zip(d["ids"], d["sun"]))


def sun_vec(sun, mirror=False):
    """Conditioning vector: sun azimuth relative to the map light (cos, sin),
    elevation / 20 deg, found flag. Zeros when the disc was not found."""
    if not sun or not sun[2]:
        return [0.0, 0.0, 0.0, 0.0]
    az, el = sun[0], sun[1]
    if mirror:
        az = 180.0 - az
    rel = math.radians(az - MAP_LIGHT_AZ)
    return [math.cos(rel), math.sin(rel), el / 20.0, 1.0]


def file_sha(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def write_run_config(a, sources, tag, init):
    """Everything needed to compare runs later: settings, code version, data."""
    cfg = {
        "tag": tag,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bev_py_sha256": file_sha(__file__),
        "init_checkpoint": str(init) if init else None,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "sources": [{"name": s_.name, "panoramas": len(s_.rows), "weight": s_.weight} for s_ in sources],
        "device": a.device,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"{tag}_run_config.json").write_text(json.dumps(cfg, indent=2))


def band_descriptors(band):
    """Cheap per-panorama lighting descriptors from a cached uint8 band:
    terrain brightness, side-lighting strength and direction (first harmonic
    of brightness just below the horizon, clockwise degrees from north)."""
    a = np.asarray(band, np.float32)
    h0 = int(round(PH_FULL / 2 - ROW0)) + 2
    strip = a[h0 : h0 + 8].mean(0)
    nb = 288  # 3456 / 12 columns per bin
    lit = strip.reshape(nb, -1).mean(1)
    ang = 2 * np.pi * (np.arange(nb) + 0.5) / nb - np.pi  # column 0 is south (north at centre)
    c1 = (lit * np.exp(-1j * ang)).sum() / nb
    return {
        "terrain_brightness": float(a[h0:].mean()),
        "lit_strength": float(2 * abs(c1) / max(lit.mean(), 1e-6)),
        "lit_azimuth_deg": float(np.degrees(np.angle(c1)) % 360),
    }


def region_cache_stem(out, region):
    return Path(out) / "cache" / "regions" / Path(region).name


def read_rows(path):
    with open(path, newline="") as f:
        return [(r["panorama_id"], float(r["x"]), float(r["y"])) for r in csv.DictReader(f)]


def map_bounds(root, part):
    return json.loads((Path(root) / part / "map" / f"{part}_map_metadata.json").read_text())["bounds_metres"]


def load_map(root, part):
    a = np.asarray(Image.open(Path(root) / part / "map/map.png").convert("L"), np.float32)
    med = np.median(a)
    q1, q3 = np.percentile(a, [25, 75])
    return ((a - med) / max((q3 - q1) / 1.349, 1e-3)).astype(np.float32)


def renorm(a):
    """The per-map normalisation of load_map (median / IQR) on an array."""
    q1, q3 = np.percentile(a, [25, 75])
    return ((a - np.median(a)) / max((q3 - q1) / 1.349, 1e-3)).astype(np.float32)


def degrade_map(m, blur=0.0, gamma=1.0):
    """A smoother / re-toned copy of a normalised map, renormalised: Gaussian
    blur (sigma in pixels) removes fine terrain detail, a tone curve (gamma
    on a sigmoid scale) changes the brightness distribution. The test map is
    smoother than the training map (gradient energy 2.35 SD lower after
    normalisation), so this is the shift to cover."""
    from scipy import ndimage

    x = m.astype(np.float32)
    if blur > 0:
        x = ndimage.gaussian_filter(x, blur, mode="nearest")
    if gamma != 1.0:
        x = renorm(x)
        u = 1 / (1 + np.exp(-x))
        x = np.log(u**gamma) - np.log1p(-(u**gamma) + 1e-6)
    return renorm(x)


def gradient_energy(m, margin=100):
    gy, gx = np.gradient(m[margin:-margin, margin:-margin])
    return float((gx**2 + gy**2).mean())


def parse_variants(spec):
    """'b1,b2,b1.5g0.7,g1.4' -> [(blur, gamma), ...]."""
    out = []
    for item in [s for s in (spec or "").split(",") if s.strip()]:
        b = re.search(r"b([0-9.]+)", item)
        g = re.search(r"g([0-9.]+)", item)
        out.append((float(b.group(1)) if b else 0.0, float(g.group(1)) if g else 1.0))
    return out


_TESTLIKE = {}


def testlike_map(root):
    """The training map degraded to look like the test map, for an honest
    proxy validation (validation panoramas, known positions, but a map whose
    texture statistics match the unseen test region). Uses only the test
    map's unlabelled pixels: the blur is chosen so the gradient energy
    matches, then values are quantile-mapped to the test map's distribution."""
    key = str(root)
    if key in _TESTLIKE:
        return _TESTLIKE[key]
    tr, te = load_map(root, "train"), load_map(root, "test")
    target = gradient_energy(te)
    lo, hi = 0.0, 6.0
    if gradient_energy(tr) <= target:
        sigma = 0.0
    else:
        for _ in range(18):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if gradient_energy(degrade_map(tr, mid)) > target else (lo, mid)
        sigma = (lo + hi) / 2
    x = degrade_map(tr, sigma)
    q = np.linspace(0, 1, 1001)
    x = renorm(np.interp(x, np.quantile(x, q), np.quantile(te, q)))
    print(f"test-like validation map: blur sigma {sigma:.2f} px; gradient energy train {gradient_energy(tr):.3f} -> {gradient_energy(x):.3f} (test map {target:.3f})", flush=True)
    _TESTLIKE[key] = x
    return x


class Source:
    """One map with its panoramas: the real training map, a generated region,
    or the test map with pseudo-labels."""

    def __init__(self, name, map_arr, bounds, cache_stem, rows, weight=1.0):
        self.name, self.map, self.bounds, self.rows, self.weight = name, map_arr, bounds, rows, weight
        meta = json.loads(Path(cache_stem).with_suffix(".json").read_text())
        pos = {p: i for i, p in enumerate(meta["ids"])}
        self.rows = [r for r in rows if r[0] in pos]
        self.idx = [pos[r[0]] for r in self.rows]
        self.npy = Path(cache_stem).with_suffix(".npy")
        self.sun = load_sun(cache_stem)
        self.mirror = False
        self.stack = None  # model input map stack (C,H,W), set by train()

    def subset(self, picks):
        s_ = copy.copy(self)
        s_.rows = [self.rows[k] for k in picks]
        s_.idx = [self.idx[k] for k in picks]
        return s_

    def mirrored(self, weight):
        """North-south mirror of this source: map rows flipped, y mirrored,
        panoramas mirrored in azimuth (t -> 180 - t) at load time. The map's
        east light stays east, so lighting stays physically consistent."""
        s_ = copy.copy(self)
        b = self.bounds
        s_.name, s_.mirror, s_.weight, s_.stack = self.name + "_mirror", True, weight, None
        s_.map = None if self.map is None else np.ascontiguousarray(self.map[::-1])
        s_.rows = [(p, x, b["ymin"] + b["ymax"] - y) for p, x, y in self.rows]
        return s_


def augment_pano(x):
    """Lighting varies between panoramas: exposure, gamma, side-light, noise."""
    # Ranges cover the test set's darker terrain and stronger side-lighting:
    # overall gain 0.30-1.35, side-light gradient up to full strength, and
    # sometimes an extra shadowed sector of 30-120 deg.
    r = np.random.rand(8)
    az = np.arange(PW) * 2 * np.pi / PW
    side = np.clip(1 + 1.0 * r[1] * np.cos(az - 2 * np.pi * r[2]), 0.05, None)
    gain = math.exp(-1.2 + 1.5 * r[0]) * side
    if r[5] < 0.3:
        c0, wdt = 2 * np.pi * r[6], np.radians(30 + 90 * r[7])
        d = np.abs((az - c0 + np.pi) % (2 * np.pi) - np.pi)
        gain = gain * (1 - (0.4 + 0.4 * r[7]) * np.clip(1.5 - d / (wdt / 2), 0, 1))
    x = np.clip(np.clip(x, 0, 1) ** math.exp(0.8 * (r[3] - 0.5)) * gain, 0, 1)
    return x + np.random.normal(0, 0.02 * r[4], x.shape)


class Bands(torch.utils.data.Dataset):
    """Panorama bands from one or more sources; returns (band, xy, source index)."""

    def __init__(self, sources, augment):
        self.sources = sources
        self.items = [(si, ci, r[1], r[2], r[0]) for si, s in enumerate(sources) for ci, r in zip(s.idx, s.rows)]
        self.augment = augment
        self.arrs = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        si, ci, x_, y_, pid = self.items[i]
        s_ = self.sources[si]
        if si not in self.arrs:
            self.arrs[si] = np.load(s_.npy, mmap_mode="r")
        x = np.asarray(self.arrs[si][ci], np.float32) / 255
        if s_.mirror:
            x = x[:, MIRROR_COLS]
        if self.augment:
            x = augment_pano(x)
        x = (x - x.mean()) / max(x.std(), 1e-3)
        sun = torch.tensor(sun_vec(s_.sun.get(pid), s_.mirror), dtype=torch.float32)
        return torch.from_numpy(x.astype(np.float32))[None], torch.tensor([x_, y_], dtype=torch.float32), si, i, sun

    def sample_weights(self):
        n = np.bincount([it[0] for it in self.items], minlength=len(self.sources)).astype(float)
        w = np.array([s.weight for s in self.sources]) / np.maximum(n, 1)
        return torch.tensor([w[it[0]] for it in self.items], dtype=torch.double)


def augment_crops(crops, gen):
    """Map appearance augmentation on standardised crops (B,1,h,w): tone curve,
    smooth large-scale brightness field, occasional blur, noise; then
    re-standardised. Teaches the map encoder not to rely on one region's look."""
    out = []
    for c in crops:
        r = torch.rand(5, generator=gen).tolist()
        u = torch.sigmoid(c).clamp(1e-4, 1 - 1e-4) ** math.exp((r[0] - 0.5) * 0.8)
        x = torch.logit(u)
        field = torch.randn(1, 1, 4, 4, generator=gen)
        x = x + 0.5 * r[1] * F.interpolate(field, size=x.shape[-2:], mode="bicubic", align_corners=False)[0]
        if r[2] < 0.3:
            x = F.avg_pool2d(x[None], 3, 1, 1, count_include_pad=False)[0]
        x = x + 0.08 * r[3] * torch.randn(x.shape, generator=gen)
        out.append((x - x.median()) / x.std().clamp_min(1e-6))
    return torch.stack(out)


def augment_crop_stack(crops, valids, gen):
    """Augment (B,C,h,w) map stacks: appearance augmentation on the raw map
    channel, channel dropout + noise on frozen-feature channels."""
    raw = augment_crops(crops[:, :1], gen)
    feat = crops[:, 1:]
    if feat.shape[1]:
        keep = (torch.rand(feat.shape[0], feat.shape[1], 1, 1, generator=gen) > 0.1).float() / 0.9
        feat = feat * keep + 0.05 * torch.randn(feat.shape, generator=gen)
    return torch.cat([raw, feat], 1) * valids


def real_source(a, part="train", rows=None, weight=1.0):
    root = Path(a.data_root)
    stem = Path(a.out) / "cache" / f"{part}_band"
    cache_sun(root / part / "panoramas", stem, a.workers)
    return Source(part, load_map(root, part), map_bounds(root, part), stem, rows, weight)


def region_sources(a):
    out = []
    for r in a.extra_regions or []:
        r = Path(r)
        if not (r / "train/labels.csv").exists():
            continue
        cache_panoramas(r / "train/panoramas", region_cache_stem(a.out, r), a.workers)
        cache_sun(r / "train/panoramas", region_cache_stem(a.out, r), a.workers)
        out.append(Source(r.name, load_map(r, "train"), map_bounds(r, "train"), region_cache_stem(a.out, r), read_rows(r / "train/labels.csv")))
    if out:
        share = a.extra_weight / len(out)
        for s_ in out:
            s_.weight = share
    return out


# ============================================================ model


def conv_bn(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def local_contrast(x, k=31):
    """Locally normalised panorama (mean/std over a k x k neighbourhood,
    circular in azimuth): shapes and edges without absolute brightness."""
    p = k // 2
    xp = F.pad(F.pad(x, (p, p, 0, 0), mode="circular"), (0, 0, p, p), mode="replicate")
    mu = F.avg_pool2d(xp, k, 1)
    var = (F.avg_pool2d(xp * xp, k, 1) - mu * mu).clamp_min(0)
    return (x - mu) / torch.sqrt(var + 0.01)


class PanoEncoder(nn.Module):
    """ResNet-18 trunk + FPN -> stride-4 features, circular in azimuth.
    in_ch=2 adds a local-contrast channel next to the (globally standardised) band."""

    def __init__(self, c=64, pretrained=True, in_ch=1):
        super().__init__()
        self.in_ch = in_ch
        net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        w = net.conv1.weight.sum(1, keepdim=True)
        net.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        with torch.no_grad():
            net.conv1.weight.copy_(w.repeat(1, in_ch, 1, 1) / in_ch)
        self.net = net
        self.l1, self.l2, self.l3 = nn.Conv2d(64, c, 1), nn.Conv2d(128, c, 1), nn.Conv2d(256, c, 1)
        self.out = conv_bn(c, c)

    def forward(self, x):
        if self.in_ch == 2:
            x = torch.cat([x, local_contrast(x)], 1)
        pad = 64
        x = F.pad(x, (pad, pad, 0, 0), mode="circular")
        n = self.net
        c1 = n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x)))))
        c2 = n.layer2(c1)
        c3 = n.layer3(c2)
        f = self.l1(c1) + F.interpolate(self.l2(c2), size=c1.shape[-2:], mode="bilinear", align_corners=False)
        f = f + F.interpolate(self.l3(c3), size=c1.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(f)[..., pad // 4 : -pad // 4]  # (B, c, 46, 864)


def load_dino(name, pretrained=True):
    net = torch.hub.load("facebookresearch/dinov2", name, pretrained=pretrained, trust_repo=True)
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


@torch.no_grad()
def dino_tokens(dino, img):
    """img (B,1,h,w) with h,w multiples of 14 -> patch tokens (B,D,h/14,w/14)."""
    b, _, h, w = img.shape
    tok = dino.forward_features(img.expand(-1, 3, -1, -1))["x_norm_patchtokens"]
    return tok.transpose(1, 2).reshape(b, -1, h // 14, w // 14)


class DinoPanoEncoder(nn.Module):
    """Frozen DINOv2 tokens of the ground band (14 x 246 patches) projected and
    upsampled to the stride-4 grid, plus a small trainable stride-4 CNN for
    fine detail; FiLM-conditioned on the sun direction. Output (B,c,46,864)
    like PanoEncoder, so the BEV lift is unchanged."""

    def __init__(self, dim, c=64):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(dim, c, 1), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.fine = nn.Sequential(
            nn.Conv2d(2, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
        )
        self.fuse = conv_bn(c, c)
        self.film = nn.Sequential(nn.Linear(4, 64), nn.ReLU(inplace=True), nn.Linear(64, 2 * c))
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, dino, x, sun):
        hf, wf = BAND_H // 4, PW // 4
        xi = F.interpolate(x, size=(196, 3444), mode="bilinear", align_corners=False)
        xi = F.pad(xi, (112, 112, 0, 0), mode="circular")  # 3668 = 262 patches; 8 wrap patches each side
        tok = dino_tokens(dino, xi)[..., 8:-8].float()  # (B,D,14,246)
        d = F.interpolate(self.proj(tok), size=(hf, wf), mode="bilinear", align_corners=False)
        xp = F.pad(torch.cat([x, local_contrast(x)], 1), (8, 8, 0, 0), mode="circular")
        f = self.fuse(d + self.fine(xp)[..., 2:-2])
        if sun is None:
            sun = torch.zeros(len(x), 4, device=x.device)
        g, b = self.film(sun.float()).chunk(2, -1)
        return f * (1 + g[..., None, None]) + b[..., None, None]


class DinoMapHead(nn.Module):
    """Light map head over [raw map, PCA-whitened frozen DINO features]:
    1x1 mixing plus a 3x3 layer, receptive field ~35 m of its own, so it
    can only re-weight generic features, not memorise one map."""

    def __init__(self, p, cm=32):
        super().__init__()
        self.raw = conv_bn(1, 16)
        self.head = nn.Sequential(nn.Conv2d(p + 16, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), conv_bn(64, 64), nn.Conv2d(64, cm, 1))

    def forward(self, m):
        return self.head(torch.cat([m[:, 1:], self.raw(m[:, :1])], 1))


DINO_TILE, DINO_MARGIN = 256, 32  # map pixels per DINO tile core, context margin
DINO_UP = 3.5  # map upsampling: one 14-px patch covers 4 map pixels (20 m)
_STACK_CACHE = {}


class BEVLocaliser(nn.Module):
    def __init__(self, c=64, cm=32, pretrained=True, in_ch=1, arch="cnn", dino_model="dinov2_vits14_reg", dino_dim=48):
        super().__init__()
        self.arch = arch
        self.model_cfg = {"in_ch": in_ch, "arch": arch, "dino_model": dino_model, "dino_dim": dino_dim}
        if arch == "dino":
            self.dino = load_dino(dino_model, pretrained)
            dim = self.dino.embed_dim
            self.pano = DinoPanoEncoder(dim, c)
            self.map_net = DinoMapHead(dino_dim, cm)
            self.register_buffer("pca_mean", torch.zeros(dim))
            self.register_buffer("pca_proj", torch.zeros(dim, dino_dim))
            self.register_buffer("pca_ready", torch.zeros((), dtype=torch.bool))
        else:
            self.dino = None
            self.pano = PanoEncoder(c, pretrained, in_ch)
            self.map_net = MapUNet(cm)
        self.depth = nn.Conv2d(c, K, 1)
        nn.init.zeros_(self.depth.weight)
        nn.init.zeros_(self.depth.bias)  # start from the flat-ground prior
        self.bev_head = nn.Sequential(conv_bn(c + 1, c), conv_bn(c, c), nn.Conv2d(c, cm + 1, 1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))
        # Fixed geometry buffers.
        hf, wf = BAND_H // 4, PW // 4
        rows = ROW0 + (torch.arange(hf) + 0.5) * 4 - 0.5  # row centres (half-res pixels)
        f = PW / (2 * math.pi)
        phi = torch.atan((PH_FULL / 2 - (rows + 0.5)) / f)
        rho = CAM_H / torch.tan((-phi).clamp_min(1e-3))
        rk = R_MIN * (R_MAX / R_MIN) ** torch.linspace(0, 1, K)
        prior = -((torch.log(rk)[None] - torch.log(rho.clamp(1, 1e4))[:, None]) ** 2) / (2 * 0.3**2)
        prior = torch.where((-phi)[:, None] > 0.002, prior, torch.full_like(prior, -30.0))
        self.register_buffer("prior", prior.T[None, :, :, None], persistent=False)  # (1,K,hf,1)
        ys, xs = torch.meshgrid(torch.arange(G), torch.arange(G), indexing="ij")
        dx = (xs - (G - 1) / 2) * RES
        dy = ((G - 1) / 2 - ys) * RES
        rr = torch.hypot(dx, dy)
        brg = torch.atan2(dx, dy) % (2 * math.pi)
        col = (brg * PW / (2 * math.pi) + PW / 2 - 0.5) % PW  # half-res column
        cf = (col + 0.5) / 4 - 0.5  # feature column
        kb = (torch.log(rr.clamp_min(1e-3) / R_MIN) / math.log(R_MAX / R_MIN)) * (K - 1)
        wfp = wf + 2  # one wrap column each side
        gx = 2 * (cf + 1 + 0.5) / wfp - 1
        gy = 2 * (kb + 0.5) / K - 1
        self.register_buffer("grid", torch.stack([gx, gy], -1)[None], persistent=False)
        self.register_buffer("valid", ((rr >= R_MIN) & (rr <= R_MAX)).float()[None, None], persistent=False)

    def train(self, mode=True):
        super().train(mode)
        if self.dino is not None:
            self.dino.eval()  # frozen backbone stays in eval mode
        return self

    # ---- map input stacks: (C,H,W) per map; C = 1 (cnn) or 1 + dino_dim (dino)

    def _dino_tiles(self, map_arr, dev, max_tiles=None):
        """Yield (token row, token col, tokens (D,64,64)) over the map in
        DINO_TILE cores with DINO_MARGIN context, at 4 map px per token."""
        H, W = map_arr.shape
        H4, W4 = -(-H // DINO_TILE) * DINO_TILE, -(-W // DINO_TILE) * DINO_TILE
        m = torch.from_numpy(np.ascontiguousarray(map_arr))[None, None]
        m = F.pad(m, (DINO_MARGIN, DINO_MARGIN + W4 - W, DINO_MARGIN, DINO_MARGIN + H4 - H), mode="replicate")
        pos = [(v, u) for v in range(0, H4, DINO_TILE) for u in range(0, W4, DINO_TILE)]
        if max_tiles and len(pos) > max_tiles:
            pos = [pos[i] for i in np.linspace(0, len(pos) - 1, max_tiles).astype(int)]
        side = DINO_TILE + 2 * DINO_MARGIN
        up = int(side * DINO_UP)
        q, mt = DINO_MARGIN // 4, DINO_TILE // 4
        amp = str(dev).startswith("cuda")
        for i in range(0, len(pos), 8):
            chunk = pos[i : i + 8]
            img = torch.cat([m[..., v : v + side, u : u + side] for v, u in chunk]).to(dev)
            img = F.interpolate(img, size=(up, up), mode="bilinear", align_corners=False)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                tok = dino_tokens(self.dino, img).float()[..., q : q + mt, q : q + mt]
            for (v, u), t in zip(chunk, tok):
                yield v // 4, u // 4, t

    @torch.no_grad()
    def fit_pca(self, map_arr):
        """Fixed PCA-whitening of the frozen DINO map tokens (fitted once on the
        training map, stored in the checkpoint)."""
        dev = self.pca_mean.device
        toks = torch.cat([t.flatten(1).T for _, _, t in self._dino_tiles(map_arr, dev, max_tiles=48)])
        mean = toks.mean(0)
        cov = torch.cov((toks - mean).T)
        ev, vec = torch.linalg.eigh(cov)
        p = self.pca_proj.shape[1]
        self.pca_mean.copy_(mean)
        self.pca_proj.copy_(vec[:, -p:].flip(1) / ev[-p:].flip(0).clamp_min(1e-6).sqrt())
        self.pca_ready.fill_(True)
        print(f"DINO map PCA: {len(toks)} tokens, top-{p} components keep {ev[-p:].sum() / ev.sum():.1%} of the variance", flush=True)

    @torch.no_grad()
    def map_projection(self, map_arr, mode="train"):
        """(mean, projection) that whiten this map's DINO tokens.

        mode "train" keeps the training-map PCA stored in the checkpoint. The
        other modes re-estimate statistics on this map's own tokens (no
        labels needed), keeping the training PCA basis so the map head's
        weights still line up: "recentre" (own mean), "rescale" (own mean
        and per-component std), "whiten" (own mean and symmetric whitening
        of the projected covariance, i.e. the smallest rotation that makes
        it the identity). On the training map all modes are ~identical."""
        dev = self.pca_mean.device
        toks = torch.cat([t.flatten(1).T for _, _, t in self._dino_tiles(map_arr, dev, max_tiles=48)])
        z = (toks - self.pca_mean) @ self.pca_proj
        s = z.std(0)
        print(
            f"map features under the training-map PCA: mean |component mean| {z.mean(0).abs().mean():.3f} (0 = centred), "
            f"component std min/median/max {s.min():.2f}/{s.median():.2f}/{s.max():.2f} (1 = matches the training map)",
            flush=True,
        )
        if mode == "train":
            return self.pca_mean, self.pca_proj
        mean, proj = toks.mean(0), self.pca_proj
        if mode in ("rescale", "whiten"):
            z = (toks - mean) @ proj
            if mode == "rescale":
                proj = proj / z.std(0).clamp_min(1e-6)
            else:
                ev, vec = torch.linalg.eigh(torch.cov(z.T))
                proj = proj @ (vec @ torch.diag(ev.clamp_min(1e-6).rsqrt()) @ vec.T)
        print(f"map statistics re-estimated on this map (mode {mode})", flush=True)
        return mean, proj

    @torch.no_grad()
    def map_stack(self, map_arr, key):
        """Map input stack (C,H,W) on the CPU, cached per (key, model, map
        statistics mode): the raw map, plus for the dino arch the
        PCA-whitened DINO features upsampled to every map pixel (float16)."""
        mode = getattr(self, "adapt", {}).get("map_stats", "train")
        ck = (key, id(self), mode)
        if ck in _STACK_CACHE:
            return _STACK_CACHE[ck]
        raw = torch.from_numpy(np.ascontiguousarray(map_arr))[None]
        if self.arch != "dino":
            _STACK_CACHE[ck] = raw
            return raw
        dev = self.pca_mean.device
        H, W = map_arr.shape
        H4, W4 = -(-H // DINO_TILE) * DINO_TILE, -(-W // DINO_TILE) * DINO_TILE
        p = self.pca_proj.shape[1]
        mean, proj = self.map_projection(map_arr, mode)
        grid = torch.zeros(p, H4 // 4, W4 // 4, device=dev)
        mt = DINO_TILE // 4
        for tv, tu, t in self._dino_tiles(map_arr, dev):
            grid[:, tv : tv + mt, tu : tu + mt] = ((t.flatten(1).T - mean) @ proj).T.reshape(p, mt, mt)
        parts = [F.interpolate(grid[None, i : i + 8], scale_factor=4, mode="bilinear", align_corners=False)[0, :, :H, :W].half().cpu() for i in range(0, p, 8)]
        st = torch.cat([raw.half()] + parts)
        _STACK_CACHE[ck] = st
        return st

    def template(self, x, sun=None):
        """Panorama band (B,1,184,3456) -> BEV template (B, cm, G, G), unit-norm cells x confidence."""
        f = self.pano(self.dino, x, sun) if self.arch == "dino" else self.pano(x)  # (B,c,hf,wf)
        logit = self.depth(f) + self.prior  # (B,K,hf,wf)
        p = torch.softmax(logit, dim=1)
        mass = p.sum(2)  # (B,K,wf)
        polar = torch.einsum("bkhw,bchw->bckw", p, f) / (mass[:, None] + 1e-3)  # (B,c,K,wf)
        polar = torch.cat([polar, torch.log1p(mass)[:, None]], 1)
        polar = torch.cat([polar[..., -1:], polar, polar[..., :1]], -1)  # wrap in azimuth
        bev = F.grid_sample(polar, self.grid.expand(len(x), -1, -1, -1), align_corners=False) * self.valid
        h = self.bev_head(bev)
        feat = F.normalize(h[:, 1:], dim=1)
        conf = torch.sigmoid(h[:, :1]) * self.valid
        return feat * conf, conf

    def map_features(self, m):
        return F.normalize(self.map_net(m), dim=1)


class MapUNet(nn.Module):
    def __init__(self, cm=32, ch=(32, 64, 128, 128)):
        super().__init__()
        self.enc = nn.ModuleList()
        c_in = 1
        for c in ch:
            self.enc.append(nn.Sequential(conv_bn(c_in, c), conv_bn(c, c)))
            c_in = c
        self.dec = nn.ModuleList(nn.Sequential(conv_bn(ch[i] + (ch[i + 1] if i + 1 < len(ch) else ch[-1]), ch[i]), conv_bn(ch[i], ch[i])) for i in reversed(range(len(ch))))
        self.mid = nn.Sequential(conv_bn(ch[-1], ch[-1]), conv_bn(ch[-1], ch[-1]))
        self.out = nn.Conv2d(ch[0], cm, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for d, s in zip(self.dec, reversed(skips)):
            x = d(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        return self.out(x)


MIN_OVERLAP = 0.5  # positions where under half the template lies on the map are not candidates


def correlate_batch(mfeat, tmpl, conf, valid=None, min_overlap=MIN_OVERLAP):
    """Per-sample valid correlation: mfeat (B,cm,H,W), tmpl (B,cm,G,G) -> (B, H-G+1, W-G+1).

    With valid (B,1,H,W: 1 on the map, 0 off it) the score at each position is
    normalised by the template confidence that actually overlaps the map, so
    positions near map edges are neither favoured nor penalised; positions
    with less than MIN_OVERLAP of the template on the map are masked out."""
    b, c, h, w = mfeat.shape
    if valid is not None:
        mfeat = mfeat * valid
    num = F.conv2d(mfeat.reshape(1, b * c, h, w), tmpl, groups=b)[0]
    total = conf.sum((1, 2, 3)).clamp_min(1)[:, None, None]
    if valid is None:
        return num / total
    den = F.conv2d(valid.reshape(1, b, h, w), conf, groups=b)[0]
    sc = num / den.clamp_min(1e-3)
    return torch.where(den >= min_overlap * total, sc, torch.full_like(sc, -10.0))


# ============================================================ training


def window_at(a, step):
    """Training search window (cells per side), growing from --window-start to
    --window over the first --window-ramp fraction of training."""
    if not a.window_start or a.window_start >= a.window:
        return a.window
    f = min(1.0, step / max(1.0, a.window_ramp * a.steps))
    return int(round((a.window_start + f * (a.window - a.window_start)) / 8) * 8)


class PaddedMap:
    """A source map padded with zeros, plus its on-map mask, so training crops
    may run off the map (the model must learn that edges are not special)."""

    def __init__(self, stack, pad):
        """stack: (C,H,W) map input stack (see BEVLocaliser.map_stack)."""
        self.pad = pad
        self.H, self.W = stack.shape[-2:]
        self.m = F.pad(stack, (pad, pad, pad, pad))
        self.v = F.pad(torch.ones(1, self.H, self.W), (pad, pad, pad, pad))

    def crop(self, v0, u0, size):
        """Crop (C,size,size) whose top-left is at map pixel (v0,u0) (may be negative)."""
        a, b = v0 + self.pad, u0 + self.pad
        return self.m[:, a : a + size, b : b + size], self.v[:, a : a + size, b : b + size]


@torch.no_grad()
def mine_hard_negatives(model, sources, a, dev, bank):
    """Run the whole-map search for a random subset of training panoramas and
    keep their wrong peaks (> --neg-min-dist from the truth) as hard negatives."""
    model.eval()
    t0 = time.time()
    n_new = 0
    per_src = max(8, a.mine_n // max(1, len(sources)))
    amp = str(dev).startswith("cuda")
    for s_ in sources:
        if s_.stack is None or not s_.rows:
            continue
        index = MapIndex(model, s_.stack, dev, border_px=int(a.border_m / RES))
        pick = np.random.choice(len(s_.rows), min(per_src, len(s_.rows)), replace=False)
        sub = s_.subset(pick)
        dl = torch.utils.data.DataLoader(Bands([sub], augment=False), batch_size=8, num_workers=2)
        for x, xy, _, ii, sun in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                tm, conf = model.template(x.to(dev), sun.to(dev))
            val, vv, uu = peaks(index.scores(tm, conf), 8)
            px = s_.bounds["xmin"] + (uu.float() + 0.5) * RES
            py = s_.bounds["ymax"] - (vv.float() + 0.5) * RES
            for k in range(len(x)):
                d = torch.hypot(px[k] - xy[k, 0].to(dev), py[k] - xy[k, 1].to(dev))
                far = (d > a.neg_min_dist).nonzero().flatten()[: a.neg_per_sample * 2]
                pid = sub.rows[int(ii[k])][0]
                bank[(s_.name, pid)] = [(float(px[k, j]), float(py[k, j])) for j in far.tolist()]
                n_new += 1
    model.train()
    print(f"mined hard negatives for {n_new} panoramas ({time.time() - t0:.0f}s)", flush=True)


def negative_centres(s_, xy, pid, bank, a):
    """Hard negatives from the bank if any, else random places far from the truth."""
    cand = list(bank.get((s_.name, pid), []))
    np.random.shuffle(cand)
    out = cand[: a.neg_per_sample]
    b = s_.bounds
    while len(out) < a.neg_per_sample:
        x = np.random.uniform(b["xmin"], b["xmax"])
        y = np.random.uniform(b["ymin"], b["ymax"])
        if math.hypot(x - xy[0], y - xy[1]) > a.neg_min_dist:
            out.append((x, y))
    return out


def train(a, sources=None, init=None, tag="bev"):
    """Train on sources (default: real training map from --split-dir, plus any
    --extra-regions). Each step scores every panorama against (1) a window of
    positions around its true location and (2) crops around distant hard
    negatives (mined lookalikes or random far places); the softmax runs over
    all of them, so the model learns to reject far-away lookalikes, not only
    nearby positions. Keeps <tag>_last.pt and, with --val-every,
    <tag>_best.pt by honest whole-map validation."""
    dev = a.device
    if sources is None:
        rows = read_rows(Path(a.split_dir) / "train.csv")
        exclude = set(json.loads(Path(a.exclude_json).read_text())) if a.exclude_json else set()
        sources = [real_source(a, "train", [r for r in rows if r[0] not in exclude], 1.0 - (a.extra_weight if a.extra_regions else 0))]
        sources += region_sources(a)
    variants = parse_variants(getattr(a, "map_variants", ""))
    if variants and not any("_b" in s_.name for s_ in sources):
        base = sources[0]
        w0 = base.weight
        base.weight = w0 * (1 - a.variant_weight)
        for b_, g_ in variants:
            v = copy.copy(base)
            v.name, v.stack, v.weight = f"{base.name}_b{b_:g}g{g_:g}", None, w0 * a.variant_weight / len(variants)
            v.map = degrade_map(base.map, b_, g_)
            print(f"map variant {v.name}: gradient energy {gradient_energy(base.map):.3f} -> {gradient_energy(v.map):.3f}", flush=True)
            sources.append(v)
    if a.mirror_prob > 0 and not any(s_.mirror for s_ in sources):
        sources = [t for s_ in sources for t in (s_, s_.mirrored(s_.weight * a.mirror_prob))]
        for s_ in sources[::2]:
            s_.weight *= 1 - a.mirror_prob
    for s_ in sources:
        n_sun = sum(1 for r in s_.rows if (s_.sun.get(r[0]) or [0, 0, 0])[2])
        print(f"source {s_.name}: {len(s_.rows)} panoramas, sampling weight {s_.weight:.2f}, sun measured for {n_sun}", flush=True)
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        model = BEVLocaliser(pretrained=False, **ck.get("model_cfg", {"in_ch": 1})).to(dev)
        model.load_state_dict(ck["model"])
        print(f"initialised from {init} (model_cfg {model.model_cfg})", flush=True)
    else:
        model = BEVLocaliser(pretrained=True, in_ch=a.pano_in_ch, arch=a.arch, dino_model=a.dino_model, dino_dim=a.dino_dim).to(dev)
    if model.arch == "dino" and not bool(model.pca_ready):
        model.fit_pca(sources[0].map)
    train_map_stats = getattr(a, "train_map_stats", "train")
    if train_map_stats != "train":
        model.adapt = {"map_stats": train_map_stats, "bn": "none"}  # each map gets its own feature statistics
    write_run_config(a, sources, tag, init)
    metrics_path = Path(a.out) / f"{tag}_metrics.jsonl"
    window_stats = {}
    max_crop = a.window + G - 1
    t_stack = time.time()
    for s_ in sources:
        s_.stack = model.map_stack(s_.map, s_.name)
    print(f"map input stacks ready: {[tuple(s_.stack.shape) for s_ in sources]} ({time.time() - t_stack:.0f}s)", flush=True)
    maps = [PaddedMap(s_.stack, max_crop) for s_ in sources]
    ds = Bands(sources, augment=True)
    sampler = torch.utils.data.WeightedRandomSampler(ds.sample_weights(), num_samples=(a.steps + 50) * a.batch, replacement=True)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, sampler=sampler, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params) / 1e6:.2f} M (of {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M)", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    half = (G - 1) // 2
    negwin = a.neg_window
    negcrop = negwin + G - 1
    step, t0 = 0, time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    amp = dev.startswith("cuda")
    gen = torch.Generator().manual_seed(0)
    best = float("inf")
    bank = {}

    def save(name, extra=None):
        torch.save({"model": model.state_dict(), "model_cfg": model.model_cfg, "step": step, "train_map_stats": train_map_stats, **(extra or {})}, out / name)

    for x, xy, si, ii, sun in dl:
        if a.neg_per_sample and a.mine_every and step > 0 and step % a.mine_every == 0:
            mine_hard_negatives(model, sources, a, dev, bank)
        win = window_at(a, step)
        crop = win + G - 1
        crops, valids, ti_l, tj_l, ncrops, nvalids = [], [], [], [], [], []
        for k in range(len(x)):
            s_, pm = sources[si[k]], maps[si[k]]
            u = float((xy[k, 0] - s_.bounds["xmin"]) / RES - 0.5)
            v = float((s_.bounds["ymax"] - xy[k, 1]) / RES - 0.5)
            # Window placement: the truth lands at a random cell of the window;
            # normally the window stays on the map, but with --edge-prob it may
            # run off it so edges are seen in training.
            ou = int(round(u - half - np.random.randint(win)))
            ov = int(round(v - half - np.random.randint(win)))
            if np.random.rand() >= a.edge_prob:
                ou = min(max(ou, 0), max(0, pm.W - crop))
                ov = min(max(ov, 0), max(0, pm.H - crop))
            c, vm = pm.crop(ov, ou, crop)
            crops.append(c)
            valids.append(vm)
            ti_l.append(int(round(u - ou - half)))
            tj_l.append(int(round(v - ov - half)))
            for nx, ny in negative_centres(s_, (float(xy[k, 0]), float(xy[k, 1])), ds.items[int(ii[k])][4], bank, a) if a.neg_per_sample else []:
                nu = int(round((nx - s_.bounds["xmin"]) / RES - 0.5)) - half - negwin // 2
                nv = int(round((s_.bounds["ymax"] - ny) / RES - 0.5)) - half - negwin // 2
                c, vm = pm.crop(nv, nu, negcrop)
                ncrops.append(c)
                nvalids.append(vm)
        crops = torch.stack(crops).float()  # (B,C,s,s)
        valids = torch.stack(valids)  # (B,1,s,s)
        crops = augment_crop_stack(crops, valids, gen) if a.map_aug else crops * valids
        ti, tj = torch.tensor(ti_l), torch.tensor(tj_l)
        inside = (ti >= 0) & (ti < win) & (tj >= 0) & (tj < win)
        if not inside.any():
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            tm, conf = model.template(x.to(dev), sun.to(dev))
            mf = model.map_features(crops.to(dev))
            if ncrops:
                nc = torch.stack(ncrops).float()
                nvm = torch.stack(nvalids)
                nc = augment_crop_stack(nc, nvm, gen) if a.map_aug else nc * nvm
                nmf = model.map_features(nc.to(dev))
        scale = model.logit_scale.exp()
        raw = correlate_batch(mf.float(), tm.float(), conf.float(), valids.to(dev), min_overlap=0.25)
        logits = raw.flatten(1) * scale
        if ncrops:
            kn = a.neg_per_sample
            nsc = correlate_batch(nmf.float(), tm.float().repeat_interleave(kn, 0), conf.float().repeat_interleave(kn, 0), nvm.to(dev), min_overlap=0.25) * scale
            logits = torch.cat([logits, nsc.reshape(len(x), -1)], 1)
        logp = torch.log_softmax(logits, 1)
        target = (tj * win + ti).to(dev)
        # a true position whose template barely overlaps the map cannot be scored: skip it
        tgt_raw = raw.flatten(1).gather(1, target.clamp(0, win * win - 1)[:, None])[:, 0].detach().cpu()
        inside = inside & (tgt_raw > -9.0)
        nll = -logp.gather(1, target.clamp(0, win * win - 1)[:, None])[:, 0]
        loss = (nll * inside.to(dev)).sum() / inside.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5)
        opt.step()
        sched.step()
        with torch.no_grad():
            pred = logp.argmax(1).cpu()
            in_win = pred < win * win
            err = torch.where(in_win, torch.hypot((pred % win - ti).float(), (pred // win - tj).float()) * RES, torch.full((len(x),), 1e4))
            # accumulate per-source statistics between log lines
            for k in range(len(x)):
                if inside[k]:
                    st = window_stats.setdefault(sources[si[k]].name, [0, 0.0, 0, [], 0])
                    st[0] += 1
                    st[1] += float(nll[k])
                    st[2] += int(err[k] <= 5)
                    st[3].append(float(err[k]))
                    st[4] += int(not in_win[k])
        if step % 50 == 0:
            rec = {
                "step": step,
                "loss": float(loss),
                "lr": sched.get_last_lr()[0],
                "window": win,
                "hard_negative_panoramas": len(bank),
                "seconds": round(time.time() - t0, 1),
                "per_source": {
                    n: {"samples": c, "loss": l / max(c, 1), "within_5m": w5 / max(c, 1), "median_err_m": float(np.median(e)) if e else None, "picked_far_negative": fn / max(c, 1)}
                    for n, (c, l, w5, e, fn) in window_stats.items()
                },
            }
            with open(metrics_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            src_txt = " | ".join(f"{n}: loss {v['loss']:.2f}, <=5 m {v['within_5m']:.2f}, far-neg {v['picked_far_negative']:.2f}" for n, v in rec["per_source"].items())
            print(f"step {step}/{a.steps} window {win} loss {loss.item():.3f} | {src_txt} ({time.time() - t0:.0f}s)", flush=True)
            window_stats = {}
        if step % a.save_every == 0 or step == a.steps - 1:
            save(f"{tag}_last.pt")
        if a.val_every and a.split_dir and step > 0 and (step % a.val_every == 0 or step == a.steps - 1):
            res = validate_model(model, a, max_panos=a.val_max, name=f"{tag}_val_step{step}")
            model.train()
            dtxt = ""
            if res.get("distractor_map"):
                dtxt = f" | train map only {res['competition_score_train_map_only']:.1f}, top-1 on {res['distractor_map']} map {res['top1_on_distractor_map']:.3f}"
            print(f"step {step}: honest validation score {res['competition_score_per_10000']:.1f}, within 5 m {res['within_5m']:.3f}, within 100 m {res['within_100m']:.3f}{dtxt}", flush=True)
            with open(out / f"{tag}_val_history.jsonl", "a") as f:
                f.write(json.dumps({"step": step, **res}) + "\n")
            if res["competition_score_per_10000"] < best:
                best = res["competition_score_per_10000"]
                save(f"{tag}_best.pt", {"val": res})
                print(f"step {step}: new best checkpoint ({best:.1f})", flush=True)
        step += 1
        if step >= a.steps:
            break
    save(f"{tag}_last.pt")


# ============================================================ full-map search


@torch.no_grad()
def map_features_tiled(model, stack, dev, tile=1024, margin=128, whole_max_px=8_000_000):
    """Map features from a (C,H,W) CPU map stack; large maps in overlapping
    tiles (the U-Net's receptive field is ~120 px, so a 128 px margin gives
    the same result as one pass). Maps up to whole_max_px are processed in
    one pass, as during training."""
    H, W = stack.shape[-2:]
    if H * W <= whole_max_px:
        return model.map_features(stack[None].to(dev).float())[0].float()
    out = None
    for v0 in range(0, H, tile):
        for u0 in range(0, W, tile):
            v1, u1 = min(H, v0 + tile), min(W, u0 + tile)
            a, b_ = max(0, v0 - margin), max(0, u0 - margin)
            c, d = min(H, v1 + margin), min(W, u1 + margin)
            f = model.map_features(stack[None, :, a:c, b_:d].to(dev).float())[0].float()
            if out is None:
                out = torch.zeros(f.shape[0], H, W, device=f.device)
            out[:, v0:v1, u0:u1] = f[:, v0 - a : v1 - a, u0 - b_ : u1 - b_]
    return out


class MapIndex:
    """FFT of a whole map's features and of its on-map mask, for scoring
    templates at every position (edge-normalised like correlate_batch).
    border_px: camera positions closer than this to the map border are not
    candidates (no panorama lies within ~500 m of a border in this data)."""

    def __init__(self, model, stack, dev, border_px=0):
        mf = map_features_tiled(model, stack, dev)  # (cm,H,W)
        self.cm, self.H, self.W = mf.shape
        self.Hp, self.Wp = self.H + G, self.W + G
        self.MF = torch.fft.rfft2(mf, s=(self.Hp, self.Wp))
        self.VF = torch.fft.rfft2(torch.ones(self.H, self.W, device=dev), s=(self.Hp, self.Wp))
        inner = torch.zeros(self.H, self.W, dtype=torch.bool, device=dev)
        bp = int(min(border_px, (self.H - 1) // 2, (self.W - 1) // 2))
        inner[bp : self.H - bp, bp : self.W - bp] = True
        self.inner = inner

    def scores(self, tm, conf):
        """tm (B,cm,G,G), conf (B,1,G,G) -> (B,H,W) scores, camera at each cell."""
        tm = torch.flip(tm.float(), dims=(-2, -1))  # correlation = convolution with the flipped template
        cf = torch.flip(conf.float(), dims=(-2, -1))[:, 0]
        acc = None
        for c in range(self.cm):  # one channel at a time keeps memory to O(B * map)
            prod = self.MF[c][None] * torch.fft.rfft2(tm[:, c], s=(self.Hp, self.Wp))
            acc = prod if acc is None else acc + prod
        half = (G - 1) // 2
        sl = (slice(None), slice(G - 1 - half, G - 1 - half + self.H), slice(G - 1 - half, G - 1 - half + self.W))
        num = torch.fft.irfft2(acc, s=(self.Hp, self.Wp))[sl]
        den = torch.fft.irfft2(self.VF[None] * torch.fft.rfft2(cf, s=(self.Hp, self.Wp)), s=(self.Hp, self.Wp))[sl]
        total = conf.sum((1, 2, 3))[:, None, None]
        sc = num / den.clamp_min(1e-3)
        return torch.where((den >= MIN_OVERLAP * total) & self.inner, sc, torch.full_like(sc, -10.0))


@torch.no_grad()
def adabn(modules, run):
    """AdaBN: replace the BatchNorm running statistics in `modules` with
    statistics measured while `run()` feeds them target-domain inputs (no
    labels, no gradient; weights are unchanged)."""
    bns = [m for mod in modules for m in mod.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all batches
        m.train()
    try:
        run()
    finally:
        for m, mom in zip(bns, saved):
            m.momentum = mom
            m.eval()
    return len(bns)


def adapt_map_bn(model, stack, dev, tile=1024):
    """Re-estimate the map head's BatchNorm statistics on one map."""

    def run():
        H, W = stack.shape[-2:]
        for v0 in range(0, H, tile):
            for u0 in range(0, W, tile):
                t = stack[None, :, v0 : v0 + tile, u0 : u0 + tile]
                if min(t.shape[-2:]) >= 64:
                    model.map_net(t.to(dev).float())

    n = adabn([model.map_net], run)
    print(f"map head: re-estimated {n} BatchNorm layers on this map", flush=True)


def adapt_pano_bn(model, src, dev, n_max=2000, batch=16):
    """Re-estimate the panorama encoder's and BEV head's BatchNorm statistics
    on (up to n_max of) the panoramas being searched."""
    n_rows = len(src.rows)
    sub = src.subset(np.linspace(0, n_rows - 1, min(n_max, n_rows)).astype(int).tolist())
    dl = torch.utils.data.DataLoader(Bands([sub], augment=False), batch_size=batch, num_workers=2)
    amp = str(dev).startswith("cuda")

    def run():
        for x, _, _, _, sun in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                model.template(x.to(dev), sun.to(dev))

    n = adabn([model.pano, model.bev_head], run)
    print(f"panorama side: re-estimated {n} BatchNorm layers on {len(sub.rows)} panoramas", flush=True)


def peaks(sc, topk, nms_px=21):
    """Top-k distinct peaks (local maxima within ~100 m): values, rows, cols."""
    W = sc.shape[-1]
    pooled = F.max_pool2d(sc[:, None], nms_px, 1, nms_px // 2)[:, 0]
    flat = torch.where(sc == pooled, sc, torch.full_like(sc, -1e9)).flatten(1)
    val, idx = flat.topk(topk, dim=1)
    return val, idx // W, idx % W


def _index_for(model, root, part, dev, border_m, mirror=False, map_arr=None, map_name=None):
    mp = load_map(root, part) if map_arr is None else map_arr
    if mirror:
        mp = np.ascontiguousarray(mp[::-1])
    key = (map_name or part) + ("_mirror" if mirror else "")
    t0 = time.time()
    print(f"{key}: map {mp.shape[1]}x{mp.shape[0]} px, computing map features...", flush=True)
    stack = model.map_stack(mp, key)
    if getattr(model, "adapt", {}).get("bn", "none") in ("map", "both"):
        adapt_map_bn(model, stack, dev)
    index = MapIndex(model, stack, dev, border_px=int(border_m / RES))
    print(f"{key}: map features done ({time.time() - t0:.0f}s)", flush=True)
    return index


@torch.no_grad()
def search(model, root, part, out, rows, dev, batch=8, topk=5, nms_px=21, border_m=0.0, distractor=None, mirror=False, map_arr=None, map_name=None):
    """FFT correlation of every panorama's template over the whole map.
    Returns top-1 positions, the top-k distinct peaks (at least nms_px cells
    apart, ~100 m), their scores, and which map each peak is on (0 = part,
    1 = the distractor map). With distractor, the panoramas are also searched
    over that map (it holds none of them, so any top-1 there is a measured
    false match on an unseen region). With mirror, the map and panoramas are
    north-south mirrored and positions are returned in mirrored coordinates."""
    model.eval()
    t0 = time.time()
    b = map_bounds(root, part)
    stem = Path(out) / "cache" / f"{part}_band"
    cache_sun(Path(root) / part / "panoramas", stem, 4)
    index = _index_for(model, root, part, dev, border_m, mirror, map_arr, map_name)
    index2 = _index_for(model, root, distractor, dev, border_m) if distractor else None
    b2 = map_bounds(root, distractor) if distractor else None
    print(f"{part}: searching {len(rows)} panoramas" + (f" (+ distractor map {distractor})" if distractor else ""), flush=True)
    src = Source(part, None, b, stem, rows)
    if mirror:
        src.mirror = True
    if getattr(model, "adapt", {}).get("bn", "none") in ("pano", "both"):
        adapt_pano_bn(model, src, dev)
        model.eval()
    ds = Bands([src], augment=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=2)
    preds, tops, scores, maps_ = [], [], [], []
    n_batches = len(dl)
    t1 = time.time()
    amp = str(dev).startswith("cuda")

    def pos(bb, vv, uu):
        return torch.stack([bb["xmin"] + (uu.float() + 0.5) * RES, bb["ymax"] - (vv.float() + 0.5) * RES], -1)

    for bi, (x, _, _, _, sun) in enumerate(dl):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            tm, conf = model.template(x.to(dev), sun.to(dev))
        val, vv, uu = peaks(index.scores(tm, conf), topk, nms_px)
        p = pos(b, vv, uu)
        which = torch.zeros_like(val, dtype=torch.long)
        if index2 is not None:
            val2, vv2, uu2 = peaks(index2.scores(tm, conf), topk, nms_px)
            val = torch.cat([val, val2], 1)
            p = torch.cat([p, pos(b2, vv2, uu2)], 1)
            which = torch.cat([which, torch.ones_like(which)], 1)
            order = val.argsort(1, descending=True)[:, :topk]
            val, which = val.gather(1, order), which.gather(1, order)
            p = p.gather(1, order[..., None].expand(-1, -1, 2))
        tops.append(p.cpu())
        preds.append(p[:, 0].cpu())
        scores.append(val.cpu())
        maps_.append(which.cpu())
        if bi % 25 == 0 or bi == n_batches - 1:
            done = min(len(rows), (bi + 1) * batch)
            el = time.time() - t1
            eta = el / (bi + 1) * (n_batches - bi - 1)
            print(f"{part}: searched {done}/{len(rows)} panoramas ({el / 60:.1f} min elapsed, ~{eta / 60:.1f} min left)", flush=True)
    print(f"{part}: search finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    return torch.cat(preds).numpy(), torch.cat(tops).numpy(), torch.cat(scores).numpy(), torch.cat(maps_).numpy()


def penalty(d):
    d = np.asarray(d, float)
    beta = math.log(100) / 160
    mid = (1 - np.exp(-beta * (d - 5))) / (1 - math.exp(-beta * (100 - 5)))
    return np.where(d <= 5, 0.0, np.where(d >= 100, 1.0, mid))


def write_predictions(path, ids, pred, tops, scores):
    """Per-panorama predictions with confidence: score of the best peak and its
    margin over the second-best distinct place (~100 m away or more)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["panorama_id", "x", "y", "score1", "score2", "margin"] + [f"{c}{k}" for k in range(2, tops.shape[1] + 1) for c in ("x", "y")])
        for i, p, t, s_ in zip(ids, pred, tops, scores):
            w.writerow([i, p[0], p[1], s_[0], s_[1], s_[0] - s_[1]] + [v for k in range(1, tops.shape[1]) for v in t[k]])


def validate_model(model, a, max_panos=0, name="bev_validation"):
    rows = read_rows(Path(a.split_dir) / "val.csv")
    if max_panos:
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, min(max_panos, len(rows))).astype(int)]
    root = Path(a.data_root)
    distractor = "test" if getattr(a, "val_distractor", 0) and (root / "test/map/map.png").exists() else None
    testlike = getattr(a, "val_map", "train") == "testlike"
    pred, tops, scores, which = search(
        model, root, "train", a.out, rows, a.device, border_m=a.border_m, distractor=distractor,
        map_arr=testlike_map(root) if testlike else None, map_name="train_testlike" if testlike else None,
    )
    truth = np.array([(r[1], r[2]) for r in rows])
    e_all = np.linalg.norm(tops - truth[:, None], axis=2)
    e_all[which == 1] = 1e4  # a peak on the distractor map is always wrong
    e = e_all[:, 0]
    has_main = (which == 0).any(1)
    e_main = np.where(has_main, e_all[np.arange(len(rows)), np.argmax(which == 0, 1)], 1e4)
    margin = scores[:, 0] - scores[:, 1]
    res = {
        "n": len(rows),
        "competition_score_per_10000": float(penalty(e).mean() * 10000),
        "median_m": float(np.median(e)),
        **{f"within_{r}m": float((e <= r).mean()) for r in [5, 15, 25, 100, 1000]},
        "top5_within_100m": float((e_all <= 100).any(1).mean()),
        "distractor_map": distractor,
        "validation_map": "testlike" if testlike else "train",
        "border_m": a.border_m,
    }
    if distractor:
        # The score that compares with runs before the distractor existed:
        # best peak on the training map alone.
        res["competition_score_train_map_only"] = float(penalty(e_main).mean() * 10000)
        res["within_5m_train_map_only"] = float((e_main <= 5).mean())
        res["top1_on_distractor_map"] = float((which[:, 0] == 1).mean())
    # Calibration: how often the answer is right (<=100 m) above each margin quantile.
    qs = np.quantile(margin, [0.0, 0.5, 0.75, 0.9])
    res["accuracy_above_margin"] = {f"top{100 - int(q * 100)}%_margin>={t:.4f}": float((e[margin >= t] <= 100).mean()) for q, t in zip([0.0, 0.5, 0.75, 0.9], qs)}
    write_predictions(Path(a.out) / f"{name}_predictions.csv", [r[0] for r in rows], pred, tops, scores)
    res["breakdown"] = breakdowns(a, "train", rows, e, margin, truth)
    return res


def _bins(values, e, n_bins=4, labels=None):
    """Accuracy by quantile bins of a per-panorama value."""
    values = np.asarray(values, float)
    edges = np.unique(np.quantile(values, np.linspace(0, 1, n_bins + 1)))
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (values >= lo) & (values <= hi)
        if sel.any():
            out[f"{lo:.3g}..{hi:.3g}"] = {"n": int(sel.sum()), "within_5m": float((e[sel] <= 5).mean()), "within_100m": float((e[sel] <= 100).mean())}
    return out


def breakdowns(a, part, rows, e, margin, truth):
    """Where does it work and where does it fail? Accuracy by lighting,
    distance to the map edge and confidence margin."""
    meta = json.loads((Path(a.out) / "cache" / f"{part}_band.json").read_text())
    pos = {p: i for i, p in enumerate(meta["ids"])}
    arr = np.load(Path(a.out) / "cache" / f"{part}_band.npy", mmap_mode="r")
    desc = [band_descriptors(arr[pos[r[0]]]) for r in rows]
    b = map_bounds(Path(a.data_root), part)
    edge = np.minimum.reduce([truth[:, 0] - b["xmin"], b["xmax"] - truth[:, 0], truth[:, 1] - b["ymin"], b["ymax"] - truth[:, 1]])
    az = np.array([d["lit_azimuth_deg"] for d in desc])
    out = {
        "by_lit_strength": _bins([d["lit_strength"] for d in desc], e),
        "by_terrain_brightness": _bins([d["terrain_brightness"] for d in desc], e),
        "by_distance_to_map_edge_m": _bins(edge, e),
        "by_margin": _bins(margin, e),
        "by_lit_direction": {},
    }
    for lo in range(0, 360, 90):
        sel = (az >= lo) & (az < lo + 90)
        if sel.any():
            out["by_lit_direction"][f"{lo}-{lo + 90}deg"] = {"n": int(sel.sum()), "within_5m": float((e[sel] <= 5).mean()), "within_100m": float((e[sel] <= 100).mean())}
    return out


def test_diagnostics(a, ids, pred, scores, part="test"):
    """Label-free checks of the test predictions: confidence compared with
    validation, spread over the map, and repeated "hub" positions."""
    margin = scores[:, 0] - scores[:, 1]
    b = map_bounds(Path(a.data_root), part)
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    out = {"n": len(ids), "margin_quantiles": dict(zip([f"p{int(x * 100)}" for x in q], np.quantile(margin, q).round(5).tolist()))}
    same = Path(a.out) / f"bev_validation{adapt_suffix(a)}_predictions.csv"
    val_csv = [same] if same.exists() else sorted(Path(a.out).glob("*validation_predictions.csv")) + sorted(Path(a.out).glob("*_val_step*_predictions.csv"))
    if val_csv:
        with open(val_csv[-1], newline="") as f:
            vm = np.array([float(r["margin"]) for r in csv.DictReader(f)])
        out["validation_margin_quantiles"] = dict(zip([f"p{int(x * 100)}" for x in q], np.quantile(vm, q).round(5).tolist()))
        out["test_fraction_above_validation_median_margin"] = float((margin >= np.median(vm)).mean())
    edge = np.minimum.reduce([pred[:, 0] - b["xmin"], b["xmax"] - pred[:, 0], pred[:, 1] - b["ymin"], b["ymax"] - pred[:, 1]])
    out["predicted_within_500m_of_edge"] = float((edge < 500).mean())
    ybins = np.linspace(b["ymin"], b["ymax"], 11)
    yc = np.histogram(pred[:, 1], ybins)[0]
    out["predicted_y_decile_counts_south_to_north"] = yc.tolist()
    # True positions are spread uniformly; a large deviation means attractors.
    out["y_decile_max_relative_deviation"] = float(np.abs(yc / max(yc.mean(), 1e-9) - 1).max())
    cells = np.round(pred / 25).astype(int)
    _, counts = np.unique(cells, axis=0, return_counts=True)
    out["positions_shared_by_3plus_panoramas"] = int((counts >= 3).sum())
    out["largest_hub_size"] = int(counts.max())
    # Training panoramas are never closer than ~42 m to each other, so a
    # prediction with another one within 40 m is (at least one of the pair) wrong.
    if len(pred) > 1:
        from scipy.spatial import cKDTree

        d2 = cKDTree(pred).query(pred, k=2)[0][:, 1]
        out["predictions_with_neighbour_within_40m"] = float((d2 < 40).mean())
    return out


def validate(a):
    model = load(a.checkpoint or Path(a.out) / "bev_last.pt", a.device, a)
    sfx = adapt_suffix(a)
    res = validate_model(model, a, a.max_panos, name="bev_validation" + sfx)
    res["inference_adaptation"] = getattr(model, "adapt", None)
    if a.mirror_check:
        res["mirror_check"] = mirror_validation_check(a)
    print(json.dumps(res, indent=2))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"bev_validation{sfx}.json").write_text(json.dumps(res, indent=2))


def infer(a):
    root = Path(a.data_root)
    ids = json.loads((Path(a.out) / "cache" / "test_band.json").read_text())["ids"]
    rows = [(i, 0.0, 0.0) for i in ids]
    model = load(a.checkpoint or Path(a.out) / "bev_last.pt", a.device, a)
    sfx = adapt_suffix(a)
    pred, tops, scores, _ = search(model, root, "test", a.out, rows, a.device, border_m=a.border_m)
    write_predictions(Path(a.out) / f"test_predictions{sfx}.csv", ids, pred, tops, scores)
    diag = test_diagnostics(a, ids, pred, scores)
    diag["inference_adaptation"] = getattr(model, "adapt", None)
    if a.mirror_check:
        # Self-consistency: search a subset again with map and panoramas
        # north-south mirrored; a real match should land in the same place.
        sel = np.linspace(0, len(rows) - 1, min(a.mirror_check, len(rows))).astype(int)
        pm, _, _, _ = search(model, root, "test", a.out, [rows[i] for i in sel], a.device, border_m=a.border_m, mirror=True)
        b = map_bounds(root, "test")
        pm[:, 1] = b["ymin"] + b["ymax"] - pm[:, 1]
        d = np.linalg.norm(pm - pred[sel], axis=1)
        diag["mirror_check_n"] = int(len(sel))
        diag["mirror_agreement_within_5m"] = float((d <= 5).mean())
        diag["mirror_agreement_within_100m"] = float((d <= 100).mean())
    (Path(a.out) / f"test_diagnostics{sfx}.json").write_text(json.dumps(diag, indent=2))
    print("test diagnostics: " + json.dumps(diag), flush=True)
    sub = {i: {"x": float(p[0]), "y": float(p[1])} for i, p in zip(ids, pred)}
    path = Path(a.out) / f"test_submission{sfx}.json"
    path.write_text(json.dumps(sub))
    print(f"wrote {len(sub)} predictions to {path}; checking format...", flush=True)
    try:
        from validate_submission import validate_submission

        validate_submission(path, root / "test/panoramas")
    except Exception as e:  # format check only
        print(f"validator: {e}")
    print(f"wrote {path}")


def selftrain(a):
    """Self-training on the test region (no test labels): the most confident
    test predictions (largest margin over the second-best place) become
    pseudo-labels; the model is fine-tuned on them together with the real
    training data, so it adapts to the test map's terrain and lighting."""
    pred_csv = Path(a.pseudo_csv or Path(a.out) / "test_predictions.csv")
    with open(pred_csv, newline="") as f:
        P = list(csv.DictReader(f))
    marg = np.array([float(r["margin"]) for r in P])
    if a.pseudo_top_frac:
        keep = marg >= np.quantile(marg, 1 - a.pseudo_top_frac)
    else:  # absolute threshold calibrated on validation (margin >= 0.05 ~ 99% correct there)
        keep = marg >= a.pseudo_min_margin
    pseudo = [(r["panorama_id"], float(r["x"]), float(r["y"])) for r, k in zip(P, keep) if k]
    if not pseudo:
        raise SystemExit("no test predictions pass the pseudo-label threshold")
    print(f"pseudo-labels: {len(pseudo)} of {len(P)} test panoramas (margin >= {marg[keep].min():.4f})", flush=True)
    rows = read_rows(Path(a.split_dir) / "train.csv")
    sources = [real_source(a, "train", rows, 1.0 - a.pseudo_weight - (a.extra_weight if a.extra_regions else 0)), real_source(a, "test", pseudo, a.pseudo_weight)]
    sources += region_sources(a)
    train(a, sources=sources, init=a.checkpoint, tag="selftrain")


def load(path, dev, a=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = BEVLocaliser(pretrained=False, **ck.get("model_cfg", {"in_ch": 1}))
    m.load_state_dict(ck["model"])
    if a is not None:
        # Inference-time adaptation to each map (validate / infer). With no
        # --map-stats given, use what the model was trained with.
        a.default_map_stats = ck.get("train_map_stats", "train")
        if getattr(a, "map_stats", None) is None:
            a.map_stats = a.default_map_stats
        m.adapt = {"map_stats": a.map_stats, "bn": getattr(a, "adapt_bn", "none")}
        if m.adapt != {"map_stats": "train", "bn": "none"}:
            print(f"inference-time adaptation: {m.adapt}", flush=True)
    return m.to(dev)


def adapt_suffix(a):
    """Output-file suffix when the inference-time adaptation differs from
    what the model was trained with, so experiments don't overwrite the
    plain predictions. Call after load()."""
    ms, bn = getattr(a, "map_stats", None) or "train", getattr(a, "adapt_bn", "none")
    sfx = "" if (ms, bn) == (getattr(a, "default_map_stats", "train"), "none") else f"_{ms}_bn-{bn}"
    return sfx + ("_testlike" if getattr(a, "val_map", "train") == "testlike" else "")


def mirror_validation_check(a):
    """Validation counterpart of infer's --mirror-check: how often the mirrored
    search agrees with the plain one, and how often agreeing answers are right
    (calibrates the test agreement number)."""
    model = load(a.checkpoint or Path(a.out) / "bev_last.pt", a.device, a)
    root = Path(a.data_root)
    rows = read_rows(Path(a.split_dir) / "val.csv")
    rows = [rows[i] for i in np.linspace(0, len(rows) - 1, min(a.mirror_check or 500, len(rows))).astype(int)]
    p, _, _, _ = search(model, root, "train", a.out, rows, a.device, border_m=a.border_m)
    pm, _, _, _ = search(model, root, "train", a.out, rows, a.device, border_m=a.border_m, mirror=True)
    b = map_bounds(root, "train")
    pm[:, 1] = b["ymin"] + b["ymax"] - pm[:, 1]
    truth = np.array([(r[1], r[2]) for r in rows])
    agree = np.linalg.norm(pm - p, axis=1) <= 5
    e = np.linalg.norm(p - truth, axis=1)
    return {"n": len(rows), "agreement_within_5m": float(agree.mean()), "within_5m_when_agree": float((e[agree] <= 5).mean()) if agree.any() else None, "within_5m_when_disagree": float((e[~agree] <= 5).mean()) if (~agree).any() else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["cache", "train", "validate", "infer", "selftrain"])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split-dir", help="folder with train.csv / val.csv")
    ap.add_argument("--exclude-json", help="JSON list of panorama ids to drop from training")
    ap.add_argument("--checkpoint")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--window", type=int, default=256, help="final training search window (cells of 5 m)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--max-panos", type=int, default=0)
    ap.add_argument("--extra-regions", nargs="*", help="generated regions (lunar_render.py) to train on as well")
    ap.add_argument("--extra-weight", type=float, default=0.5, help="share of samples from --extra-regions")
    ap.add_argument("--map-aug", type=int, default=1, help="map appearance augmentation (1/0)")
    ap.add_argument("--val-every", type=int, default=0, help="honest validation every N steps (keeps bev_best.pt)")
    ap.add_argument("--val-max", type=int, default=500, help="validation panoramas per periodic check")
    ap.add_argument("--pseudo-csv", help="selftrain: predictions CSV (default OUT/test_predictions.csv)")
    ap.add_argument("--pseudo-top-frac", type=float, default=0.0, help="selftrain: use the most confident fraction instead of --pseudo-min-margin")
    ap.add_argument("--pseudo-min-margin", type=float, default=0.05, help="selftrain: margin threshold (0.05 was ~99%% correct on validation)")
    ap.add_argument("--window-start", type=int, default=96, help="initial training window (cells); grows to --window")
    ap.add_argument("--window-ramp", type=float, default=0.5, help="fraction of training over which the window grows")
    ap.add_argument("--edge-prob", type=float, default=0.15, help="share of training windows allowed to run off the map")
    ap.add_argument("--arch", default="cnn", choices=["cnn", "dino"], help="dino: frozen DINOv2 on panorama and map, sun-conditioned")
    ap.add_argument("--dino-model", default="dinov2_vits14_reg", help="torch.hub DINOv2 model name")
    ap.add_argument("--dino-dim", type=int, default=48, help="PCA dimensions kept of the frozen map features")
    ap.add_argument("--mirror-prob", type=float, default=0.5, help="share of training samples from north-south mirrored maps")
    ap.add_argument("--border-m", type=float, default=500.0, help="no candidate positions closer than this to a map border (0 = off)")
    ap.add_argument("--val-distractor", type=int, default=1, help="validation also searches the test map as a distractor (1/0)")
    ap.add_argument("--mirror-check", type=int, default=0, help="infer/validate: re-search N panoramas mirrored and report agreement")
    ap.add_argument("--neg-per-sample", type=int, default=6, help="distant negative crops per panorama (0 = off)")
    ap.add_argument("--neg-window", type=int, default=32, help="positions per side in each negative crop")
    ap.add_argument("--neg-min-dist", type=float, default=500.0, help="metres from the truth for a negative")
    ap.add_argument("--mine-every", type=int, default=1000, help="steps between hard-negative mining passes (0 = random negatives only)")
    ap.add_argument("--mine-n", type=int, default=4096, help="panoramas searched per mining pass")
    ap.add_argument("--pano-in-ch", type=int, default=2, choices=[1, 2], help="2 adds a local-contrast input channel")
    ap.add_argument("--pseudo-weight", type=float, default=0.3, help="selftrain: share of samples from pseudo-labels")
    ap.add_argument("--val-map", default="train", choices=["train", "testlike"],
                    help="validation searches the training map as is, or degraded to match the test map's texture statistics (honest proxy for the unseen map)")
    ap.add_argument("--map-variants", default="",
                    help="train: extra degraded copies of the training map, e.g. 'b1,b2,b3,b1.5g0.7,b1.5g1.4' (bN = Gaussian blur sigma N px, gN = tone gamma)")
    ap.add_argument("--variant-weight", type=float, default=0.5, help="train: share of the real-map samples that use a degraded copy")
    ap.add_argument("--train-map-stats", default="train", choices=["train", "whiten"],
                    help="train: whiten = each map (and copy) gets its own DINO feature statistics, as --map-stats whiten does at inference; stored in the checkpoint")
    ap.add_argument("--map-stats", default=None, choices=["train", "recentre", "rescale", "whiten"],
                    help="validate/infer: DINO map-feature statistics; train = training-map PCA (as trained), others re-estimate them on each searched map")
    ap.add_argument("--adapt-bn", default="none", choices=["none", "map", "pano", "both"],
                    help="validate/infer: re-estimate BatchNorm statistics (AdaBN) on each searched map and/or on the panoramas being searched")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "cache":
        for part in ["train", "test"]:
            if (Path(a.data_root) / part / "panoramas").exists():
                build_cache(a.data_root, a.out, part, a.workers)
        for r in a.extra_regions or []:
            if (Path(r) / "train/panoramas").exists():
                cache_panoramas(Path(r) / "train/panoramas", region_cache_stem(a.out, r), a.workers)
    elif a.cmd == "train":
        train(a)
    elif a.cmd == "selftrain":
        selftrain(a)
    elif a.cmd == "validate":
        validate(a)
    else:
        infer(a)


if __name__ == "__main__":
    main()
