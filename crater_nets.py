#!/usr/bin/env python3
"""Learned crater detectors for crater-constellation localisation.

Two small U-Nets with CenterNet-style outputs (centre heatmap + log size),
trained only on data from lunar_render.py, where every crater is known:

  map  : shaded 5 m/px map -> crater centres + diameter (m).
         Only north-south flips are used as augmentation: the map sun is
         always in the east, so east-west flips or rotations would teach a
         crater appearance that never occurs.
  pano : ground band of a full-resolution panorama (rows 340..706 of 706)
         -> visible crater centres + horizontal angular width (deg).

Train:
  python crater_nets.py train-map  --regions runs/dem_data/* --out runs/craternet/map.pt
  python crater_nets.py train-pano --regions runs/dem_data/* --out runs/craternet/pano.pt
Evaluate on held-out regions (precision / recall against the generator's truth):
  python crater_nets.py eval-map  --regions runs/dem_val/*  --model runs/craternet/map.pt
  python crater_nets.py eval-pano --regions runs/dem_val/*  --model runs/craternet/pano.pt
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

Image.MAX_IMAGE_PIXELS = None
RES = 5.0
CAM_H = 2.5
BAND = (340, 706)  # panorama rows holding craters 8-300 m away (+ margin)


# ============================================================ network


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """4-level U-Net, full-resolution output: [heat logit, log size]."""

    def __init__(self, ch=(32, 64, 128, 256)):
        super().__init__()
        self.enc = nn.ModuleList()
        c_in = 1
        for c in ch:
            self.enc.append(block(c_in, c))
            c_in = c
        self.mid = block(ch[-1], ch[-1])
        self.dec = nn.ModuleList(block(ch[i] + (ch[i + 1] if i + 1 < len(ch) else ch[-1]), ch[i]) for i in reversed(range(len(ch))))
        self.head = nn.Conv2d(ch[0], 2, 1)
        nn.init.constant_(self.head.bias, 0.0)
        with torch.no_grad():
            self.head.bias[0] = -4.0  # rare positives: start with low heat

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for d, s in zip(self.dec, reversed(skips)):
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = d(torch.cat([x, s], 1))
        return self.head(x)


def focal_loss(logit, target, alpha=2, beta=4):
    """CenterNet penalty-reduced focal loss on a Gaussian heatmap."""
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1 - pos
    pl = -torch.log(p) * (1 - p) ** alpha * pos
    nl = -torch.log(1 - p) * p**alpha * (1 - target) ** beta * neg
    n = pos.sum().clamp_min(1)
    return (pl.sum() + nl.sum()) / n


def draw_targets(h, w, centres, sig_x, sig_y, logsize):
    """Gaussian heat (1.0 at the rounded centre), size targets and mask."""
    heat = np.zeros((h, w), np.float32)
    size = np.zeros((h, w), np.float32)
    mask = np.zeros((h, w), np.float32)
    for (cu, cv), sx, sy, ls in zip(centres, sig_x, sig_y, logsize):
        iu, iv = int(round(cu)), int(round(cv))
        if not (0 <= iu < w and 0 <= iv < h):
            continue
        rx, ry = int(3 * sx) + 1, int(3 * sy) + 1
        u0, u1, v0, v1 = max(0, iu - rx), min(w, iu + rx + 1), max(0, iv - ry), min(h, iv + ry + 1)
        uu, vv = np.meshgrid(np.arange(u0, u1), np.arange(v0, v1))
        g = np.exp(-((uu - iu) ** 2) / (2 * sx * sx) - ((vv - iv) ** 2) / (2 * sy * sy))
        heat[v0:v1, u0:u1] = np.maximum(heat[v0:v1, u0:u1], g)
        heat[iv, iu] = 1.0
        size[iv, iu] = ls
        mask[iv, iu] = 1.0
    return heat, size, mask


def peaks(heat, thr, k=5):
    pooled = F.max_pool2d(heat[None, None], k, 1, k // 2)[0, 0]
    keep = (heat == pooled) & (heat > thr)
    vs, us = torch.nonzero(keep, as_tuple=True)
    return us, vs, heat[vs, us]


def robust_norm(a):
    a = a.astype(np.float32)
    med = np.median(a)
    q1, q3 = np.percentile(a, [25, 75])
    return ((a - med) / max((q3 - q1) / 1.349, 1e-3)).astype(np.float32)


# ============================================================ data


def load_region(path):
    p = Path(path)
    meta = json.loads((p / "train/map/train_map_metadata.json").read_text())["bounds_metres"]
    img = np.asarray(Image.open(p / "train/map/map.png").convert("L"))
    cr = np.loadtxt(p / "craters.csv", delimiter=",", skiprows=1, ndmin=2) if (p / "craters.csv").exists() else np.zeros((0, 3))
    u = (cr[:, 0] - meta["xmin"]) / RES - 0.5
    v = (meta["ymax"] - cr[:, 1]) / RES - 0.5
    return {"path": p, "bounds": meta, "img": img, "cu": u, "cv": v, "d": cr[:, 2]}


class MapSet(torch.utils.data.Dataset):
    def __init__(self, regions, crop=256, n=100000):
        self.r = [load_region(p) for p in regions]
        self.r = [r for r in self.r if min(r["img"].shape) > crop]
        self.norm = [robust_norm(r["img"]) for r in self.r]
        self.crop, self.n = crop, n
        self.w = np.array([r["img"].size for r in self.r], float)
        self.w /= self.w.sum()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        k = np.random.choice(len(self.r), p=self.w)
        r, img = self.r[k], self.norm[k]
        H, W = img.shape
        c = self.crop
        v0, u0 = np.random.randint(0, H - c), np.random.randint(0, W - c)
        x = img[v0 : v0 + c, u0 : u0 + c].copy()
        cu, cv = r["cu"] - u0, r["cv"] - v0
        sel = (cu > -5) & (cu < c + 5) & (cv > -5) & (cv < c + 5)
        cu, cv, d = cu[sel], cv[sel], r["d"][sel]
        if np.random.rand() < 0.5:  # north-south flip keeps the sun in the east
            x = x[::-1].copy()
            cv = c - 1 - cv
        x = x * np.exp(np.random.uniform(-0.2, 0.2)) + np.random.normal(0, 0.05, x.shape)
        rad = d / 2 / RES
        sig = np.maximum(0.8, rad / 2)
        heat, size, mask = draw_targets(c, c, list(zip(cu, cv)), sig, sig, np.log(d))
        return torch.from_numpy(x.astype(np.float32))[None], torch.from_numpy(heat), torch.from_numpy(size), torch.from_numpy(mask)


def pano_labels(region, split="train"):
    p = Path(region)
    info = json.loads((p / "render_info.json").read_text())
    out = []
    for pid, v in info["panoramas"].items():
        if v["split"] == split:
            out.append((p / split / "panoramas" / pid, v["visible_craters"]))
    return out


class PanoSet(torch.utils.data.Dataset):
    def __init__(self, regions, split="train", crop_w=1024, n=100000):
        self.items = [it for r in regions for it in pano_labels(r, split)]
        self.pos = [it for it in self.items if it[1]]
        self.crop_w, self.n = crop_w, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        # Craters are rare in a random crop: 80% of crops are centred near one.
        use_pos = self.pos and np.random.rand() < 0.8
        path, labs = (self.pos if use_pos else self.items)[np.random.randint(len(self.pos if use_pos else self.items))]
        a = np.asarray(Image.open(path).convert("L"))
        W = a.shape[1]
        band = a[BAND[0] : BAND[1]].astype(np.float32) / 255
        cw = self.crop_w
        if use_pos:
            o = labs[np.random.randint(len(labs))]
            s = int(o["col"] - np.random.randint(64, cw - 64)) % W
        else:
            s = np.random.randint(W)
        band = np.roll(band, -s, axis=1)[:, :cw]
        cols = np.array([(o["col"] - s) % W for o in labs]) if labs else np.zeros(0)
        rows = np.array([o["row"] - BAND[0] for o in labs]) if labs else np.zeros(0)
        wdeg = np.array([math.degrees(2 * math.atan(o["diameter_m"] / 2 / o["range_m"])) for o in labs]) if labs else np.zeros(0)
        sel = (cols < cw) & (rows >= 0) & (rows < band.shape[0])
        cols, rows, wdeg = cols[sel], rows[sel], wdeg[sel]
        if np.random.rand() < 0.5:  # mirror: mirrored scene, mirrored labels
            band = band[:, ::-1].copy()
            cols = cw - 1 - cols
        # photometric augmentation (lighting differs between scenes)
        band = np.clip(band**math.exp(np.random.uniform(-0.3, 0.3)) * math.exp(np.random.uniform(-0.5, 0.3)), 0, 1)
        band = band + np.random.normal(0, np.random.uniform(0, 0.02), band.shape)
        x = (band - band.mean()) / max(band.std(), 1e-3)
        wpx = wdeg * W / 360
        heat, size, mask = draw_targets(band.shape[0], cw, list(zip(cols, rows)), np.maximum(1.5, wpx / 5), np.maximum(1.5, wpx / 15), np.log(np.maximum(wdeg, 1e-3)))
        return torch.from_numpy(x.astype(np.float32))[None], torch.from_numpy(heat), torch.from_numpy(size), torch.from_numpy(mask)


# ============================================================ training


def train(kind, regions, out, steps, batch, lr, device, workers):
    ds = MapSet(regions) if kind == "map" else PanoSet(regions)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, worker_init_fn=lambda i: np.random.seed(torch.initial_seed() % 2**31 + i))
    model = UNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    t0 = time.time()
    it = iter(dl)
    for step in range(steps):
        x, heat, size, mask = (t.to(device) for t in next(it))
        y = model(x)
        lh = focal_loss(y[:, 0], heat)
        ls = (F.l1_loss(y[:, 1], size, reduction="none") * mask).sum() / mask.sum().clamp_min(1)
        loss = lh + ls
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"{kind} step {step}/{steps} heat {lh.item():.3f} size {ls.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "model": model.state_dict()}, out)
    print(f"saved {out}", flush=True)


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = UNet()
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


# ============================================================ inference


@torch.no_grad()
def detect_map(model, img, bounds, thr=0.3, tile=512, overlap=32, device="cpu"):
    """Crater catalogue (N,4) [x m, y m, diameter m, score] for a whole map."""
    x = torch.from_numpy(robust_norm(np.asarray(img)))
    H, W = x.shape
    heat = torch.zeros(H, W)
    size = torch.zeros(H, W)
    for v0 in range(0, H, tile - 2 * overlap):
        for u0 in range(0, W, tile - 2 * overlap):
            v1, u1 = min(H, v0 + tile), min(W, u0 + tile)
            a, b = max(0, v1 - tile), max(0, u1 - tile)
            y = model(x[a:v1, b:u1][None, None].to(device))[0].cpu()
            ia, ib = (0 if a == 0 else overlap), (0 if b == 0 else overlap)
            heat[a + ia : v1, b + ib : u1] = torch.sigmoid(y[0, ia:, ib:])
            size[a + ia : v1, b + ib : u1] = y[1, ia:, ib:]
    us, vs, sc = peaks(heat, thr, 3)
    d = torch.exp(size[vs, us])
    us, vs = us.numpy(), vs.numpy()
    return np.c_[bounds["xmin"] + (us + 0.5) * RES, bounds["ymax"] - (vs + 0.5) * RES, d.numpy(), sc.numpy()]


@torch.no_grad()
def detect_pano(model, img, thr=0.3, tile=2048, device="cpu"):
    """Observations (N,4) [bearing deg, flat-ground range m, angular width deg, score]."""
    a = np.asarray(img)
    W, rows = a.shape[1], a.shape[0]
    band = a[BAND[0] : BAND[1]].astype(np.float32) / 255
    x = torch.from_numpy(((band - band.mean()) / max(band.std(), 1e-3)).astype(np.float32))
    pad = 64
    xp = torch.cat([x[:, -pad:], x, x[:, :pad]], 1)  # wrap around 360 deg
    heat = torch.zeros_like(x)
    size = torch.zeros_like(x)
    for u0 in range(0, W, tile):
        u1 = min(W, u0 + tile)
        y = model(xp[:, u0 : u1 + 2 * pad][None, None].to(device))[0].cpu()
        heat[:, u0:u1] = torch.sigmoid(y[0, :, pad : pad + (u1 - u0)])
        size[:, u0:u1] = y[1, :, pad : pad + (u1 - u0)]
    us, vs, sc = peaks(heat, thr, 7)
    f = W / (2 * math.pi)
    obs = []
    for u, v, s in zip(us.tolist(), vs.tolist(), sc.tolist()):
        row = v + BAND[0]
        phi = math.atan((rows / 2 - (row + 0.5)) / f)
        if phi >= -1e-3:
            continue
        obs.append((((u + 0.5 - W / 2) * 360 / W) % 360, CAM_H / math.tan(-phi), math.exp(size[v, u].item()), s))
    return np.asarray(obs, np.float64).reshape(-1, 4)


# ============================================================ evaluation


def eval_map(model, regions, device, thr):
    from scipy.spatial import cKDTree

    tp = fp = fn = 0
    rel = []
    for rp in regions:
        r = load_region(rp)
        cat = detect_map(model, r["img"], r["bounds"], thr, device=device)
        truth = np.c_[r["bounds"]["xmin"] + (r["cu"] + 0.5) * RES, r["bounds"]["ymax"] - (r["cv"] + 0.5) * RES, r["d"]]
        if not len(cat) or not len(truth):
            fn += len(truth)
            fp += len(cat)
            continue
        dt, it = cKDTree(cat[:, :2]).query(truth[:, :2])
        hit = dt <= np.maximum(truth[:, 2] / 2, 7.5)
        tp += hit.sum()
        fn += (~hit).sum()
        dd, _ = cKDTree(truth[:, :2]).query(cat[:, :2])
        fp += (dd > 10).sum()
        rel += list(np.abs(np.log(cat[it[hit], 2] / truth[hit, 2])))
    return {"recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1), "median_size_error_pct": 100 * (math.exp(np.median(rel)) - 1) if rel else None}


def eval_pano(model, regions, device, thr, split="test"):
    tp = fp = fn = 0
    for rp in regions:
        for path, labs in pano_labels(rp, split):
            img = np.asarray(Image.open(path).convert("L"))
            W = img.shape[1]
            obs = detect_pano(model, img, thr, device=device)
            tb = np.array([((o["col"] + 0.5 - W / 2) * 360 / W) % 360 for o in labs])
            tw = np.array([math.degrees(2 * math.atan(o["diameter_m"] / 2 / o["range_m"])) for o in labs])
            used = np.zeros(len(labs), bool)
            for b, _, w, _ in obs:
                if len(tb):
                    db = np.abs((tb - b + 180) % 360 - 180)
                    j = np.argmin(np.where(used, np.inf, db))
                    if not used[j] and db[j] <= max(tw[j] / 2, 0.3):
                        used[j] = True
                        tp += 1
                        continue
                fp += 1
            fn += (~used).sum()
    return {"recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1), "true_craters": int(tp + fn)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["train-map", "train-pano", "eval-map", "eval-pano"])
    ap.add_argument("--regions", nargs="+", required=True)
    ap.add_argument("--out", default="runs/craternet/model.pt")
    ap.add_argument("--model")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    regions = [r for r in a.regions if (Path(r) / "render_info.json").exists()]
    if a.cmd.startswith("train"):
        train(a.cmd.split("-")[1], regions, a.out, a.steps, a.batch, a.lr, a.device, a.workers)
    else:
        m = load_model(a.model, a.device)
        res = eval_map(m, regions, a.device, a.thr) if a.cmd == "eval-map" else eval_pano(m, regions, a.device, a.thr)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
