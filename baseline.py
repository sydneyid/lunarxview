#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

from geometry import Geometry, grid, split_records
from validate_submission import validate_submission

Image.MAX_IMAGE_PIXELS = 150_000_000
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def geometry(root, part, cfg):
    mp = root / part / "map" / f"{part}_map_metadata.json"
    meta = json.loads(mp.read_text())

    def get(path):
        d = meta
        for key in path.split("."):
            d = d[key]
        return float(d)

    try:
        bounds = {k: get(v) for k, v in cfg["metadata_keys"][part].items()}
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(
            f"{mp}: set metadata_keys to exact dot paths for OUTER bounds. Raw metadata: {meta}"
        ) from e
    with Image.open(root / part / "map/map.png") as im:
        w, h = im.size
    g = Geometry(**bounds, width=w, height=h)
    g.validate()
    return g


def files(root, part):
    paths = sorted(
        p for p in (root / part / "panoramas").rglob("*") if p.suffix.lower() == ".png"
    )
    result = {p.name: p for p in paths}
    if not paths or len(result) != len(paths):
        raise ValueError(f"No PNGs or duplicate basenames in {part}")
    return result


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["panorama_id", "x", "y"]:
            raise ValueError(f"Unexpected CSV header: {reader.fieldnames}")
        return [
            {"panorama_id": r["panorama_id"], "x": float(r["x"]), "y": float(r["y"])}
            for r in reader
        ]


def excluded_ids(cfg):
    """Training IDs to drop, normalised to exact filenames ("02986" -> "02986.png")."""
    return {
        i if i.endswith(".png") else f"{i}.png" for i in cfg.get("exclude_train_ids", [])
    }


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["panorama_id", "x", "y"])
        w.writeheader()
        w.writerows(rows)


def inspect(cfg):
    root = Path(cfg["data_root"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    raw = {
        p: json.loads((root / p / "map" / f"{p}_map_metadata.json").read_text())
        for p in ["train", "test"]
    }
    dump(out / "metadata_raw.json", raw)
    report = {
        "raw_metadata": raw,
        "parts": {},
        "expected_counts": {"train": 10808, "test": 10000},
    }
    lookup = {p: files(root, p) for p in ["train", "test"]}
    for part in ["train", "test"]:
        g = geometry(root, part, cfg)
        report["parts"][part] = {
            "count": len(lookup[part]),
            "geometry": g.__dict__,
            "gsd": [g.gx, g.gy],
            "map_sha256": digest(root / part / "map/map.png"),
            "metadata_sha256": digest(
                root / part / "map" / f"{part}_map_metadata.json"
            ),
        }
    rows = read_rows(root / "train/labels.csv")
    ids = [r["panorama_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate label IDs")
    if set(ids) != set(lookup["train"]):
        raise ValueError(
            "Labels must match exact released filenames including extensions; no ID inference. "
            + f"Labels without file: {list(set(ids) - set(lookup['train']))[:5]}; files without label: {list(set(lookup['train']) - set(ids))[:5]}"
        )
    g = geometry(root, "train", cfg)
    if any(
        not np.isfinite([r["x"], r["y"]]).all()
        or not (g.xmin <= r["x"] <= g.xmax and g.ymin <= r["y"] <= g.ymax)
        for r in rows
    ):
        raise ValueError("Invalid/out-of-bounds labels")
    tr, va, gap, cut = split_records(rows, cfg["footprint_m"], cfg["val_fraction"])
    # Panoramas with known rendering artefacts never enter training. Filtering
    # after the split keeps the train/val boundary identical to the original.
    excluded = excluded_ids(cfg)
    unknown = excluded - set(ids)
    if unknown:
        raise ValueError(f"exclude_train_ids not in labels: {sorted(unknown)}")
    dropped = [r for r in tr + gap if r["panorama_id"] in excluded]
    tr = [r for r in tr if r["panorama_id"] not in excluded]
    gap = [r for r in gap if r["panorama_id"] not in excluded]
    report["excluded_from_training"] = sorted(r["panorama_id"] for r in dropped)
    report["labels"] = {
        "header": ["panorama_id", "x", "y"],
        "count": len(rows),
        "sha256": digest(root / "train/labels.csv"),
        "coverage": {
            k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in ["x", "y"]
        },
    }
    report["split"] = {
        "train": len(tr),
        "val": len(va),
        "buffer": len(gap),
        "val_y_min": cut,
        "train_y_max_exclusive": cut - cfg["footprint_m"],
    }
    report["count_warnings"] = [
        p for p, n in report["expected_counts"].items() if len(lookup[p]) != n
    ]
    hints = {
        "train": [-3990, 3980, -9855, 9855, 1594, 3942],
        "test": [-5310, 5370, -26990, 26980, 2136, 10794],
    }
    report["geometry_warnings"] = []
    for part, expected in hints.items():
        gg = geometry(root, part, cfg)
        actual = [gg.xmin, gg.xmax, gg.ymin, gg.ymax, gg.width, gg.height]
        if actual != expected:
            report["geometry_warnings"].append(
                {
                    "part": part,
                    "user_supplied_hint": expected,
                    "actual_metadata_png": actual,
                }
            )
        report["parts"][part]["centre_xy"] = [
            (gg.xmin + gg.xmax) / 2,
            (gg.ymin + gg.ymax) / 2,
        ]
    report["public_documentation_files"] = [
        str(p.relative_to(root))
        for p in root.rglob("*")
        if p.suffix.lower() in [".md", ".txt", ".pdf"]
    ]
    report["projection_and_heading"] = (
        "Not inferred; review public documentation. Sector pooling does not require known north or equirectangular projection."
    )
    for name, data in [("train", tr), ("val", va), ("buffer", gap)]:
        write_csv(out / f"{name}.csv", data)
    dump(out / "inspection.json", report)
    dump(out / "config.json", cfg)
    print("Dataset inspection complete. Report saved to inspection.json.")


def tensor(im):
    return (
        torch.from_numpy(np.asarray(im, dtype=np.float32).copy() / 255).permute(2, 0, 1)
        - MEAN
    ) / STD


def patch(im, g, x, y, cfg):
    l, t, r, b = g.crop_box(x, y, cfg["footprint_m"])
    il = max(0, int(np.floor(l)))
    it = max(0, int(np.floor(t)))
    ir = min(im.width, int(np.ceil(r)))
    ib = min(im.height, int(np.ceil(b)))
    if ir <= il or ib <= it:
        raise ValueError("Crop outside map")
    pl = max(0, int(np.ceil(il - l)))
    pt = max(0, int(np.ceil(it - t)))
    pr = max(0, int(np.ceil(r - ir)))
    pb = max(0, int(np.ceil(b - ib)))
    a = np.pad(
        np.asarray(im.crop((il, it, ir, ib))), ((pt, pb), (pl, pr), (0, 0)), mode="edge"
    )
    local = (l - il + pl, t - it + pt, r - il + pl, b - it + pt)
    # PIL box is in pixel-edge coordinates; output remains centred exactly at x,y.
    return tensor(
        Image.fromarray(a).resize(
            (cfg["map_size"], cfg["map_size"]), Image.Resampling.BILINEAR, box=local
        )
    )


def panorama(path, cfg):
    with Image.open(path) as f:
        im = f.convert("RGB")
    sectors = []
    for k in range(cfg["sectors"]):
        l = round(k * im.width / cfg["sectors"])
        r = round((k + 1) * im.width / cfg["sectors"])
        if r <= l:
            raise ValueError("Panorama too narrow")
        sectors.append(
            tensor(
                im.crop((l, 0, r, im.height)).resize(
                    (cfg["sector_size"], cfg["sector_size"]), Image.Resampling.BILINEAR
                )
            )
        )
    return torch.stack(sectors)


class Pairs(Dataset):
    def __init__(self, root, rows, cfg):
        self.lookup = files(root, "train")
        self.rows = rows
        self.cfg = cfg
        self.path = root / "train/map/map.png"
        self.g = geometry(root, "train", cfg)
        self.im = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.im is None:
            with Image.open(self.path) as f:
                self.im = f.convert("RGB")
        r = self.rows[i]
        item = (
            panorama(self.lookup[r["panorama_id"]], self.cfg),
            patch(self.im, self.g, r["x"], r["y"], self.cfg),
            torch.tensor([r["x"], r["y"]], dtype=torch.float32),
        )
        near = self.cfg.get("near_negative_m")
        if near:
            # A map crop a short distance from the true position, used as a hard
            # negative so the model learns to separate nearby locations.
            nx, ny = near_point(self.g, r["x"], r["y"], *near)
            item += (patch(self.im, self.g, nx, ny, self.cfg),)
        return item


def near_point(g, x, y, lo, hi):
    """Random point lo..hi metres from (x, y), inside the map."""
    for _ in range(32):
        d = lo + (hi - lo) * torch.rand(1).item()
        a = 2 * math.pi * torch.rand(1).item()
        nx, ny = x + d * math.cos(a), y + d * math.sin(a)
        if (
            g.xmin + g.gx / 2 <= nx <= g.xmax - g.gx / 2
            and g.ymin + g.gy / 2 <= ny <= g.ymax - g.gy / 2
        ):
            return nx, ny
    raise ValueError("Could not place a near negative inside the map")


class Candidates(Dataset):
    def __init__(self, root, part, cfg):
        self.path = root / part / "map/map.png"
        self.g = geometry(root, part, cfg)
        self.cfg = cfg
        self.im = None
        self.xy = np.asarray(grid(self.g, cfg["stride_m"]), dtype=np.float64)

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, i):
        if self.im is None:
            with Image.open(self.path) as f:
                self.im = f.convert("RGB")
        return patch(self.im, self.g, *self.xy[i], self.cfg)


class Points(Candidates):
    """Map crops centred on arbitrary (x, y) points in metres."""

    def __init__(self, root, part, cfg, xy):
        super().__init__(root, part, cfg)
        self.xy = np.asarray(xy, dtype=np.float64)


class Queries(Dataset):
    def __init__(self, lookup, ids, cfg):
        self.lookup = lookup
        self.ids = ids
        self.cfg = cfg

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return panorama(self.lookup[self.ids[i]], self.cfg)


class Model(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()

        def enc():
            net = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            net.fc = nn.Linear(net.fc.in_features, cfg["embedding_dim"])
            return net

        self.pano = enc()
        self.map = enc()

    def query(self, x):
        b, s, c, h, w = x.shape
        return F.normalize(
            self.pano(x.reshape(b * s, c, h, w)).reshape(b, s, -1).mean(1), dim=1
        )

    def overhead(self, x):
        return F.normalize(self.map(x), dim=1)


def contrastive(q, m, xy, cfg, near=None):
    logits = q @ m.T / cfg["temperature"]
    d = torch.cdist(xy, xy)
    pos = d <= cfg["positive_radius_m"]
    disjoint = (xy[:, None] - xy[None, :]).abs().amax(2) >= cfg["footprint_m"]
    keep = pos | ((d >= cfg["ignore_radius_m"]) & disjoint)

    def loss(z, extra=None):
        denom = z.masked_fill(~keep, -torch.inf)
        if extra is not None:
            denom = torch.cat([denom, extra], 1)
        return (
            torch.logsumexp(denom, 1)
            - torch.logsumexp(z.masked_fill(~pos, -torch.inf), 1)
        ).mean()

    # Each panorama's own near-miss crop is an extra negative for that panorama.
    extra = None if near is None else (q * near).sum(1, keepdim=True) / cfg["temperature"]
    return (loss(logits, extra) + loss(logits.T)) / 2


def loader(ds, cfg, training=False):
    gen = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(
        ds,
        batch_size=cfg["batch_size"] if training else cfg["eval_batch_size"],
        shuffle=training,
        num_workers=cfg["workers"],
        pin_memory=cfg["device"].startswith("cuda"),
        generator=gen,
    )


def check_config(ck, cfg):
    for k in ["footprint_m", "map_size", "sector_size", "sectors", "embedding_dim"]:
        if ck["config"][k] != cfg[k]:
            raise ValueError(f"Checkpoint config mismatch: {k}")


def cache_map(model, root, part, cfg, weight_hash):
    ds = Candidates(root, part, cfg)
    out = Path(cfg["output_dir"]) / "cache"
    out.mkdir(parents=True, exist_ok=True)
    key = {
        "weights": weight_hash,
        "map": digest(ds.path),
        "geometry": ds.g.__dict__,
        "preprocess": {
            k: cfg[k] for k in ["footprint_m", "map_size", "stride_m", "embedding_dim"]
        },
        "version": 1,
        "source": digest(Path(__file__)),
        "geometry_source": digest(Path(__file__).with_name("geometry.py")),
        "torch": str(torch.__version__),
    }
    path = out / f"{part}_{signature(key)}.pt"
    if path.exists():
        print(f"Loading cached {part} map embeddings", flush=True)
        c = torch.load(path, map_location="cpu", weights_only=False)
        if c["key"] != key:
            raise ValueError("Cache key mismatch")
        return c["features"], c["xy"]
    feats = []
    model.eval()
    with torch.inference_mode():
        for step, b in enumerate(loader(ds, cfg)):
            feats.append(model.overhead(b.to(cfg["device"])).cpu())
            if step % 25 == 0:
                print(
                    f"Encode {part} map: {min((step + 1) * cfg['eval_batch_size'], len(ds))}/{len(ds)}",
                    flush=True,
                )
    feats = torch.cat(feats)
    xy = torch.from_numpy(ds.xy)
    tmp = path.with_suffix(".tmp")
    torch.save({"features": feats, "xy": xy, "key": key}, tmp)
    tmp.replace(path)
    return feats, xy


def retrieve(model, root, part, ids, cfg, weight_hash, refine=True):
    features, xy = cache_map(model, root, part, cfg, weight_hash)
    features = features.to(cfg["device"])
    tops = []
    queries = []
    model.eval()
    with torch.inference_mode():
        for step, b in enumerate(loader(Queries(files(root, part), ids, cfg), cfg)):
            q = model.query(b.to(cfg["device"]))
            queries.append(q.cpu())
            ix = (q @ features.T).topk(min(10, len(xy)), dim=1).indices.cpu()
            tops.append(xy[ix].numpy())
            if step % 25 == 0:
                print(
                    f"Retrieve {part}: {min((step + 1) * cfg['eval_batch_size'], len(ids))}/{len(ids)}",
                    flush=True,
                )
    tops = np.concatenate(tops)
    pred = tops[:, 0]
    if refine and cfg.get("refine_levels"):
        pred = refine_positions(model, root, part, torch.cat(queries), tops, cfg)
    return pred, tops, xy.numpy()


def square_offsets(radius, stride):
    """(dx, dy) offsets on a square grid of spacing stride, always including (0, 0)."""
    a = np.arange(0, radius + 1e-9, stride)
    a = np.concatenate([-a[:0:-1], a])
    return np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)


def refine_points(centres, radius, stride, lo, hi):
    """Fine grid around each centre. centres: (N, K, 2) -> points (N, K*M, 2),
    unique points (U, 2) and index (N, K*M) into them."""
    off = square_offsets(radius, stride)
    pts = np.clip(centres[:, :, None] + off[None, None], lo, hi)
    pts = pts.reshape(len(centres), -1, 2)
    uniq, inv = np.unique(np.round(pts, 3).reshape(-1, 2), axis=0, return_inverse=True)
    return pts, uniq, np.asarray(inv).reshape(pts.shape[:2])


def refine_positions(model, root, part, q, tops, cfg):
    """Coarse-to-fine search: re-score fine grids around the top coarse matches.

    Level 1 searches around the best refine_topk coarse grid points; each later
    level searches around the previous level's best point only.
    """
    g = geometry(root, part, cfg)
    lo = np.array([g.xmin + g.gx / 2, g.ymin + g.gy / 2])
    hi = np.array([g.xmax - g.gx / 2, g.ymax - g.gy / 2])
    dev = cfg["device"]
    centres = tops[:, : cfg.get("refine_topk", 5)]
    best = tops[:, 0]
    model.eval()
    with torch.inference_mode():
        q = q.to(dev)
        for level, (radius, stride) in enumerate(cfg["refine_levels"], 1):
            pts, uniq, inv = refine_points(centres, radius, stride, lo, hi)
            print(
                f"Refine {part} level {level}: {len(uniq):,} map crops "
                f"(±{radius:g} m at {stride:g} m spacing)",
                flush=True,
            )
            feats = []
            for step, b in enumerate(loader(Points(root, part, cfg, uniq), cfg)):
                feats.append(model.overhead(b.to(dev)).half())
                if step % 200 == 0:
                    print(
                        f"  encoded {min((step + 1) * cfg['eval_batch_size'], len(uniq)):,}"
                        f"/{len(uniq):,}",
                        flush=True,
                    )
            feats = torch.cat(feats)
            inv = torch.from_numpy(inv).to(dev)
            choice = []
            for s in range(0, len(q), 256):
                f = feats[inv[s : s + 256]].float()
                choice.append((f @ q[s : s + 256, :, None]).squeeze(-1).argmax(1).cpu())
            choice = torch.cat(choice).numpy()
            best = pts[np.arange(len(pts)), choice]
            centres = best[:, None]
    return best


def competition_penalty(d):
    """Per-panorama penalty from the Lunar X-view scoring page (lower is better)."""
    d = np.asarray(d, dtype=float)
    beta = math.log(100) / 160
    mid = (1 - np.exp(-beta * (d - 5))) / (1 - math.exp(-beta * (100 - 5)))
    return np.where(d <= 5, 0.0, np.where(d >= 100, 1.0, mid))


def metrics(pred, truth, tops, centres, cfg):
    err = np.linalg.norm(pred - truth, axis=1)
    d = np.linalg.norm(tops - truth[:, None], axis=2)
    nearest = np.concatenate(
        [
            np.linalg.norm(t[:, None] - centres[None], axis=2).min(1)
            for t in np.array_split(truth, max(1, int(np.ceil(len(truth) / 64))))
        ]
    )
    return {
        "n": len(err),
        "competition_score_per_10000": float(competition_penalty(err).mean() * 10000),
        "mean_m": float(err.mean()),
        "median_m": float(np.median(err)),
        "percentiles_m": {
            str(p): float(np.percentile(err, p)) for p in [75, 90, 95, 99]
        },
        "success_rates": {
            f"within_{r}m": float((err <= r).mean()) for r in cfg["thresholds_m"]
        },
        "retrieval_recall": {
            f"R@{k}_within_{cfg['recall_radius_m']}m": float(
                (d[:, :k].min(1) <= cfg["recall_radius_m"]).mean()
            )
            for k in [1, 5, 10]
            if k <= tops.shape[1]
        },
        "grid_oracle_mean_m": float(nearest.mean()),
        "grid_oracle_max_m": float(nearest.max()),
    }


def visualise(root, truth, pred, cfg, path):
    g = geometry(root, "train", cfg)
    with Image.open(root / "train/map/map.png") as f:
        im = f.convert("RGB")
    im.thumbnail((1200, 1600))
    draw = ImageDraw.Draw(im)

    def p(xy):
        c, r = g.pixel(*xy)
        return (c + 0.5) * im.width / g.width, (r + 0.5) * im.height / g.height

    for i in np.linspace(0, len(truth) - 1, min(150, len(truth)), dtype=int):
        a = p(truth[i])
        b = p(pred[i])
        draw.line([a, b], fill="yellow", width=1)
        for pt, col in [(a, "lime"), (b, "red")]:
            draw.ellipse((pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3), fill=col)
    draw.rectangle((0, 0, min(im.width, 550), 30), fill="black")
    draw.text(
        (5, 5),
        "Green: truth; red: prediction; yellow: error (up to 150 queries)",
        fill="white",
    )
    im.save(path)


def evaluate(model, root, rows, cfg, weight_hash, name="validation", refine=True):
    ids = [r["panorama_id"] for r in rows]
    truth = np.array([[r["x"], r["y"]] for r in rows])
    pred, tops, centres = retrieve(model, root, "train", ids, cfg, weight_hash, refine)
    result = metrics(pred, truth, tops, centres, cfg)
    if refine and cfg.get("refine_levels"):
        coarse = metrics(tops[:, 0], truth, tops, centres, cfg)
        result["coarse_only"] = {
            k: coarse[k]
            for k in ["competition_score_per_10000", "mean_m", "median_m", "success_rates"]
        }
    out = Path(cfg["output_dir"])
    dump(out / f"{name}_metrics.json", result)
    write_csv(
        out / f"{name}_predictions.csv",
        [
            {"panorama_id": i, "x": float(p[0]), "y": float(p[1])}
            for i, p in zip(ids, pred)
        ],
    )
    visualise(root, truth, pred, cfg, out / f"{name}_map.png")
    print(json.dumps(result, indent=2))
    return result


def train(cfg, resume=None, smoke=False):
    out = Path(cfg["output_dir"])
    root = Path(cfg["data_root"])
    if not (out / "inspection.json").exists():
        raise ValueError("Run inspect first")
    prepared = json.loads((out / "config.json").read_text())
    for key in ["data_root", "footprint_m", "val_fraction", "exclude_train_ids"]:
        if prepared.get(key) != cfg.get(key):
            raise ValueError(f"Preparation config changed: {key}; run inspect again")
    report = json.loads((out / "inspection.json").read_text())
    if digest(root / "train/labels.csv") != report["labels"]["sha256"]:
        raise ValueError("Labels changed; run inspect again")
    for part in ["train", "test"]:
        if digest(root / part / "map/map.png") != report["parts"][part]["map_sha256"]:
            raise ValueError("Map changed; run inspect again")
    rows = read_rows(out / "train.csv")
    leaked = excluded_ids(cfg) & {r["panorama_id"] for r in rows}
    if leaked:
        raise ValueError(f"Excluded panoramas in train.csv: {sorted(leaked)}; run inspect again")
    val = read_rows(out / "val.csv")
    if smoke:
        rows = rows[:32]
        val = val[:8]
    if len(rows) < 2:
        raise ValueError("Need at least two training examples")
    model = Model(cfg, cfg["pretrained"] and not resume).to(cfg["device"])
    optim = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    start = 0
    best = float("inf")
    split_hash = {s: digest(out / f"{s}.csv") for s in ["train", "val"]}
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        check_config(ck, cfg)
        if ck["config"] != cfg or ck["split_sha256"] != split_hash:
            raise ValueError("Resume requires same config and split")
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optimizer"])
        start = ck["epoch"] + 1
        best = ck["best"]
        random.setstate(ck["random"])
        np.random.set_state(ck["numpy"])
        torch.set_rng_state(ck["torch_rng"])
        if cfg["device"].startswith("cuda"):
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
    elif (out / "last.pt").exists():
        raise ValueError(
            "Training checkpoint already exists; use --resume or a fresh --output-dir"
        )
    for epoch in range(start, start + 1 if smoke else cfg["epochs"]):
        model.train()
        losses = []
        epoch_cfg = {**cfg, "seed": cfg["seed"] + epoch}
        for step, batch in enumerate(
            loader(Pairs(root, rows, cfg), epoch_cfg, True)
        ):
            p, m, xy = batch[:3]
            if len(p) < 2:
                continue
            p = p.to(cfg["device"])
            m = m.to(cfg["device"])
            xy = xy.to(cfg["device"])
            optim.zero_grad(set_to_none=True)
            if len(batch) > 3:
                emb = model.overhead(torch.cat([m, batch[3].to(cfg["device"])]))
                mo, near = emb[: len(m)], emb[len(m) :]
            else:
                mo, near = model.overhead(m), None
            loss = contrastive(model.query(p), mo, xy, cfg, near)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optim.step()
            losses.append(loss.item())
            if step % 10 == 0:
                print(f"epoch={epoch} batch={step} loss={loss.item():.5f}", flush=True)
            if smoke and step >= 1:
                break
        if not losses:
            raise ValueError("No training batches")
        temp = out / "weights.tmp"
        torch.save(model.state_dict(), temp)
        wh = digest(temp)
        temp.unlink()
        result = evaluate(
            model,
            root,
            val,
            cfg,
            wh,
            "smoke" if smoke else "validation",
            refine=cfg.get("refine_during_training", False),
        )
        improved = result["median_m"] < best
        best = min(best, result["median_m"])
        ck = {
            "model": model.state_dict(),
            "optimizer": optim.state_dict(),
            "epoch": epoch,
            "best": best,
            "config": cfg,
            "random": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all()
            if cfg["device"].startswith("cuda")
            else [],
            "split_sha256": split_hash,
        }
        temp = out / "checkpoint.tmp"
        torch.save(ck, temp)
        temp.replace(out / "last.pt")
        if improved:
            temp = out / "checkpoint.tmp"
            torch.save(ck, temp)
            temp.replace(out / "best.pt")
        with open(out / "history.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "loss": sum(losses) / len(losses),
                        "validation": result,
                    }
                )
                + "\n"
            )
        print(f"epoch={epoch} loss={sum(losses) / len(losses):.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command", choices=["inspect", "train", "validate", "infer", "smoke"]
    )
    ap.add_argument("--config", default="configs/baseline.json")
    ap.add_argument("--checkpoint")
    ap.add_argument("--resume")
    ap.add_argument(
        "--data-root", help="Public release directory containing train/ and test/"
    )
    ap.add_argument("--output-dir", help="Run directory, outside the public release")
    ap.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for key in ["data_root", "output_dir", "device"]:
        if getattr(a, key) is not None:
            cfg[key] = getattr(a, key)
    if cfg["device"] == "auto":
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {cfg['device']}", flush=True)
    for key in ["data_root", "output_dir"]:
        cfg[key] = str(Path(cfg[key]).expanduser().resolve())
    root_abs = Path(cfg["data_root"]).resolve()
    output_abs = Path(cfg["output_dir"]).resolve()
    if root_abs == output_abs or root_abs in output_abs.parents:
        raise ValueError("output_dir must be outside original public release")
    for key in [
        "footprint_m",
        "stride_m",
        "map_size",
        "sector_size",
        "sectors",
        "batch_size",
        "eval_batch_size",
        "temperature",
    ]:
        if cfg[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if not 0 < cfg["val_fraction"] < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_all(cfg["seed"])
    if cfg["positive_radius_m"] >= cfg["ignore_radius_m"]:
        raise ValueError("Positive radius must be smaller than ignore radius")
    for level in cfg.get("refine_levels") or []:
        if len(level) != 2 or level[0] < 0 or level[1] <= 0:
            raise ValueError("refine_levels entries must be [radius_m >= 0, stride_m > 0]")
    if cfg.get("refine_topk", 5) < 1:
        raise ValueError("refine_topk must be at least 1")
    near = cfg.get("near_negative_m")
    if near and not (cfg["positive_radius_m"] < near[0] < near[1]):
        raise ValueError("near_negative_m must be [min, max] with positive_radius_m < min < max")
    if a.command == "inspect":
        inspect(cfg)
        return
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    dump(
        Path(cfg["output_dir"]) / "environment.json",
        {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "device": cfg["device"],
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        },
    )
    if a.command in ["train", "smoke"]:
        train(cfg, a.resume, a.command == "smoke")
        return
    path = Path(a.checkpoint or Path(cfg["output_dir"]) / "best.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    check_config(ck, cfg)
    model = Model(cfg).to(cfg["device"])
    model.load_state_dict(ck["model"])
    root = Path(cfg["data_root"])
    if a.command == "validate":
        for s, h in ck["split_sha256"].items():
            if digest(Path(cfg["output_dir"]) / f"{s}.csv") != h:
                raise ValueError("Split differs from checkpoint")
        evaluate(
            model,
            root,
            read_rows(Path(cfg["output_dir"]) / "val.csv"),
            cfg,
            digest(path),
        )
    else:
        ids = sorted(files(root, "test"))
        pred, _, _ = retrieve(model, root, "test", ids, cfg, digest(path))
        assert len(pred) == len(ids) and np.isfinite(pred).all()
        dest = Path(cfg["output_dir"]) / "test_predictions.csv"
        write_csv(
            dest,
            [
                {"panorama_id": i, "x": float(p[0]), "y": float(p[1])}
                for i, p in zip(ids, pred)
            ],
        )
        submission = Path(cfg["output_dir"]) / "test_submission.json"
        dump(
            submission,
            {i: {"x": float(p[0]), "y": float(p[1])} for i, p in zip(ids, pred)},
        )
        validate_submission(submission, root / "test/panoramas")
        print(f"Submission JSON: {submission}", flush=True)
        dump(
            dest.with_suffix(".provenance.json"),
            {"checkpoint_sha256": digest(path), "config": cfg, "n": len(ids)},
        )
        print(f"Wrote {len(ids)} predictions to {dest}")


if __name__ == "__main__":
    main()
