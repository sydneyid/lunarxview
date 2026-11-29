#!/usr/bin/env python3
"""Train-vs-test shift analysis in the BEV model's own feature space (no test
labels needed) - analysis script 3, after analyze_maps.py / analyze_panoramas.py.

Feature groups, each compared between the training and the test region:

  panoramas (a sample per split)
    pano_simple    brightness, contrast, dark fraction, lit-side azimuth/strength
    pano_sun       measured sun direction (from the bev.py sun cache)
    pano_dino      frozen DINO tokens, pooled (dino arch only)
    pano_encoder   the trained panorama encoder output, pooled
    pano_template  the BEV template the model correlates with the map, pooled
  maps (320 m tiles)
    map_raw        brightness/contrast before and after per-map normalisation,
                   gradient energy and east-west vs north-south shading
    map_dino       PCA-whitened DINO map features under the training-map PCA
    map_head       the trained map head output (what templates are matched to)

Per group:
  - adversarial validation: cross-validated AUC of a logistic regression that
    tries to tell train from test (0.5 = indistinguishable, 1.0 = fully
    separable), plus the features it relies on most;
  - standardised mean difference (SMD) and KS statistic per feature, largest
    first;
  - out-of-range fraction: share of test samples farther from every training
    sample than 95% of training samples are from their nearest training
    neighbour (in a whitened PCA space) - i.e. outside the training range.

If test predictions exist (bev.py infer), it also reports whether low-margin
test panoramas are the out-of-range ones, and what the "hub" map tiles that
attract many predictions look like compared with the rest of the test map.

Usage (inside the Apollo workspace, after source /scratch/bev_env.sh):
  python analyze_shift.py --data-root $DATA --run /scratch/runs/bev_dino \
      --checkpoint /scratch/runs/bev_dino/bev_best.pt --out /scratch/runs/shift_report
Outputs in --out: shift_report.json (and the summary printed to the log).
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

import bev

TILE = 64  # map pixels per tile (320 m)


# ---------------------------------------------------------------- statistics


def auc(scores, labels):
    """ROC AUC via ranks (labels 1 = test)."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = labels.sum()
    n0 = len(labels) - n1
    return float((ranks[labels == 1].sum() - n1 * (n1 + 1) / 2) / max(n0 * n1, 1))


def adversarial_auc(Xtr, Xte, folds=5, seed=0, steps=300, wd=1e-3):
    """Cross-validated AUC of an L2 logistic regression separating train from
    test, and the mean standardised weight per feature."""
    X = np.concatenate([Xtr, Xte]).astype(np.float64)
    y = np.concatenate([np.zeros(len(Xtr)), np.ones(len(Xte))])
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-8)
    rng = np.random.default_rng(seed)
    fold = rng.permutation(len(X)) % folds
    pred = np.zeros(len(X))
    weights = []
    for k in range(folds):
        tr, te = fold != k, fold == k
        xt = torch.tensor(X[tr], dtype=torch.float32)
        yt = torch.tensor(y[tr], dtype=torch.float32)
        pos_w = torch.tensor((1 - y[tr]).sum() / max(y[tr].sum(), 1), dtype=torch.float32)  # balance classes
        w = torch.zeros(X.shape[1], requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(xt @ w + b, yt, pos_weight=pos_w) + wd * (w**2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            pred[te] = (torch.tensor(X[te], dtype=torch.float32) @ w + b).numpy()
        weights.append(w.detach().numpy())
    return auc(pred, y), np.mean(weights, 0)


def ks_stat(a, b):
    """Two-sample Kolmogorov-Smirnov statistic (max CDF gap)."""
    grid = np.sort(np.concatenate([a, b]))
    ca = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.abs(ca - cb).max())


def out_of_range(Xtr, Xte, dims=16, q=0.95):
    """Per-test-sample flag: nearest-training-neighbour distance above the
    q-quantile of training nearest-neighbour distances (whitened PCA space)."""
    from scipy.spatial import cKDTree

    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-8)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    if A.shape[1] > dims:
        _, s, vt = np.linalg.svd(A - A.mean(0), full_matrices=False)
        P = vt[:dims].T / np.maximum(s[:dims] / math.sqrt(len(A)), 1e-8)
        A, B = A @ P, B @ P
    tree = cKDTree(A)
    d_tr = tree.query(A, k=2)[0][:, 1]
    d_te = tree.query(B, k=1)[0]
    thr = np.quantile(d_tr, q)
    return d_te > thr, d_te, thr


def compare(name, Xtr, Xte, names=None, top=8):
    Xtr, Xte = np.asarray(Xtr, np.float64), np.asarray(Xte, np.float64)
    keep = np.isfinite(Xtr).all(0) & np.isfinite(Xte).all(0) & (np.concatenate([Xtr, Xte]).std(0) > 1e-9)
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    names = [n for n, k in zip(names or [f"{name}[{i}]" for i in range(len(keep))], keep) if k]
    if Xtr.shape[1] == 0:
        return {"note": "no varying features"}, None
    pooled = np.sqrt((Xtr.var(0) + Xte.var(0)) / 2) + 1e-12
    smd = (Xte.mean(0) - Xtr.mean(0)) / pooled
    ks = np.array([ks_stat(Xtr[:, i], Xte[:, i]) for i in range(Xtr.shape[1])])
    a, w = adversarial_auc(Xtr, Xte)
    oor, d_te, thr = out_of_range(Xtr, Xte)
    order = np.argsort(-np.abs(smd))[:top]
    res = {
        "n_train": len(Xtr),
        "n_test": len(Xte),
        "n_features": Xtr.shape[1],
        "adversarial_auc": round(a, 3),
        "mean_abs_smd": round(float(np.abs(smd).mean()), 3),
        "max_ks": round(float(ks.max()), 3),
        "test_out_of_training_range": round(float(oor.mean()), 3),
        "largest_shifts": [{"feature": names[i], "smd": round(float(smd[i]), 3), "ks": round(float(ks[i]), 3), "train_mean": round(float(Xtr[:, i].mean()), 4), "test_mean": round(float(Xte[:, i].mean()), 4)} for i in order],
        "classifier_relies_on": [names[i] for i in np.argsort(-np.abs(w))[:5]],
    }
    return res, (oor, d_te)


# ---------------------------------------------------------------- panoramas


def pano_simple(band_u8):
    """Hand features of a uint8 ground band (rows, PW), north at the centre column."""
    x = band_u8.astype(np.float32) / 255
    col = x.mean(0)
    az = np.radians((np.arange(len(col)) + 0.5 - len(col) / 2) * 360 / len(col))
    c = col - col.mean()
    vx, vy = (c * np.sin(az)).sum(), (c * np.cos(az)).sum()
    lit_az = math.atan2(vx, vy)
    lit_strength = math.hypot(vx, vy) / (np.abs(c).sum() + 1e-6)
    gy = np.abs(np.diff(x, axis=0)).mean()
    gx = np.abs(np.diff(x, axis=1)).mean()
    half = x.shape[0] // 2
    return [x.mean(), x.std(), (x < 0.04).mean(), (x > 0.9).mean(), gx, gy, x[:half].mean() - x[half:].mean(), math.cos(lit_az), math.sin(lit_az), lit_strength]


PANO_SIMPLE_NAMES = ["brightness", "contrast", "dark_fraction", "bright_fraction", "horizontal_gradient", "vertical_gradient", "far_minus_near_brightness", "lit_side_cos_az", "lit_side_sin_az", "lit_side_strength"]
PANO_SUN_NAMES = ["sun_found", "sun_cos_az", "sun_sin_az", "sun_elevation_deg"]


@torch.no_grad()
def pano_features(model, run, root, part, n, dev, seed):
    stem = Path(run) / "cache" / f"{part}_band"
    ids = json.loads(stem.with_suffix(".json").read_text())["ids"]
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(ids), min(n, len(ids)), replace=False))
    rows = [(ids[i], 0.0, 0.0) for i in pick]
    src = bev.Source(part, None, bev.map_bounds(root, part), stem, rows)
    arr = np.load(stem.with_suffix(".npy"), mmap_mode="r")
    sun = bev.load_sun(stem)
    simple, suns = [], []
    for i in src.idx:
        simple.append(pano_simple(np.asarray(arr[i])))
    for pid, _, _ in src.rows:
        s = sun.get(pid) or [0.0, 0.0, 0.0]
        suns.append([s[2], math.cos(math.radians(s[0])) * s[2], math.sin(math.radians(s[0])) * s[2], s[1] * s[2]])
    dl = torch.utils.data.DataLoader(bev.Bands([src], augment=False), batch_size=16, num_workers=2)
    dino_f, enc_f, tmpl_f = [], [], []
    amp = str(dev).startswith("cuda")
    for x, _, _, _, sv in dl:
        x, sv = x.to(dev), sv.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            if model.arch == "dino":
                xi = F.interpolate(x, size=(196, 3444), mode="bilinear", align_corners=False)
                xi = F.pad(xi, (112, 112, 0, 0), mode="circular")
                tok = bev.dino_tokens(model.dino, xi)[..., 8:-8].float()
                dino_f.append(tok.mean((2, 3)).float().cpu())
                f = model.pano(model.dino, x, sv)
            else:
                f = model.pano(x)
            tm, conf = model.template(x, sv)
        enc_f.append(torch.cat([f.float().mean((2, 3)), f.float().std((2, 3))], 1).cpu())
        w = conf.float().sum((2, 3)).clamp_min(1e-6)
        tmpl_f.append(torch.cat([tm.float().sum((2, 3)) / w, conf.float().mean((2, 3))], 1).cpu())
    out = {
        "ids": [r[0] for r in src.rows],
        "pano_simple": np.array(simple),
        "pano_sun": np.array(suns),
        "pano_encoder": torch.cat(enc_f).numpy(),
        "pano_template": torch.cat(tmpl_f).numpy(),
    }
    if dino_f:
        out["pano_dino"] = torch.cat(dino_f).numpy()
    return out


# ---------------------------------------------------------------- maps


def tile_view(a, t=TILE):
    h, w = (a.shape[-2] // t) * t, (a.shape[-1] // t) * t
    return a[..., :h, :w].reshape(*a.shape[:-2], h // t, t, w // t, t)


MAP_RAW_NAMES = ["png_brightness", "png_contrast", "norm_brightness", "norm_contrast", "gradient_energy", "east_west_shading", "north_south_shading", "ew_to_ns_energy_ratio", "dark_fraction"]


@torch.no_grad()
def map_tile_features(model, root, part, dev):
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = 150_000_000
    png = np.asarray(Image.open(Path(root) / part / "map/map.png").convert("L"), np.float32)
    norm = bev.load_map(root, part)
    gy, gx = np.gradient(norm)
    tv = lambda a: tile_view(a)  # (th, t, tw, t)
    P, N, GX, GY = tv(png), tv(norm), tv(gx), tv(gy)
    raw = np.stack([
        P.mean((1, 3)), P.std((1, 3)), N.mean((1, 3)), N.std((1, 3)),
        (GX**2 + GY**2).mean((1, 3)), GX.mean((1, 3)), GY.mean((1, 3)),
        (GX**2).mean((1, 3)) / ((GY**2).mean((1, 3)) + 1e-6), (P < 10).mean((1, 3)),
    ], -1)
    th, tw = raw.shape[:2]
    out = {"shape": (th, tw), "map_raw": raw.reshape(th * tw, -1)}
    model.adapt = {"map_stats": "train", "bn": "none"}  # training-map statistics, as the model was trained
    stack = model.map_stack(norm, part)
    if model.arch == "dino":
        d = stack[1:].float()
        out["map_dino"] = F.avg_pool2d(d[None], TILE)[0, :, :th, :tw].permute(1, 2, 0).reshape(th * tw, -1).numpy()
    mf = bev.map_features_tiled(model, stack, dev)
    out["map_head"] = F.avg_pool2d(mf[None], TILE)[0, :, :th, :tw].permute(1, 2, 0).reshape(th * tw, -1).cpu().numpy()
    del mf
    return out


# ---------------------------------------------------------------- links to predictions


def margin_link(pred_csv, ids, oor, d_te):
    """Are the low-confidence test panoramas the out-of-range ones?"""
    with open(pred_csv, newline="") as f:
        m = {r["panorama_id"]: float(r["margin"]) for r in csv.DictReader(f)}
    mg = np.array([m.get(i, np.nan) for i in ids])
    ok = np.isfinite(mg)
    if ok.sum() < 10:
        return None
    from scipy.stats import spearmanr

    mg, oor, d_te = mg[ok], oor[ok], d_te[ok]
    return {
        "median_margin_in_range": float(np.median(mg[~oor])) if (~oor).any() else None,
        "median_margin_out_of_range": float(np.median(mg[oor])) if oor.any() else None,
        "spearman_margin_vs_distance_to_training": round(float(spearmanr(mg, d_te)[0]), 3),
    }


def hub_tiles(pred_csv, root, shape, raw):
    """Map tiles that attract many test predictions vs the rest of the test map."""
    with open(pred_csv, newline="") as f:
        xy = np.array([(float(r["x"]), float(r["y"])) for r in csv.DictReader(f)])
    b = bev.map_bounds(root, "test")
    th, tw = shape
    u = np.clip(((xy[:, 0] - b["xmin"]) / bev.RES // TILE).astype(int), 0, tw - 1)
    v = np.clip(((b["ymax"] - xy[:, 1]) / bev.RES // TILE).astype(int), 0, th - 1)
    counts = np.bincount(v * tw + u, minlength=th * tw)
    expected = len(xy) / (th * tw)
    hub = counts >= max(3 * expected, 3)
    if hub.sum() == 0 or (~hub).sum() == 0:
        return {"hub_tiles": int(hub.sum())}
    res, _ = compare("hub_vs_rest", raw[~hub], raw[hub], MAP_RAW_NAMES, top=len(MAP_RAW_NAMES))
    return {
        "hub_tiles": int(hub.sum()),
        "share_of_predictions_in_hub_tiles": round(float(counts[hub].sum() / len(xy)), 3),
        "share_of_map_area": round(float(hub.mean()), 3),
        "hub_tiles_vs_rest_of_test_map": {k: res[k] for k in ["adversarial_auc", "largest_shifts"]},
    }


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--run", required=True, help="bev.py run folder (its cache/ is used)")
    ap.add_argument("--checkpoint", help="default RUN/bev_best.pt, else RUN/bev_last.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-panos", type=int, default=2000, help="panoramas sampled per split")
    ap.add_argument("--pred-csv", help="test predictions to link with (default RUN/test_predictions.csv)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    run, root, out = Path(a.run), Path(a.data_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = Path(a.checkpoint) if a.checkpoint else (run / "bev_best.pt" if (run / "bev_best.pt").exists() else run / "bev_last.pt")
    t0 = time.time()
    model = bev.load(ck, a.device)
    model.eval()
    print(f"checkpoint {ck} (arch {model.arch})", flush=True)
    report = {"checkpoint": str(ck), "arch": model.arch, "groups": {}}

    print(f"panoramas: features for up to {a.n_panos} per split...", flush=True)
    ptr = pano_features(model, run, root, "train", a.n_panos, a.device, a.seed)
    pte = pano_features(model, run, root, "test", a.n_panos, a.device, a.seed)
    pred_csv = Path(a.pred_csv) if a.pred_csv else run / "test_predictions.csv"
    names = {"pano_simple": PANO_SIMPLE_NAMES, "pano_sun": PANO_SUN_NAMES, "map_raw": MAP_RAW_NAMES}
    for g in ["pano_simple", "pano_sun", "pano_dino", "pano_encoder", "pano_template"]:
        if g not in ptr:
            continue
        res, extra = compare(g, ptr[g], pte[g], names.get(g))
        if extra is not None and pred_csv.exists():
            res["link_to_test_margins"] = margin_link(pred_csv, pte["ids"], *extra)
        report["groups"][g] = res
        print(f"  {g}: AUC {res.get('adversarial_auc')}, out of range {res.get('test_out_of_training_range')} ({time.time() - t0:.0f}s)", flush=True)

    print("maps: tile features...", flush=True)
    mtr = map_tile_features(model, root, "train", a.device)
    mte = map_tile_features(model, root, "test", a.device)
    for g in ["map_raw", "map_dino", "map_head"]:
        if g in mtr:
            res, _ = compare(g, mtr[g], mte[g], names.get(g))
            report["groups"][g] = res
            print(f"  {g}: AUC {res.get('adversarial_auc')}, out of range {res.get('test_out_of_training_range')} ({time.time() - t0:.0f}s)", flush=True)
    if pred_csv.exists():
        report["hub_tiles"] = hub_tiles(pred_csv, root, mte["shape"], mte["map_raw"])

    (out / "shift_report.json").write_text(json.dumps(report, indent=2))
    print("\n=== summary (adversarial AUC: 0.5 = test looks like train, 1.0 = completely different; below 0.5 is noise) ===")
    for g, r in report["groups"].items():
        if "adversarial_auc" not in r:
            continue
        top = r["largest_shifts"][0]
        print(f"{g:14s} AUC {r['adversarial_auc']:.3f} | out of training range {r['test_out_of_training_range']:.1%} | largest shift: {top['feature']} (SMD {top['smd']:+.2f})")
        link = r.get("link_to_test_margins")
        if link:
            print(f"{'':14s} test margin: in range {link['median_margin_in_range']}, out of range {link['median_margin_out_of_range']}, spearman(margin, distance) {link['spearman_margin_vs_distance_to_training']}")
    if "hub_tiles" in report:
        h = report["hub_tiles"]
        print(f"hub tiles: {h.get('hub_tiles')} tiles, {h.get('share_of_map_area')} of the map, hold {h.get('share_of_predictions_in_hub_tiles')} of predictions")
        for s in h.get("hub_tiles_vs_rest_of_test_map", {}).get("largest_shifts", [])[:4]:
            print(f"{'':14s} hubs vs rest: {s['feature']} SMD {s['smd']:+.2f} (rest {s['train_mean']}, hubs {s['test_mean']})")
    print(f"\nwrote {out / 'shift_report.json'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
