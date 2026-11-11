#!/usr/bin/env python3
"""Crater-constellation localisation: match craters seen in a panorama to the
crater catalogue of the overhead map.

Pieces:
  1. Map crater detector: the map is always lit from the east at 20 deg, so
     every crater has the same signature (bright west wall, dark east floor).
     Templates are rendered with lunar_render's own shading model and matched
     by normalised cross-correlation at several diameters; peaks -> catalogue
     (x, y, diameter, score) in map metres.
  2. Panorama observations: for each crater seen in a panorama, an exact
     compass bearing (north is the centre column), a range estimated from its
     row (flat-ground geometry, camera 2.5 m up) and a diameter estimated from
     its angular width. These come from a detector; until that is trained the
     generator's labels are used with realistic noise (oracle mode).
  3. Hough voting: each (panorama crater, size-compatible map crater) pair
     implies one camera position; votes from all pairs are accumulated on a
     5 m grid. Only translation is unknown (north is known), so the true
     position collects many consistent votes. The peak is refined by least
     squares on the matched bearings.

Evaluate end to end on a generated region (lunar_render.py output):
  python craters.py eval --region runs/dem_data/synthetic_00 --split test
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

RES = 5.0
CAM_H = 2.5
DIAMS = [8, 11, 15, 21, 29, 40, 55, 76, 105]  # template diameters (m)


# ============================================================ map craters


def crater_templates(diams=DIAMS, sun_az=90.0, sun_el=20.0):
    """Zero-mean, unit-norm crater templates rendered with the map shading."""
    import lunar_render as L

    out = []
    for d in diams:
        size = int(math.ceil(3.0 * d / RES)) | 1
        size = max(size, 5)
        pad = size * 2
        h = np.zeros((pad, pad), np.float32)
        L.add_crater(h, (pad - 1) / 2, (pad - 1) / 2, d / 2 / RES, RES, depth_ratio=0.15)
        r = L.render_map(torch.from_numpy(h), None, sun_az, sun_el).numpy()
        c = pad // 2
        t = r[c - size // 2 : c + size // 2 + 1, c - size // 2 : c + size // 2 + 1].astype(np.float32)
        t = t - t.mean()
        out.append(t / (np.linalg.norm(t) + 1e-9))
    return out


def detect_map_craters(img, bounds, threshold=0.45, diams=DIAMS, device="cpu", max_craters=200000):
    """img: uint8 map; bounds: (xmin, ymax). Returns (N,4) [x, y, diameter, score]."""
    x = torch.from_numpy(np.asarray(img, np.float32)).to(device)
    x = (x - x.mean()) / x.std().clamp_min(1e-6)
    x = x[None, None]
    best = torch.full(x.shape[-2:], -1.0, device=device)
    which = torch.zeros(x.shape[-2:], dtype=torch.long, device=device)
    for i, t in enumerate(crater_templates(diams)):
        k = torch.from_numpy(t).to(device)[None, None]
        p = k.shape[-1] // 2
        num = F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), k)[0, 0]
        ones = torch.ones_like(k)
        mu = F.conv2d(F.pad(x, (p, p, p, p), mode="reflect"), ones / ones.numel())[0, 0]
        sq = F.conv2d(F.pad(x * x, (p, p, p, p), mode="reflect"), ones)[0, 0]
        local = torch.sqrt((sq - ones.numel() * mu * mu).clamp_min(1e-6))
        ncc = num / local
        better = ncc > best
        best = torch.where(better, ncc, best)
        which = torch.where(better, torch.full_like(which, i), which)
    # Non-maximum suppression: keep local maxima within the crater's own radius.
    pooled = F.max_pool2d(best[None, None], 5, 1, 2)[0, 0]
    peak = (best == pooled) & (best > threshold)
    vs, us = torch.nonzero(peak, as_tuple=True)
    sc = best[vs, us]
    order = torch.argsort(sc, descending=True)[:max_craters]
    vs, us, sc = vs[order].cpu().numpy(), us[order].cpu().numpy(), sc[order].cpu().numpy()
    dd = np.asarray(diams)[which[vs, us].cpu().numpy()] if len(vs) else np.zeros(0)
    xmin, ymax = bounds
    return np.c_[xmin + (us + 0.5) * RES, ymax - (vs + 0.5) * RES, dd, sc]


def match_catalogues(det, truth, min_d=0.0):
    """Recall/precision of detections vs true craters (match within max(D/2, 7.5 m))."""
    t = truth[truth[:, 2] >= min_d]
    if not len(t) or not len(det):
        return {"n_true": int(len(t)), "n_det": int(len(det)), "recall": 0.0, "precision": 0.0}
    from scipy.spatial import cKDTree

    tree = cKDTree(det[:, :2])
    tol = np.maximum(t[:, 2] / 2, 7.5)
    dist, _ = tree.query(t[:, :2])
    recall = float((dist <= tol).mean())
    tree_t = cKDTree(truth[:, :2])
    dist_d, idx = tree_t.query(det[:, :2])
    precision = float((dist_d <= np.maximum(truth[idx, 2] / 2, 7.5)).mean())
    return {"n_true": int(len(t)), "n_det": int(len(det)), "recall": recall, "precision": precision}


# ============================================================ observations


def observations_from_labels(labels, width, rows, rng, bearing_sd=0.3, row_sd=2.0, width_sd=0.15, drop=0.2, false_frac=0.2):
    """Turn the generator's visible-crater labels into what a realistic detector
    would report: (bearing deg, flat-ground range from the row m, horizontal
    angular width deg, weight); with noise, misses and false detections."""
    f = width / (2 * math.pi)
    obs = []
    for o in labels:
        if rng.random() < drop:
            continue
        col = o["col"] + rng.normal(0, bearing_sd * width / 360)
        row = o["row"] + rng.normal(0, row_sd)
        # Flat-ground range estimate from the row (ignores rim height and slope).
        phi = math.atan((rows / 2 - (row + 0.5)) / f)
        if phi >= -1e-3:
            continue
        rng_est = CAM_H / math.tan(-phi)
        ang_w = 2 * math.atan(o["diameter_m"] / 2 / o["range_m"]) * math.exp(rng.normal(0, width_sd))
        obs.append((bearing_of(col, width), rng_est, math.degrees(ang_w), 1.0))
    for _ in range(int(round(false_frac * max(1, len(obs))))):
        row = rng.uniform(rows / 2 + 8, rows - 1)
        phi = math.atan((rows / 2 - (row + 0.5)) / f)
        rng_est = CAM_H / math.tan(-phi)
        obs.append((rng.uniform(0, 360), rng_est, math.exp(rng.uniform(math.log(1.5), math.log(30))), 0.5))
    return np.asarray(obs, dtype=np.float64).reshape(-1, 4)


def bearing_of(col, width):
    """Clockwise bearing (deg) of a column in a north-centred panorama."""
    return ((col + 0.5 - width / 2) * 360.0 / width) % 360.0


# ============================================================ Hough localiser


def pair_ranges(width_deg, cat_d):
    """Range implied by pairing an observation (horizontal angular width) with
    each map crater (diameter): rho = D / (2 tan(w/2)). Independent of slopes."""
    return cat_d / (2 * math.tan(math.radians(width_deg) / 2))


def hough_localise(obs, cat, bounds_xy, prior=None, prior_radius=None, bin_m=5.0, range_spread=(0.8, 1.25), steps=5, row_gate=3.0, rho_lim=(6.0, 400.0)):
    """obs: (N,4) [bearing deg, flat-ground range m, angular width deg, weight];
    cat: (M,3+) [x, y, D, ...]. Each (observation, map crater) pair votes for
    the camera position c - rho * u(bearing), with rho from the crater's map
    diameter and its angular width; the row-based range only gates pairs
    loosely (it is unreliable on slopes). Returns (x, y, score, n_inliers)."""
    if not len(obs) or not len(cat):
        return None
    xmin, xmax, ymin, ymax = bounds_xy
    if prior is not None and prior_radius:
        xmin, xmax = max(xmin, prior[0] - prior_radius), min(xmax, prior[0] + prior_radius)
        ymin, ymax = max(ymin, prior[1] - prior_radius), min(ymax, prior[1] + prior_radius)
    nx, ny = int(math.ceil((xmax - xmin) / bin_m)), int(math.ceil((ymax - ymin) / bin_m))
    grid = np.zeros((ny, nx), np.float32)
    spread = np.linspace(range_spread[0], range_spread[1], steps)
    for b, rho_row, wdeg, w in obs:
        rho = pair_ranges(wdeg, cat[:, 2])
        ok = (rho > rho_lim[0]) & (rho < rho_lim[1]) & (rho < row_gate * rho_row) & (rho > rho_row / row_gate)
        if not ok.any():
            continue
        c, rr = cat[ok, :2], rho[ok]
        ux, uy = math.sin(math.radians(b)), math.cos(math.radians(b))
        wt = w / math.sqrt(ok.sum())  # an observation compatible with many craters says less
        for s in spread:
            px = c[:, 0] - s * rr * ux
            py = c[:, 1] - s * rr * uy
            ix = ((px - xmin) / bin_m).astype(np.int64)
            iy = ((ymax - py) / bin_m).astype(np.int64)
            keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            np.add.at(grid, (iy[keep], ix[keep]), wt / steps)
    g = torch.from_numpy(grid)[None, None]
    k = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32)
    k2 = (k[:, None] * k[None]) / 256
    g = F.conv2d(g, k2[None, None], padding=2)[0, 0].numpy()
    iy, ix = np.unravel_index(int(np.argmax(g)), g.shape)
    p = np.array([xmin + (ix + 0.5) * bin_m, ymax - (iy + 0.5) * bin_m])
    p, n_in = refine(p, obs, cat)
    return float(p[0]), float(p[1]), float(g.max()), n_in


def constellation_localise(obs, cat, prior, radius, bin_m=5.0, range_tol=0.35, max_pair_m=900.0, min_sep_deg=4.0, top_k=8):
    """Geometric-hashing localiser: every PAIR of observations (i, k) is matched
    against every PAIR of map craters (j, l) near the prior. With exact bearings
    the two rays through c_j and c_l (directions -u_i, -u_k) intersect at a
    single camera position p; the match is kept only if both distances from p
    agree with the ranges implied by each crater's map diameter and observed
    angular width (within range_tol). Kept positions vote on a grid; the peak
    is refined by least squares on bearings. Returns (x, y, votes, n_inliers)."""
    if len(obs) < 2 or not len(cat):
        return None
    px0, py0 = prior
    win = (np.abs(cat[:, 0] - px0) < radius + 450) & (np.abs(cat[:, 1] - py0) < radius + 450)
    c = cat[win]
    if len(c) < 2:
        return None
    from scipy.spatial import cKDTree

    pairs = cKDTree(c[:, :2]).query_pairs(max_pair_m, output_type="ndarray")
    if not len(pairs):
        return None
    J = np.r_[pairs[:, 0], pairs[:, 1]]
    L = np.r_[pairs[:, 1], pairs[:, 0]]  # both orders
    cj, cl, dj, dl = c[J, :2], c[L, :2], c[J, 2], c[L, 2]
    votes = []
    b = np.radians(obs[:, 0])
    U = np.c_[np.sin(b), np.cos(b)]
    tw = 2 * np.tan(np.radians(obs[:, 2]) / 2)
    for i in range(len(obs)):
        for k in range(i + 1, len(obs)):
            sep = abs((obs[i, 0] - obs[k, 0] + 180) % 360 - 180)
            if sep < min_sep_deg or sep > 180 - min_sep_deg:
                continue
            ui, uk = U[i], U[k]
            det = -ui[0] * uk[1] + ui[1] * uk[0]
            d = cj - cl  # solve t_i*u_i - t_k*u_k = c_j - c_l
            ti = (d[:, 0] * -uk[1] - d[:, 1] * -uk[0]) / det
            tk = (ui[0] * d[:, 1] - ui[1] * d[:, 0]) / det
            ri, rk = dj / tw[i], dl / tw[k]  # ranges implied by size
            ok = (ti > 5) & (tk > 5) & (np.abs(np.log(np.maximum(ti, 1e-3) / ri)) < range_tol) & (np.abs(np.log(np.maximum(tk, 1e-3) / rk)) < range_tol)
            if ok.any():
                p = cj[ok] - ti[ok, None] * ui
                w = obs[i, 3] * obs[k, 3]
                votes.append(np.c_[p, np.full(len(p), w)])
    if not votes:
        return None
    v = np.concatenate(votes)
    v = v[(np.abs(v[:, 0] - px0) <= radius) & (np.abs(v[:, 1] - py0) <= radius)]
    if not len(v):
        return None
    xmin, ymax = px0 - radius, py0 + radius
    n = int(math.ceil(2 * radius / bin_m))
    grid = np.zeros((n, n), np.float32)
    ix = np.clip(((v[:, 0] - xmin) / bin_m).astype(int), 0, n - 1)
    iy = np.clip(((ymax - v[:, 1]) / bin_m).astype(int), 0, n - 1)
    np.add.at(grid, (iy, ix), v[:, 2])
    g = torch.from_numpy(grid)[None, None]
    k5 = torch.tensor([1, 4, 6, 4, 1], dtype=torch.float32)
    g = F.conv2d(g, ((k5[:, None] * k5[None]) / 256)[None, None], padding=2)[0, 0].numpy()
    # RANSAC-style verification: refine the top vote peaks and keep the one
    # most observations agree with (votes break ties).
    gt = torch.from_numpy(g)
    pooled = F.max_pool2d(gt[None, None], 9, 1, 4)[0, 0]
    cand = torch.nonzero((gt == pooled) & (gt > 0), as_tuple=False)
    order = torch.argsort(gt[cand[:, 0], cand[:, 1]], descending=True)[:top_k]
    best = None
    for iy0, ix0 in cand[order].tolist():
        p = np.array([xmin + (ix0 + 0.5) * bin_m, ymax - (iy0 + 0.5) * bin_m])
        p, n_in = refine(p, obs, cat)
        key = (n_in, float(g[iy0, ix0]))
        if best is None or key > best[0]:
            best = (key, p, n_in, float(g[iy0, ix0]))
    _, p, n_in, votes = best
    return float(p[0]), float(p[1]), votes, n_in


def refine(p, obs, cat, bearing_tol=2.0, iters=3):
    """Least squares on bearing constraints of inlier matches (bearings are
    exact; ranges only gate which map crater an observation matches)."""
    n_in = 0
    for _ in range(iters):
        A, bvec = [], []
        n_in = 0
        for b, rho_row, wdeg, w in obs:
            v = cat[:, :2] - p
            dist = np.hypot(v[:, 0], v[:, 1])
            brg = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360
            db = np.abs((brg - b + 180) % 360 - 180)
            rho_all = pair_ranges(wdeg, cat[:, 2])
            ok = (db < bearing_tol) & (dist > 0.7 * rho_all) & (dist < 1.4 * rho_all)
            if not ok.any():
                continue
            j = np.argmin(np.where(ok, db + 2.0 * np.abs(np.log(dist / rho_all)), np.inf))
            rho = rho_all[j]
            ux, uy = math.sin(math.radians(b)), math.cos(math.radians(b))
            c = cat[j, :2]
            # (c - p) x u = 0  ->  p_x*u_y - p_y*u_x = c_x*u_y - c_y*u_x
            A.append([uy * w, -ux * w])
            bvec.append((c[0] * uy - c[1] * ux) * w)
            # weak range term along the bearing
            lam = 0.05 * w
            A.append([ux * lam, uy * lam])
            bvec.append(((c[0] - rho * ux) * ux + (c[1] - rho * uy) * uy) * lam)
            n_in += 1
        if n_in < 2:
            break
        p = np.linalg.lstsq(np.asarray(A), np.asarray(bvec), rcond=None)[0]
    return p, n_in


# ============================================================ evaluation


def penalty(d):
    d = np.asarray(d, float)
    beta = math.log(100) / 160
    mid = (1 - np.exp(-beta * (d - 5))) / (1 - math.exp(-beta * (100 - 5)))
    return np.where(d <= 5, 0.0, np.where(d >= 100, 1.0, mid))


def evaluate_region(region, split, prior_radius, seed, device, true_catalogue=False, map_model=None, pano_model=None, thr=0.3):
    region = Path(region)
    meta = json.loads((region / "train/map/train_map_metadata.json").read_text())
    b = meta["bounds_metres"]
    img = np.asarray(Image.open(region / "train/map/map.png").convert("L"))
    if map_model:
        import crater_nets as CN

        cat = CN.detect_map(CN.load_model(map_model, device), img, b, thr, device=device)
    else:
        cat = detect_map_craters(img, (b["xmin"], b["ymax"]), device=device)
    pnet = None
    if pano_model:
        import crater_nets as CN

        pnet = CN.load_model(pano_model, device)
    truth = np.loadtxt(region / "craters.csv", delimiter=",", skiprows=1, ndmin=2)
    det_stats = {f">={d}m": match_catalogues(cat, truth, d) for d in [8, 15, 30]}
    if true_catalogue:
        cat = truth
    info = json.loads((region / "render_info.json").read_text())
    labels_csv = region / ("train/labels.csv" if split == "train" else "test_labels.csv")
    pos = {r["panorama_id"]: (float(r["x"]), float(r["y"])) for r in csv.DictReader(open(labels_csv))}
    rng = np.random.default_rng(seed)
    pano_dir = region / split / "panoramas"
    any_png = next(iter(pano_dir.glob("*.png")))
    width, rows = Image.open(any_png).size
    errs = {"no_prior": [], f"prior_{prior_radius:g}m": []}
    n_ok = {k: 0 for k in errs}
    n_obs = []
    for pid, (tx, ty) in pos.items():
        lab = info["panoramas"][pid]["visible_craters"]
        if pnet is not None:
            obs = CN.detect_pano(pnet, np.asarray(Image.open(pano_dir / pid).convert("L")), thr, device=device)
        else:
            obs = observations_from_labels(lab, width, rows, rng)
        n_obs.append(len(obs))
        bxy = (b["xmin"], b["xmax"], b["ymin"], b["ymax"])
        prior = (tx + rng.normal(0, prior_radius / 3), ty + rng.normal(0, prior_radius / 3))
        cx, cy = (b["xmin"] + b["xmax"]) / 2, (b["ymin"] + b["ymax"]) / 2
        half = max(b["xmax"] - b["xmin"], b["ymax"] - b["ymin"]) / 2
        for key, (pr, rad) in [("no_prior", ((cx, cy), half)), (f"prior_{prior_radius:g}m", (prior, prior_radius))]:
            res = constellation_localise(obs, cat, pr, rad)
            # no answer (fewer than 2 usable craters): fall back to the prior centre
            errs[key].append(np.hypot(res[0] - tx, res[1] - ty) if res else np.hypot(pr[0] - tx, pr[1] - ty))
            n_ok[key] += res is not None
    out = {"map_detector": det_stats, "panoramas": len(pos), "mean_observations": float(np.mean(n_obs))}
    for key, e in errs.items():
        e = np.asarray(e)
        out[key] = {
            "median_m": float(np.median(e)),
            "within_5m": float((e <= 5).mean()),
            "within_25m": float((e <= 25).mean()),
            "within_100m": float((e <= 100).mean()),
            "competition_score_per_10000": float(penalty(e).mean() * 10000),
            "answered": n_ok[key],
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="end-to-end test on a generated region (oracle panorama detections)")
    e.add_argument("--region", required=True)
    e.add_argument("--split", default="test", choices=["train", "test"])
    e.add_argument("--prior-radius", type=float, default=1000.0, help="coarse-search window (m) to emulate the skyline model")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--true-catalogue", action="store_true", help="use the generator's crater list instead of the map detector")
    e.add_argument("--map-model", help="learned map crater detector (crater_nets.py)")
    e.add_argument("--pano-model", help="learned panorama crater detector (crater_nets.py); otherwise noisy oracle detections")
    e.add_argument("--thr", type=float, default=0.3)
    e.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    m = sub.add_parser("catalogue", help="detect craters on a map and save a catalogue CSV")
    m.add_argument("--map", required=True)
    m.add_argument("--metadata", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--threshold", type=float, default=0.45)
    m.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "eval":
        print(json.dumps(evaluate_region(a.region, a.split, a.prior_radius, a.seed, a.device, a.true_catalogue, a.map_model, a.pano_model, a.thr), indent=2))
    else:
        b = json.loads(Path(a.metadata).read_text())["bounds_metres"]
        cat = detect_map_craters(np.asarray(Image.open(a.map).convert("L")), (b["xmin"], b["ymax"]), a.threshold, device=a.device)
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "y", "diameter_m", "score"])
            w.writerows(cat.tolist())
        print(f"{len(cat)} craters -> {a.out}")


if __name__ == "__main__":
    main()
