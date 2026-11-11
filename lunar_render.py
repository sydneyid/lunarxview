#!/usr/bin/env python3
"""Render competition-style training data from public lunar elevation models.

Turns a lunar DEM (LROC NAC DTM GeoTIFF, LOLA polar GeoTIFF, SLDEM2015 PDS
IMG tile, or a .npy array) into one or more "regions" laid out exactly like
the Lunar X-view release, so polar.py can prepare/train on them unchanged:

  <out>/<region>/train/map/map.png               5 m/px shaded orthographic map
  <out>/<region>/train/map/train_map_metadata.json
  <out>/<region>/train/panoramas/NNNNN.png       360 deg panoramas, north at centre
  <out>/<region>/train/labels.csv                panorama_id,x,y (metres)
  <out>/<region>/test/...                        same map, more panoramas
  <out>/<region>/test_labels.csv                 answers for the test split
  <out>/<region>/heights_5m.npy                  ground-truth heights under map.png
  <out>/<region>/render_info.json                source, sun per panorama, settings

Rendering model (matching the dataset description where it is public):
  - map: orthographic, nadir view, sun azimuth 90 deg (east), elevation 20 deg,
    0.9 Lommel-Seeliger (Hapke stand-in) + 0.1 Lambert, cast shadows,
    faint albedo variation, randomised brightness/contrast covering the
    competition train and test maps;
  - panoramas: camera 2.5 m above ground, cylindrical 360 deg, focal
    width/2pi, horizon at the middle row; ray-cast with occlusion and lunar
    curvature; the same reflectance plus an opposition surge and cast shadows
    for a random low sun per batch; procedural metre-scale micro-relief and
    regolith texture near the camera; black sky with stars and the sun disk;
    exposure and sensor noise randomised;
  - terrain beyond the map border is kept as context, so distant skylines
    include off-map terrain as in the competition data;
  - coarse DEMs (e.g. SLDEM2015, ~59 m) get fractal detail and small synthetic
    craters added (PANGU likewise adds craters and rocks).

The DEMs are used only as generic training terrain. Nothing here compares
anything with the competition maps or panoramas.

Examples:
  python lunar_render.py --synthetic --out runs/dem_data --regions 2 --train 200 --test 50
  python lunar_render.py --dem NAC_DTM_XXXX.TIF --out runs/dem_data --max-tiles 3
  python lunar_render.py --dem SLDEM2015_512_..._FLOAT.IMG --out runs/dem_data --max-tiles 10
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

Image.MAX_IMAGE_PIXELS = None
MOON_R = 1737400.0
RES = 5.0  # map metres per pixel (competition)
CAM_H = 2.5


# ============================================================ DEM sources


class DemSource:
    """Read-only access to a DEM: .shape (rows, cols), .cell (m/px), .read()."""

    def __init__(self, path, cell_m=None, height_unit="auto"):
        p = Path(path)
        self.name = p.stem
        self.unit_scale = 1.0
        suf = p.suffix.lower()
        if suf == ".npy":
            self.arr = np.load(p, mmap_mode="r")
            self.cell = cell_m
        elif suf in (".tif", ".tiff"):
            self.arr, self.cell, nod = self._tiff(p)
            self.nodata = nod
        elif suf == ".img":
            self.arr, self.cell = self._pds_img(p)
        else:
            raise SystemExit(f"Unsupported DEM format: {p}")
        if cell_m:
            self.cell = cell_m
        if not self.cell:
            raise SystemExit(f"{p}: pixel size unknown; pass --cell-m")
        sample = np.asarray(self.arr[:: max(1, self.arr.shape[0] // 256), :: max(1, self.arr.shape[1] // 256)], dtype=np.float64)
        sample = sample[np.isfinite(sample) & (np.abs(sample) < 1e20)]
        if height_unit == "km" or (height_unit == "auto" and sample.size and np.ptp(sample) < 40):
            self.unit_scale = 1000.0
        self.shape = self.arr.shape[:2]

    @staticmethod
    def _tiff(p):
        nod = None
        try:
            import tifffile

            with tifffile.TiffFile(p) as tf:
                page = tf.pages[0]
                tags = page.tags
                scale = tags.get("ModelPixelScaleTag")
                cell = float(scale.value[0]) if scale else None
                gn = tags.get("GDAL_NODATA")
                nod = float(gn.value) if gn else None
            try:
                arr = tifffile.memmap(p)
            except Exception:
                arr = tifffile.imread(p)
            return arr, cell, nod
        except ImportError:
            im = Image.open(p)
            scale = im.tag_v2.get(33550)
            gn = im.tag_v2.get(42113)
            nod = float(gn) if gn else None
            return np.asarray(im, dtype=np.float32), (float(scale[0]) if scale else None), nod

    @staticmethod
    def _pds_img(p):
        lbl = None
        for cand in [p.with_suffix(".LBL"), p.with_suffix(".lbl")]:
            if cand.exists():
                lbl = cand.read_text(errors="ignore")
        head = p.read_bytes()[:65536].decode("latin-1", errors="ignore")
        text = lbl or head

        def key(k, default=None):
            m = re.search(rf"\b{k}\s*=\s*\"?([^\r\n\"]+)", text)
            return m.group(1).strip() if m else default

        lines, samples = int(key("LINES")), int(key("LINE_SAMPLES"))
        bits = int(key("SAMPLE_BITS", "32"))
        stype = key("SAMPLE_TYPE", "PC_REAL").upper()
        dtype = {32: "f4", 64: "f8", 16: "i2"}[bits]
        dtype = ("<" if "PC" in stype or "LSB" in stype else ">") + dtype
        offset = 0
        if lbl is None:
            rec = int(key("RECORD_BYTES", "0") or 0)
            ptr = key(r"\^IMAGE", "1")
            offset = (int(re.sub(r"[^0-9]", "", ptr.split(",")[0]) or 1) - 1) * rec
        arr = np.memmap(p, dtype=dtype, mode="r", offset=offset, shape=(lines, samples))
        ms = key("MAP_SCALE", "")
        num = float(re.findall(r"[-+0-9.eE]+", ms)[0]) if ms else None
        cell = num * 1000.0 if num and "KM" in ms.upper() else num
        sf, off = float(key("SCALING_FACTOR", "1")), float(key("OFFSET", "0"))
        if sf != 1.0 or off != 0.0:
            arr = _Scaled(arr, sf, off)
        return arr, cell

    def read(self, r0, r1, c0, c1):
        a = np.asarray(self.arr[r0:r1, c0:c1], dtype=np.float32) * self.unit_scale
        bad = ~np.isfinite(a) | (np.abs(a) > 1e20)
        if getattr(self, "nodata", None) is not None:
            bad |= a == self.nodata * self.unit_scale
        a[bad] = np.nan
        return a


class _Scaled:
    def __init__(self, arr, sf, off):
        self.arr, self.sf, self.off, self.shape = arr, sf, off, arr.shape

    def __getitem__(self, k):
        return np.asarray(self.arr[k], dtype=np.float32) * self.sf + self.off


def synthetic_dem(size_px, rng, cell=RES):
    """Fractal terrain with a few large craters, for testing without downloads."""
    # Calibrate roughness to lunar-like slopes (median ~4-6 deg at 5 m), not a
    # fixed height RMS: fractal noise normalised by height is far too rough.
    h = fbm(size_px, size_px, rng, hurst=0.9, rms=1.0, cell=cell)
    gy, gx = np.gradient(h, cell)
    h *= math.tan(math.radians(rng.uniform(4.0, 7.0))) / float(np.sqrt((gx**2 + gy**2).mean()))
    for _ in range(rng.integers(3, 8)):
        add_crater(h, rng.uniform(0, size_px), rng.uniform(0, size_px), rng.uniform(400, 2500) / cell, cell)
    return h


# ============================================================ terrain helpers


def fill_nan(a):
    """Fill NaNs with a blurred estimate of their surroundings."""
    bad = np.isnan(a)
    if not bad.any():
        return a
    t = torch.from_numpy(np.where(bad, 0, a))[None, None]
    w = torch.from_numpy((~bad).astype(np.float32))[None, None]
    for k in [5, 15, 45, 135]:
        num = F.avg_pool2d(t, k, 1, k // 2, count_include_pad=False)
        den = F.avg_pool2d(w, k, 1, k // 2, count_include_pad=False)
        est = (num / den.clamp_min(1e-6))[0, 0].numpy()
        ok = den[0, 0].numpy() > 1e-3
        a = np.where(bad & ok, est, a)
        bad = np.isnan(a)
        if not bad.any():
            break
    return np.nan_to_num(a, nan=float(np.nanmean(a)))


def resample(a, cell, res=RES):
    t = torch.from_numpy(a)[None, None]
    if cell < res:
        k = int(round(res / cell))
        if k > 1:
            t = F.avg_pool2d(t, k)
            cell = cell * k
    if abs(cell - res) > 1e-3:
        h, w = a.shape if t.shape[-1] == a.shape[1] else t.shape[-2:]
        size = (max(2, round(t.shape[-2] * cell / res)), max(2, round(t.shape[-1] * cell / res)))
        t = F.interpolate(t, size=size, mode="bicubic", align_corners=False)
    return t[0, 0].numpy()


def fbm(h, w, rng, hurst=0.8, rms=1.0, cell=RES, min_wavelength=0.0, max_wavelength=None):
    """Fractal (power-law) noise; optionally band-limited by wavelength (m)."""
    ky = np.fft.fftfreq(h, d=cell)[:, None]
    kx = np.fft.rfftfreq(w, d=cell)[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = np.inf
    amp = k ** (-(hurst + 1.0))
    if min_wavelength:
        amp = np.where(k > 1.0 / min_wavelength, 0, amp)
    if max_wavelength:
        amp = np.where(k < 1.0 / max_wavelength, 0, amp)
    spec = amp * (rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape))
    out = np.fft.irfft2(spec, s=(h, w)).astype(np.float32)
    s = out.std()
    return out * (rms / s) if s > 0 else out


def add_crater(h, cu, cv, radius_px, cell=RES, depth_ratio=0.2, rim_ratio=0.04):
    """Simple fresh-crater profile: parabolic bowl, raised rim, ejecta falloff."""
    rr = int(min(max(h.shape), radius_px * 3)) + 2
    u0, u1 = max(0, int(cu - rr)), min(h.shape[1], int(cu + rr) + 1)
    v0, v1 = max(0, int(cv - rr)), min(h.shape[0], int(cv + rr) + 1)
    if u1 <= u0 or v1 <= v0:
        return
    vv, uu = np.mgrid[v0:v1, u0:u1]
    r = np.hypot(uu - cu, vv - cv) / max(radius_px, 1e-3)
    diam = 2 * radius_px * cell
    if diam > 1000:  # large craters are relatively shallower
        depth_ratio = depth_ratio * (1000 / diam) ** 0.5
    d = diam * depth_ratio
    rim = diam * rim_ratio
    # Ejecta falls off as r^-3 and is tapered to exactly 0 at r = 3, so the
    # crater has no step at the edge of its drawing window.
    eject = rim * np.clip((np.clip(r, 1, None) ** -3 - 3.0**-3) / (1 - 3.0**-3), 0, None)
    prof = np.where(r < 1, d * (r**2 - 1) + rim, eject)
    h[v0:v1, u0:u1] += prof.astype(np.float32)


def add_detail(h, source_cell, rng, density_per_km2=60.0):
    """Fill the frequencies missing from a coarse DEM and add small craters.

    Returns (h_base, h_full, craters): terrain without the small craters,
    terrain with them rasterised, and an (N, 4) array of craters
    [centre u px, centre v px, radius px, depth ratio] in this grid."""
    if source_cell > 2 * RES:
        n = fbm(*h.shape, rng, hurst=0.8, rms=1.0, max_wavelength=2 * source_cell)
        gy, gx = np.gradient(n, RES)
        target = math.tan(math.radians(rng.uniform(2.0, 6.0)))
        h = h + n * (target / max(float(np.sqrt((gx**2 + gy**2).mean())), 1e-6))
    area_km2 = h.size * RES * RES / 1e6
    n_craters = rng.poisson(density_per_km2 * area_km2)
    d_min, d_max = 8.0, 120.0
    u = rng.random(n_craters)
    diam = d_min * (1 - u * (1 - (d_min / d_max) ** 2)) ** -0.5  # N(>D) ~ D^-2
    craters = np.c_[
        rng.uniform(0, h.shape[1], n_craters),
        rng.uniform(0, h.shape[0], n_craters),
        diam / 2 / RES,
        rng.uniform(0.1, 0.2, n_craters),
    ].astype(np.float64)
    h_base = h.astype(np.float32)
    h_full = h_base.copy()
    for cu, cv, rp, dr in craters:
        add_crater(h_full, cu, cv, rp, RES, depth_ratio=dr)
    return h_base, h_full, craters


def crater_height_grad(px, py, cr):
    """Analytic crater relief at metre coordinates (px east, py north).

    cr: (Q, 5) tensor [cx, cy, radius m, depth m, rim m]. Same profile as
    add_crater (bowl, rim, tapered ejecta). Returns height and its east/north
    gradient, summed over craters."""
    dx = px[..., None] - cr[:, 0]
    dy = py[..., None] - cr[:, 1]
    dist = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-6)
    rn = dist / cr[:, 2]
    d, rim, R = cr[:, 3], cr[:, 4], cr[:, 2]
    k3 = 3.0**-3
    inside = rn < 1
    eject_on = (rn >= 1) & (rn < 3)
    rc = rn.clamp_min(1)
    h_in = d * (rn * rn - 1) + rim
    h_out = rim * ((rc**-3 - k3) / (1 - k3)).clamp_min(0)
    hgt = torch.where(inside, h_in, torch.where(eject_on, h_out, torch.zeros_like(rn)))
    dhdr = torch.where(inside, 2 * d * rn / R, torch.where(eject_on, rim * (-3 * rc**-4) / (1 - k3) / R, torch.zeros_like(rn)))
    gx = (dhdr * dx / dist).sum(-1)
    gy = (dhdr * dy / dist).sum(-1)
    return hgt.sum(-1), gx, gy


# ============================================================ shading


def gradients(h, res=RES):
    """dh/d(east), dh/d(north) (m/m) for an image-oriented array (rows go south)."""
    t = F.pad(h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
    ge = (t[1:-1, 2:] - t[1:-1, :-2]) / (2 * res)
    gn = -(t[2:, 1:-1] - t[:-2, 1:-1]) / (2 * res)
    return ge, gn


def sun_vector(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    return math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)


def reflectance(cos_i, cos_e, phase=None, hapke_w=0.9, b0=0.0, hw=0.06):
    cos_i = cos_i.clamp_min(0)
    cos_e = cos_e.clamp_min(1e-3)
    r = hapke_w * 2 * cos_i / (cos_i + cos_e) + (1 - hapke_w) * cos_i
    if phase is not None and b0 > 0:  # opposition surge
        r = r * (1 + b0 / (1 + torch.tan(phase / 2) / hw))
    return r


def sun_shadow(h, az_deg, el_deg, res=RES, soft_m=1.0):
    """Soft cast-shadow mask (1 = shadowed) for any sun azimuth: resample the
    height map onto a grid whose rows point toward the sun, take a suffix
    maximum of (h - distance * tan(elevation)), and resample back."""
    H, W = h.shape
    dev = h.device
    az = math.radians(az_deg)
    du, dv = math.sin(az), -math.cos(az)  # toward the sun, image coordinates
    pu, pv = -dv, du
    L = int(math.ceil(math.hypot(H, W) / 2)) + 2
    ax = torch.arange(-L, L + 1, device=dev, dtype=torch.float32)
    cu, cv = (W - 1) / 2, (H - 1) / 2
    U = cu + ax[None, :] * du + ax[:, None] * pu
    V = cv + ax[None, :] * dv + ax[:, None] * pv
    grid = torch.stack([2 * (U + 0.5) / W - 1, 2 * (V + 0.5) / H - 1], -1)[None]
    hr = F.grid_sample(h[None, None], grid, align_corners=False, padding_mode="border")[0, 0]
    q = hr - res * math.tan(math.radians(el_deg)) * ax[None, :]
    suffix = torch.cummax(q.flip(-1), dim=-1).values.flip(-1)
    beyond = torch.cat([suffix[:, 1:], torch.full_like(suffix[:, :1], -1e9)], -1)
    # The soft edge must be narrower than the ray's drop per pixel, otherwise
    # flat ground comes out partly "shadowed".
    soft = min(soft_m, 0.2 * res * math.tan(math.radians(max(el_deg, 0.1))))
    sh = torch.sigmoid((beyond - q) / soft)
    vv, uu = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    tp = (uu - cu) * du + (vv - cv) * dv
    sp = (uu - cu) * pu + (vv - cv) * pv
    n = 2 * L + 1
    g2 = torch.stack([2 * (tp + L + 0.5) / n - 1, 2 * (sp + L + 0.5) / n - 1], -1)[None]
    return F.grid_sample(sh[None, None], g2, align_corners=False)[0, 0]


def render_map(h, rng, sun_az=90.0, sun_el=20.0, hapke_w=0.9, albedo=None):
    """Nadir orthographic shaded map (float radiance)."""
    ge, gn = gradients(h)
    norm = torch.sqrt(1 + ge**2 + gn**2)
    se, sn, sz = sun_vector(sun_az, sun_el)
    cos_i = (-ge * se - gn * sn + sz) / norm
    r = reflectance(cos_i, 1 / norm, hapke_w=hapke_w) * (1 - sun_shadow(h, sun_az, sun_el))
    return r * albedo if albedo is not None else r


def to_uint8_map(r, rng):
    """Brightness/contrast randomised to span the competition train and test maps
    (median about 100-121, spread about 19-26 grey levels)."""
    a = r.cpu().numpy().astype(np.float64)
    med, std = np.median(a), a.std() + 1e-9
    out = rng.uniform(100, 122) + (a - med) / std * rng.uniform(18, 26)
    out += rng.normal(0, 1.0, out.shape)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ============================================================ panoramas


class MicroRelief:
    """Analytic metre-scale relief and texture (sum of random sinusoids)."""

    def __init__(self, rng, dev, n=128, slope_deg=2.5, lam=(0.3, 15.0)):
        ang = rng.uniform(0, 2 * np.pi, n)
        lam_i = np.exp(rng.uniform(np.log(lam[0]), np.log(lam[1]), n))
        k = 2 * np.pi / lam_i
        a = math.tan(math.radians(slope_deg)) * math.sqrt(2 / n) / k
        self.kx = torch.tensor(k * np.sin(ang), device=dev, dtype=torch.float32)
        self.ky = torch.tensor(k * np.cos(ang), device=dev, dtype=torch.float32)
        self.a = torch.tensor(a, device=dev, dtype=torch.float32)
        self.ph = torch.tensor(rng.uniform(0, 2 * np.pi, n), device=dev, dtype=torch.float32)
        tl = np.exp(rng.uniform(np.log(0.15), np.log(4.0), n))
        ta = rng.uniform(0, 2 * np.pi, n)
        self.tkx = torch.tensor(2 * np.pi / tl * np.sin(ta), device=dev, dtype=torch.float32)
        self.tky = torch.tensor(2 * np.pi / tl * np.cos(ta), device=dev, dtype=torch.float32)
        self.tph = torch.tensor(rng.uniform(0, 2 * np.pi, n), device=dev, dtype=torch.float32)

    def height_grad(self, x, y):
        arg = x[..., None] * self.kx + y[..., None] * self.ky + self.ph
        s, c = torch.sin(arg), torch.cos(arg)
        return (self.a * s).sum(-1), (self.a * self.kx * c).sum(-1), (self.a * self.ky * c).sum(-1)

    def texture(self, x, y, strength=0.06):
        arg = x[..., None] * self.tkx + y[..., None] * self.tky + self.tph
        return 1 + strength * torch.sin(arg).mean(-1) * math.sqrt(2.0)


def bilinear(img, u, v):
    """Sample a (H,W) tensor at fractional pixel coords (any shape)."""
    H, W = img.shape
    g = torch.stack([2 * (u + 0.5) / W - 1, 2 * (v + 0.5) / H - 1], -1).reshape(1, -1, 1, 2)
    return F.grid_sample(img[None, None], g, align_corners=False, padding_mode="border").reshape(u.shape)


NEAR_M = 600.0  # analytic craters out to this range; rasterised grid beyond


def _near_weight(r):
    return torch.clamp((NEAR_M - r) / 150.0, 0, 1)


@torch.no_grad()
def render_panorama(h, ge, gn, shadow, albedo, cam_uv, sun, micro, rng, width=2048, rows=208, k=1024, r_min=1.5, r_max=9000.0, hapke_w=0.9, h_base=None, craters_m=None):
    """One cylindrical panorama (rows x width uint8), north at the centre column,
    columns clockwise (N -> E -> S -> W), horizon at the middle row.

    If h_base and craters_m (Q,5 metres) are given, small craters within
    NEAR_M of the camera are evaluated analytically (sharp at any resolution)
    on top of h_base; farther terrain uses the rasterised grid h. Also returns
    the craters visible in the image (oracle detector labels)."""
    dev = h.device
    H, W = h.shape
    obs = []
    u0, v0 = float(cam_uv[0]), float(cam_uv[1])
    col = torch.arange(width, device=dev, dtype=torch.float32)
    az = 2 * math.pi * (col - width / 2 + 0.5) / width
    r = r_min * (r_max / r_min) ** torch.linspace(0, 1, k, device=dev)
    su = torch.sin(az)[:, None]
    cv_ = torch.cos(az)[:, None]
    uu = u0 + su * r[None] / RES
    vv = v0 - cv_ * r[None] / RES
    x0, y0 = u0 * RES, -v0 * RES  # metres (east, north) for the micro-relief
    xx, yy = x0 + su * r[None], y0 + cv_ * r[None]
    near = torch.clamp((150.0 - r) / 100.0, 0, 1)[None]  # micro-relief only near the camera
    mh, _, _ = micro.height_grad(xx, yy)
    cr = None
    if h_base is not None and craters_m is not None and len(craters_m):
        dc = torch.hypot(craters_m[:, 0] - x0, craters_m[:, 1] - y0)
        cr = craters_m[dc < NEAR_M + 3 * craters_m[:, 2]]
    hs = bilinear(h, uu, vv)
    if cr is not None and len(cr):
        wn = _near_weight(r)[None].expand_as(hs)
        sel = wn > 0
        hb = bilinear(h_base, uu[sel], vv[sel])
        ch = torch.cat([crater_height_grad(xx[sel][i : i + 200000], yy[sel][i : i + 200000], cr)[0] for i in range(0, int(sel.sum()), 200000)])
        hs[sel] = wn[sel] * (hb + ch) + (1 - wn[sel]) * hs[sel]
    hs = hs + near * mh
    inside = (uu >= 0) & (uu <= W - 1) & (vv >= 0) & (vv <= H - 1)
    t0 = torch.tensor([x0], device=dev)
    s0 = torch.tensor([y0], device=dev)
    mh0, _, _ = micro.height_grad(t0, s0)
    if cr is not None and len(cr):
        hground = bilinear(h_base, torch.tensor([u0], device=dev), torch.tensor([v0], device=dev)) + crater_height_grad(t0, s0, cr)[0]
    else:
        hground = bilinear(h, torch.tensor([u0], device=dev), torch.tensor([v0], device=dev))
    hcam = hground + mh0 + CAM_H
    e = torch.atan((hs - hcam - r[None] ** 2 / (2 * MOON_R)) / r[None])
    e = torch.where(inside, e, torch.full_like(e, -math.pi / 2))
    m = torch.cummax(e, dim=1).values.contiguous()  # (width, k)
    f = width / (2 * math.pi)
    vrow = torch.arange(rows, device=dev, dtype=torch.float32)
    phi = torch.atan((rows / 2 - (vrow + 0.5)) / f)
    phi_b = phi[None].expand(width, -1).contiguous()
    idx = torch.searchsorted(m, phi_b)  # first sample whose running max reaches each row
    sky = idx >= k
    hi = idx.clamp(1, k - 1)
    m_hi, m_lo = m.gather(1, hi), m.gather(1, hi - 1)
    w_ = ((phi_b - m_lo) / (m_hi - m_lo).clamp_min(1e-9)).clamp(0, 1)
    rhit = torch.where(idx == 0, r[0].expand_as(w_), r[hi - 1] + w_ * (r[hi] - r[hi - 1]))
    # Hit point
    hu = u0 + su * rhit / RES
    hvv = v0 - cv_ * rhit / RES
    hx, hy = x0 + su * rhit, y0 + cv_ * rhit
    nearh = torch.clamp((150.0 - rhit) / 100.0, 0, 1)
    mh, mgx, mgy = micro.height_grad(hx, hy)
    gx = bilinear(ge, hu, hvv)
    gy = bilinear(gn, hu, hvv)
    zhit = bilinear(h, hu, hvv)
    if cr is not None and len(cr):
        wn = _near_weight(rhit)
        sel = (wn > 0) & ~sky
        if sel.any():
            gb_e, gb_n = gradients(h_base)
            parts = [crater_height_grad(hx[sel][i : i + 200000], hy[sel][i : i + 200000], cr) for i in range(0, int(sel.sum()), 200000)]
            ch, cgx, cgy = (torch.cat([p_[j] for p_ in parts]) for j in range(3))
            w_ = wn[sel]
            zhit[sel] = w_ * (bilinear(h_base, hu[sel], hvv[sel]) + ch) + (1 - w_) * zhit[sel]
            gx[sel] = w_ * (bilinear(gb_e, hu[sel], hvv[sel]) + cgx) + (1 - w_) * gx[sel]
            gy[sel] = w_ * (bilinear(gb_n, hu[sel], hvv[sel]) + cgy) + (1 - w_) * gy[sel]
    gx = gx + nearh * mgx
    gy = gy + nearh * mgy
    zhit = zhit + nearh * mh
    norm = torch.sqrt(1 + gx**2 + gy**2)
    n = torch.stack([-gx / norm, -gy / norm, 1 / norm], -1)
    view = torch.stack([-su.expand_as(rhit) * rhit, -cv_.expand_as(rhit) * rhit, (hcam - zhit)], -1)
    view = view / view.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    s = torch.tensor(sun_vector(*sun), device=dev)
    cos_i = (n * s).sum(-1)
    cos_e = (n * view).sum(-1)
    phase = torch.acos((view * s).sum(-1).clamp(-1, 1))
    rad = reflectance(cos_i, cos_e, phase, hapke_w=hapke_w, b0=1.0)
    rad = rad * (1 - bilinear(shadow, hu, hvv)) * bilinear(albedo, hu, hvv) * micro.texture(hx, hy) * (1 - 0.0 * nearh)
    rad = torch.where(sky, torch.zeros_like(rad), rad)
    # Visible craters (oracle labels): the crater's apparent centre (its centre
    # at rim height, i.e. the middle of the ellipse a 2.5 m camera sees), 8-300 m
    # away, not hidden by terrain IN FRONT of the crater, on sunlit ground, and
    # inside the image rows.
    if cr is not None and len(cr):
        dxc, dyc = cr[:, 0] - x0, cr[:, 1] - y0
        rho = torch.hypot(dxc, dyc)
        ok = (rho > 8) & (rho < 300)
        if ok.any():
            crs, rhos = cr[ok], rho[ok]
            bear = torch.atan2(dxc[ok], dyc[ok]) % (2 * math.pi)  # clockwise from north
            rimz = bilinear(h_base, crs[:, 0] / RES, -crs[:, 1] / RES) + crs[:, 4]
            phic = torch.atan((rimz - hcam - rhos**2 / (2 * MOON_R)) / rhos)
            far = rhos + crs[:, 2]
            phifar = torch.atan((rimz - hcam - far**2 / (2 * MOON_R)) / far)
            lit = bilinear(shadow, crs[:, 0] / RES, -crs[:, 1] / RES) < 0.5
            colf = bear * width / (2 * math.pi) + width / 2 - 0.5
            coli = colf.round().long() % width
            near_edge = (rhos - 1.2 * crs[:, 2]).clamp_min(r[0])
            ki = torch.searchsorted(r.contiguous(), near_edge.contiguous()).clamp(1, k - 1) - 1
            blocked = m[coli, ki] > phifar + math.radians(0.2)  # far rim hidden by nearer terrain
            rowf = rows / 2 - f * torch.tan(phic) - 0.5
            vis = (~blocked) & lit & (rowf >= 0) & (rowf <= rows - 1)
            for j in torch.nonzero(vis).flatten().tolist():
                obs.append(
                    {
                        "col": float(colf[j] % width),
                        "row": float(rowf[j]),
                        "bearing_deg": float(torch.rad2deg(bear[j])),
                        "range_m": float(rhos[j]),
                        "diameter_m": float(2 * crs[j, 2]),
                        "x_rel_m": float(crs[j, 0] - x0),
                        "y_rel_m": float(crs[j, 1] - y0),
                    }
                )
    img = rad.T  # (rows, width)
    # Exposure: median ground brightness in the range seen in train and test panoramas.
    ground = img[(~sky.T) & (img > 0)]
    target = rng.uniform(60, 110)
    scale = target / ground.median().clamp_min(1e-6) if ground.numel() else 1.0
    img = img * scale
    img = img + torch.sqrt(img.clamp_min(0)) * torch.randn_like(img) * rng.uniform(0.05, 0.25) + torch.randn_like(img) * rng.uniform(0.3, 1.5)
    out = img.clamp(0, 255)
    # Stars and the sun disk in the black sky.
    skym = sky.T
    stars = (torch.rand_like(out) < 2e-4) & skym
    out = torch.where(stars, torch.full_like(out, float(rng.uniform(8, 25))), out)
    sun_col = int((math.radians(sun[0]) % (2 * math.pi)) * width / (2 * math.pi) + width / 2 - 0.5) % width
    sun_row = int(rows / 2 - f * math.tan(math.radians(sun[1])) - 0.5)
    if 0 <= sun_row < rows:
        for dc in range(-2, 3):
            for dr in range(-2, 3):
                c, rr = (sun_col + dc) % width, sun_row + dr
                if 0 <= rr < rows and dc * dc + dr * dr <= 5 and skym[rr, c]:
                    out[rr, c] = 255
    return out.round().to(torch.uint8).cpu().numpy(), obs


# ============================================================ regions


def make_region(h_full, name, out, a, rng, dev, source_info, h_base=None, craters=None):
    """h_full: heights (m) at 5 m/px including a context border; h_base: the
    same without the small craters (listed in `craters`, grid px units)."""
    m = int(a.context_km * 1000 / RES)
    Hf, Wf = h_full.shape
    if Hf - 2 * m < 300 or Wf - 2 * m < 300:
        m = max(0, min(Hf, Wf) // 2 - 150)
    h = torch.from_numpy(h_full.astype(np.float32)).to(dev)
    albedo = torch.from_numpy(1 + fbm(Hf, Wf, rng, hurst=0.6, rms=0.04)).to(dev)
    ge, gn = gradients(h)
    rmap = render_map(h, rng, albedo=albedo)
    crop = (slice(m, Hf - m), slice(m, Wf - m))
    mp = to_uint8_map(rmap[crop], rng)
    Hm, Wm = mp.shape
    xmin, ymax = -Wm * RES / 2, Hm * RES / 2
    meta = {
        "projection": "orthographic",
        "image_size_pixels": {"width": Wm, "height": Hm},
        "resolution_metres_per_pixel": {"x": RES, "y": RES},
        "bounds_metres": {"xmin": xmin, "xmax": xmin + Wm * RES, "ymin": ymax - Hm * RES, "ymax": ymax},
        "source": source_info,
    }
    root = Path(out) / name
    info = {"source": source_info, "context_px": m, "panoramas": {}}
    n_total = a.train + a.test
    cams = np.c_[rng.uniform(5, Wm - 5, n_total) + m, rng.uniform(5, Hm - 5, n_total) + m]
    micro = MicroRelief(rng, dev)
    rows = {"train": [], "test": []}
    hb = torch.from_numpy(h_base.astype(np.float32)).to(dev) if h_base is not None else None
    cm = None
    if craters is not None and len(craters):
        cr = np.asarray(craters, dtype=np.float64)
        diam = 2 * cr[:, 2] * RES
        depth_ratio = np.where(diam > 1000, cr[:, 3] * (1000 / np.maximum(diam, 1)) ** 0.5, cr[:, 3])
        cm = torch.tensor(
            np.c_[cr[:, 0] * RES, -cr[:, 1] * RES, cr[:, 2] * RES, diam * depth_ratio, diam * 0.04], dtype=torch.float32, device=dev
        )
        # Catalogue of the small craters inside the map, in map metres.
        inm = (cr[:, 0] >= m) & (cr[:, 0] < Wf - m) & (cr[:, 1] >= m) & (cr[:, 1] < Hf - m)
        root.mkdir(parents=True, exist_ok=True)
        with open(root / "craters.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "y", "diameter_m"])
            for cu, cv, rp, _ in cr[inm]:
                w.writerow([xmin + (cu - m + 0.5) * RES, ymax - (cv - m + 0.5) * RES, 2 * rp * RES])
    shadow, sun = None, None
    for i in range(n_total):
        if i % a.sun_batch == 0:
            sun = (float(rng.uniform(0, 360)), float(rng.uniform(a.sun_el[0], a.sun_el[1])))
            shadow = sun_shadow(h, *sun)
        split = "train" if i < a.train else "test"
        pid = f"{i + 1:05d}.png"
        img, obs = render_panorama(h, ge, gn, shadow, albedo, cams[i], sun, micro, rng, width=a.width, rows=a.rows, h_base=hb, craters_m=cm)
        d = root / split / "panoramas"
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img, "L").save(d / pid)
        u, v = cams[i] - m
        rows[split].append({"panorama_id": pid, "x": xmin + (u + 0.5) * RES, "y": ymax - (v + 0.5) * RES})
        info["panoramas"][pid] = {"split": split, "sun_azimuth_deg": sun[0], "sun_elevation_deg": sun[1], "visible_craters": obs}
        if (i + 1) % 50 == 0:
            print(f"  {name}: {i + 1}/{n_total} panoramas", flush=True)
    for split in ["train", "test"]:
        d = root / split / "map"
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mp, "L").save(d / "map.png")
        (d / f"{split}_map_metadata.json").write_text(json.dumps({**meta, "dataset_split": split}, indent=2))
    for split, fname in [("train", root / "train/labels.csv"), ("test", root / "test_labels.csv")]:
        with open(fname, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["panorama_id", "x", "y"])
            w.writeheader()
            w.writerows(rows[split])
    np.save(root / "heights_5m.npy", h_full[crop].astype(np.float16))
    (root / "render_info.json").write_text(json.dumps(info, indent=2))
    print(f"{name}: map {Wm}x{Hm} px, {a.train} train + {a.test} test panoramas -> {root}", flush=True)


def tiles(src, a, rng):
    """Yield (name, heights at 5 m incl. context) windows from a DEM."""
    span_m = (a.tile_km + 2 * a.context_km) * 1000
    tp = int(span_m / src.cell)
    R, C = src.shape
    if tp >= min(R, C):  # small DEM (e.g. one NAC DTM): use it whole
        windows = [(0, 0, R, C)]
    else:
        windows = [(r, c, tp, tp) for r in range(0, R - tp + 1, tp) for c in range(0, C - tp + 1, tp)]
        rng.shuffle(windows)
    made = 0
    for r0, c0, hh, ww in windows:
        if made >= a.max_tiles:
            break
        a_ = src.read(r0, r0 + hh, c0, c0 + ww)
        if np.isnan(a_).mean() > a.max_invalid:
            continue
        hm = resample(fill_nan(a_), src.cell)
        hb, hf, cr = add_detail(hm, src.cell, rng, density_per_km2=a.crater_density)
        made += 1
        yield f"{src.name}_r{r0}_c{c0}", hb, hf, cr, {"dem": src.name, "window_px": [r0, c0, hh, ww], "source_cell_m": src.cell}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dem", nargs="*", default=[], help="DEM files (GeoTIFF, PDS .IMG, .npy)")
    ap.add_argument("--synthetic", action="store_true", help="render fractal test terrain instead of a DEM")
    ap.add_argument("--regions", type=int, default=1, help="synthetic regions to make")
    ap.add_argument("--out", default="runs/dem_data")
    ap.add_argument("--train", type=int, default=400, help="labelled panoramas per region")
    ap.add_argument("--test", type=int, default=100, help="held-out panoramas per region")
    ap.add_argument("--tile-km", type=float, default=8.0, help="map size (km)")
    ap.add_argument("--context-km", type=float, default=4.0, help="terrain kept beyond the map border (km)")
    ap.add_argument("--max-tiles", type=int, default=4, help="regions per DEM")
    ap.add_argument("--max-invalid", type=float, default=0.02, help="max NaN fraction per window")
    ap.add_argument("--cell-m", type=float, help="override DEM pixel size (m)")
    ap.add_argument("--height-unit", choices=["auto", "m", "km"], default="auto")
    ap.add_argument("--add-craters", action="store_true", help="also add small craters to fine DEMs")
    ap.add_argument("--crater-density", type=float, default=150.0, help="craters >=8 m per km^2")
    ap.add_argument("--sun-el", type=float, nargs=2, default=[3.0, 20.0], help="panorama sun elevation range (deg)")
    ap.add_argument("--sun-batch", type=int, default=8, help="panoramas sharing one sun (shadow map reuse)")
    ap.add_argument("--width", type=int, default=6965, help="panorama width (competition: 6965)")
    ap.add_argument("--rows", type=int, default=706, help="panorama height (competition: 706)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    if a.synthetic:
        size = int((a.tile_km + 2 * a.context_km) * 1000 / RES)
        for i in range(a.regions):
            hb, hf, cr = add_detail(synthetic_dem(size, rng), RES, rng, a.crater_density)
            make_region(hf, f"synthetic_{i:02d}", a.out, a, rng, a.device, {"dem": "synthetic fBm", "seed": a.seed}, hb, cr)
    for path in a.dem:
        src = DemSource(path, a.cell_m, a.height_unit)
        print(f"{path}: {src.shape[1]}x{src.shape[0]} px at {src.cell:.2f} m/px", flush=True)
        for name, hb, hf, cr, info in tiles(src, a, rng):
            make_region(hf, name, a.out, a, rng, a.device, info, hb, cr)


if __name__ == "__main__":
    main()
