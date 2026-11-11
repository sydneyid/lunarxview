"""Geometry-based (horizon rendering) model for Lunar X-view. Used by polar.py
when the config sets "model": "horizon" (see HORIZON.md).

Map branch, physics in the loop:
  1. A U-Net predicts a relative terrain height map (metres, one value per
     20 m) from the shaded overhead map. A shape-from-shading loss ties it to
     the known map sun (azimuth 90 deg = east, elevation 20 deg): the shading
     re-rendered from the predicted heights must correlate with the map.
  2. For a candidate (x, y) the height map is ray-cast in every direction:
     elevation angle e(r) = atan((h(r) - h0 - camera - r^2/2R) / r), running
     maximum M(r) = max_{r'<=r} e(r') gives occlusion, M(r_max) is the skyline.
  3. That is turned into a synthetic "geometry panorama" on the real
     panorama's row/column grid: per pixel, terrain-vs-sky (soft, so the
     skyline gets gradients) and log distance of the first terrain hit.
A small CNN encodes the geometry panorama; a ResNet-34 encodes the real one;
both give one descriptor per 2.8 deg azimuth bin and are trained with the
same InfoNCE loss as polar.py.

Nothing in the map branch sees map brightness except through the predicted
heights, so the descriptor cannot latch on to lighting or memorise map
appearance directly.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from polar import Head, backbone

HEIGHT_STRIDE = 4  # height map cell = 4 px = 20 m
HEIGHT_LEVELS = 5  # max-pooled pyramid: 20, 40, 80, 160, 320 m cells
MOON_RADIUS_M = 1737400.0


class CConv(nn.Module):
    """Conv + BN + ReLU with wrap-around padding along azimuth (last dim)."""

    def __init__(self, i, o, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(i, o, 3, stride=stride, padding=(1, 0), bias=False)
        self.bn = nn.BatchNorm2d(o)

    def forward(self, x):
        return F.relu(self.bn(self.conv(F.pad(x, (1, 1, 0, 0), mode="circular"))))


def up_block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
    )


class HeightNet(nn.Module):
    """ResNet-34 U-Net: map (1,1,H,W) -> relative height (1,1,H/4,W/4) in metres."""

    def __init__(self, pretrained, scale_m):
        super().__init__()
        self.map_net = backbone(pretrained)  # name keeps the backbone LR group
        self.d3 = up_block(512 + 256, 256)
        self.d2 = up_block(256 + 128, 128)
        self.d1 = up_block(128 + 64, 64)
        self.out = nn.Conv2d(64, 1, 3, padding=1)
        # Default (random) init: a perfectly flat start would make the shading
        # correlation 0/0 and its gradient blow up.
        self.log_scale = nn.Parameter(torch.tensor(math.log(scale_m)))

    def forward(self, m):
        n = self.map_net
        x1 = n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(m)))))  # /4
        x2 = n.layer2(x1)  # /8
        x3 = n.layer3(x2)  # /16
        x4 = n.layer4(x3)  # /32

        def up(a, b, block):
            a = F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
            return block(torch.cat([a, b], 1))

        y = up(up(up(x4, x3, self.d3), x2, self.d2), x1, self.d1)
        return self.out(y) * self.log_scale.exp()


class HorizonModel(nn.Module):
    def __init__(self, cfg, pretrained=False):
        super().__init__()
        self.cfg = cfg
        bins, c, d = cfg["bins"], cfg["head_dim"], cfg["bin_dim"]
        self.height = HeightNet(pretrained, cfg["height_scale_m"])
        # Panorama: ResNet-34 to layer3 (stride 16) -> bins = width / 16.
        self.pano_net = backbone(pretrained)
        self.pano_net.layer4 = nn.Identity()
        self.pano_head = Head(256, c, d)
        # Geometry panorama encoder: (3, rows, cols) -> (d, bins).
        g = cfg["geo_cols"] // bins
        if g not in (1, 2, 4):
            raise ValueError("geo_cols must be 1, 2 or 4 times bins")
        layers, ch = [CConv(3, 32)], 32
        while g > 1:
            layers.append(CConv(ch, ch * 2, stride=2))
            ch, g = ch * 2, g // 2
        layers += [CConv(ch, 64), CConv(64, 64)]
        self.geo_enc = nn.Sequential(*layers)
        self.map_head = Head(64, c, d)
        # Render-and-compare: the panorama branch also predicts the geometry
        # panorama itself (terrain-vs-sky logit, normalised log distance) on
        # the same rows x cols grid the renderer produces.
        if cfg["geo_rows"] * 4 != cfg["pano_height"] or cfg["geo_cols"] * 4 != cfg["pano_width"]:
            raise ValueError("geometry grid must be the panorama at 1/4 resolution")
        self.geo_lat3 = nn.Conv2d(256, 64, 1)
        self.geo_lat1 = nn.Conv2d(64, 64, 1)
        self.geo_dec = nn.Sequential(CConv(64, 64), CConv(64, 64), nn.Conv2d(64, 2, 1))
        self._cache = {}

        # Ray geometry (buffers, not saved).
        k = cfg["radii"]
        r = cfg["r_min_m"] * (cfg["r_max_m"] / cfg["r_min_m"]) ** torch.linspace(0, 1, k)
        dr = torch.cat([r[1:] - r[:-1], r[-1:] - r[-2:-1]])
        cols = cfg["geo_cols"]
        spacing = torch.maximum(dr, 2 * math.pi * r / cols)
        cell = 5.0 * HEIGHT_STRIDE
        lvl = (spacing / cell).log2().floor().clamp(0, HEIGHT_LEVELS - 1).long()
        sign = 1 if cfg["pano_clockwise"] else -1
        az = sign * 2 * math.pi * (torch.arange(cols) + 0.5) / cols
        # Elevation of each geometry row on the cylindrical panorama: the
        # panorama is pano_height rows with the horizon in the middle and
        # focal length pano_width / 2pi (360 deg over the width).
        f = cfg["pano_width"] / (2 * math.pi)
        rows = cfg["geo_rows"]
        step = cfg["pano_height"] / rows
        v = (torch.arange(rows) + 0.5) * step
        phi = torch.atan((cfg["pano_height"] / 2 - v) / f)
        lr = (r / r[0]).log() / math.log(r[-1] / r[0])
        for name, t in dict(radius=r, level=lvl, sin=az.sin(), cos=az.cos(), phi=phi, logr=lr).items():
            self.register_buffer(name, t, persistent=False)

    # -- panorama --
    def pano_with_geometry(self, x):
        """Descriptor and predicted geometry panorama (N, 2, rows, cols)."""
        if x.shape[-1] != 16 * self.cfg["bins"]:
            raise ValueError("pano_width must equal 16 * bins for the horizon model")
        x = F.pad(x, (64, 64, 0, 0), mode="circular")
        n = self.pano_net
        l1 = n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x)))))  # stride 4
        l3 = n.layer3(n.layer2(l1))  # stride 16
        desc = self.pano_head(l3[..., 4:-4])
        up = F.interpolate(self.geo_lat3(l3), size=l1.shape[-2:], mode="bilinear", align_corners=False)
        geo = self.geo_dec((up + self.geo_lat1(l1))[..., 16:-16])
        return desc, geo

    def pano(self, x):
        desc, geo = self.pano_with_geometry(x)
        if self.training:
            self._cache["geo"] = geo
        return desc

    # -- map --
    def map_features(self, m, tile=None):
        h = self.height(m).float()
        return [h] + [F.max_pool2d(h, 2**l) for l in range(1, HEIGHT_LEVELS)]

    def render(self, hp, uv, padded_hw, real_hw):
        """Geometry panorama (N, 3, rows, cols) for camera pixel positions uv."""
        cfg = self.cfg
        hpad, wpad = padded_hw
        h_real, w_real = real_hw
        rpx = self.radius / 5.0
        u = uv[:, 0, None, None] + self.sin[None, :, None] * rpx[None, None]
        v = uv[:, 1, None, None] - self.cos[None, :, None] * rpx[None, None]
        n, a, k = u.shape
        grid_ = torch.stack([2 * (u + 0.5) / wpad - 1, 2 * (v + 0.5) / hpad - 1], -1)
        hs = u.new_zeros(n, a, k)
        for l, f in enumerate(hp):
            ring = (self.level == l).nonzero().squeeze(1)
            if len(ring):
                g = grid_[:, :, ring].reshape(1, n * a, len(ring), 2)
                hs[:, :, ring] = F.grid_sample(f, g, align_corners=False).reshape(n, a, len(ring))
        g0 = torch.stack([2 * (uv[:, 0] + 0.5) / wpad - 1, 2 * (uv[:, 1] + 0.5) / hpad - 1], -1)
        h0 = F.grid_sample(hp[0], g0.view(1, n, 1, 2), align_corners=False).view(n, 1, 1)
        inside = (u >= -0.5) & (u <= w_real - 0.5) & (v >= -0.5) & (v <= h_real - 0.5)
        drop = self.radius**2 / (2 * MOON_RADIUS_M)
        e = torch.atan((hs - h0 - cfg["camera_height_m"] - drop) / self.radius)
        e = torch.where(inside, e, torch.full_like(e, -math.pi / 2))  # off-map: no occlusion
        m = torch.cummax(e, dim=2).values.contiguous()  # (n, a, k), non-decreasing
        sky = m[:, :, -1:]  # skyline elevation per azimuth
        if self.training:
            self._cache["skyline"] = sky[..., 0]
            self._cache["skycover"] = inside.float().mean(2)
        phi = self.phi.view(1, 1, -1).expand(n, a, -1).contiguous()
        # First ray sample whose running max reaches each row's elevation.
        idx = torch.searchsorted(m, phi)  # (n, a, rows) in [0, k]
        hi = idx.clamp(1, k - 1)
        m_hi, m_lo = m.gather(2, hi), m.gather(2, hi - 1)
        w = ((phi - m_lo) / (m_hi - m_lo).clamp_min(1e-6)).clamp(0, 1)
        logd = self.logr[hi - 1] + w * (self.logr[hi] - self.logr[hi - 1])
        logd = torch.where(idx == 0, torch.zeros_like(logd), logd)
        logd = torch.where(idx >= k, torch.ones_like(logd), logd)
        tau = math.radians(cfg["skyline_softness_deg"])
        ground = torch.sigmoid((sky - phi) / tau)  # differentiable skyline
        cover = inside.float().mean(2, keepdim=True).expand(-1, -1, phi.shape[-1])
        g = torch.stack([ground, logd, cover], 1)  # (n, 3, cols, rows)
        return g.transpose(2, 3)  # (n, 3, rows, cols)

    def map_desc(self, feats, uv, padded_hw, real_hw):
        g = self.render(feats, uv.float(), padded_hw, real_hw)
        if self.training:
            self._cache["render"] = g
        return self.map_head(self.geo_enc(g))

    # -- render-and-compare --
    def geometry_loss(self, n_true):
        """Predicted geometry panorama vs the one rendered at the TRUE position
        (first n_true gallery items). Gradients reach both branches: the
        panorama net learns to read geometry, and the height net is pushed to
        produce terrain whose skyline matches what the camera saw."""
        pred, rend = self._cache.pop("geo"), self._cache.pop("render")[:n_true]
        target, depth, cover = rend[:, 0], rend[:, 1], rend[:, 2]
        bce = F.binary_cross_entropy_with_logits(pred[:, 0].float(), target, reduction="none")
        sky = (cover * bce).sum() / cover.sum().clamp_min(1)
        w = cover * target.detach()
        dep = (w * (torch.sigmoid(pred[:, 1].float()) - depth).abs()).sum() / w.sum().clamp_min(1)
        return sky + self.cfg["depth_weight"] * dep

    def skyline_loss(self, n_true, real_deg):
        """Rendered skyline at the TRUE positions vs the skyline extracted from
        the real panorama (degrees, NaN where none found). Huber, weighted by
        how much of each ray lies on the map (off-map terrain is invisible to
        the renderer). Gradients reach the height net: this is what pins down
        the large-scale terrain shape that shading alone cannot."""
        rend = torch.rad2deg(self._cache.pop("skyline")[:n_true])
        cover = self._cache.pop("skycover")[:n_true]
        ok = torch.isfinite(real_deg)
        w = cover**2 * ok
        err = F.huber_loss(rend, torch.nan_to_num(real_deg), reduction="none", delta=self.cfg["skyline_huber_deg"])
        return (w * err).sum() / w.sum().clamp_min(1)

    def geometry_score(self, pred, rend):
        """Discrepancy (lower = better) between predicted (N,2,R,C) and
        rendered (N,3,R,C) geometry panoramas: coverage-weighted terrain/sky
        disagreement plus depth disagreement where both see terrain."""
        gp, dp = torch.sigmoid(pred[:, 0].float()), torch.sigmoid(pred[:, 1].float())
        gr, dr, c = rend[:, 0], rend[:, 1], rend[:, 2]
        sky = (c * (gp - gr).abs()).sum((1, 2)) / c.sum((1, 2)).clamp_min(1)
        both = c * gp * gr
        dep = (both * (dp - dr).abs()).sum((1, 2)) / both.sum((1, 2)).clamp_min(1)
        return sky + self.cfg["depth_weight"] * dep

    # -- shape-from-shading regulariser --
    def sun_vector(self, k, flip):
        """Map sun direction in image coordinates (u east, v south, z up),
        after the same dihedral transform the map went through."""
        cfg = self.cfg
        az, el = math.radians(cfg["map_sun_azimuth_deg"]), math.radians(cfg["map_sun_elevation_deg"])
        su, sv, sz = math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)
        if flip:
            su = -su
        for _ in range(k):
            su, sv = -sv, su
        return su, sv, sz

    def shade(self, h, k=0, flip=False):
        """Predicted map brightness (up to gain/offset) for heights h
        (1,1,H,W at 20 m cells); returns the interior (H-2, W-2).

        Reflectance: hapke_weight * Lommel-Seeliger (a close stand-in for the
        dataset's Hapke term at nadir viewing) + rest Lambert. Cast shadows:
        a cell is dark if terrain between it and the sun rises above the sun
        elevation (soft, differentiable)."""
        cfg = self.cfg
        cell = 5.0 * HEIGHT_STRIDE
        hu = (h[..., 1:-1, 2:] - h[..., 1:-1, :-2]) / (2 * cell)  # d/d(east)
        hv = (h[..., 2:, 1:-1] - h[..., :-2, 1:-1]) / (2 * cell)  # d/d(south)
        su, sv, sz = self.sun_vector(k, flip)
        norm = torch.sqrt(1 + hu**2 + hv**2)
        cos_i = ((-hu * su - hv * sv + sz) / norm).clamp_min(0)
        cos_e = 1 / norm  # camera looks straight down
        w = cfg.get("hapke_weight", 0.0)
        r = w * 2 * cos_i / (cos_i + cos_e) + (1 - w) * cos_i
        if cfg.get("cast_shadows", False):
            r = r * (1 - self.cast_shadow(h, su, sv, sz)[..., 1:-1, 1:-1])
        return r

    def cast_shadow(self, h, su, sv, sz):
        """Soft shadow mask (1 = shadowed). Sun must lie along an image axis
        (true for azimuth 90 deg and all dihedral transforms)."""
        cell = 5.0 * HEIGHT_STRIDE
        along_u = abs(su) >= abs(sv)
        if abs(su) > 1e-6 and abs(sv) > 1e-6:
            raise ValueError("cast_shadows needs the map sun along an image axis")
        toward = su if along_u else sv
        x = h if along_u else h.transpose(-1, -2)
        if toward < 0:
            x = x.flip(-1)
        # Sun toward +last dim. Shadowed if some cell further toward the sun is
        # above the sun ray: max_{t'>t}(h(t') - c t') > h(t) - c t.
        c = cell * sz / math.hypot(su, sv)
        q = x - c * torch.arange(x.shape[-1], device=x.device, dtype=x.dtype)
        suffix = torch.cummax(q.flip(-1), dim=-1).values.flip(-1)
        beyond = torch.cat([suffix[..., 1:], torch.full_like(suffix[..., :1], -1e9)], -1)
        shadow = torch.sigmoid((beyond - q) / self.cfg.get("shadow_softness_m", 2.0))
        if toward < 0:
            shadow = shadow.flip(-1)
        return shadow if along_u else shadow.transpose(-1, -2)

    def aux_loss(self, feats, m, real_hw, k, flip):
        """1 - correlation between the map and the shading rendered from the
        predicted heights under the map's known sun, plus a tilt penalty
        (shading cannot see a global tilt)."""
        cfg = self.cfg
        hr, wr = real_hw[0] // HEIGHT_STRIDE, real_hw[1] // HEIGHT_STRIDE
        h = feats[0][..., :hr, :wr]
        pred = self.shade(h, k, flip)
        img = F.avg_pool2d(m.float(), HEIGHT_STRIDE)[..., :hr, :wr][..., 1:-1, 1:-1]
        a, b = pred.flatten(), img.flatten()
        a, b = a - a.mean(), b - b.mean()
        corr = (a * b).sum() / (a.norm() * b.norm() + 1e-6)
        cell = 5.0 * HEIGHT_STRIDE
        hu = (h[..., :, 1:] - h[..., :, :-1]).mean() / cell
        hv = (h[..., 1:, :] - h[..., :-1, :]).mean() / cell
        return (1 - corr) + cfg["tilt_weight"] * (hu**2 + hv**2)
