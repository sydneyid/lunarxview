"""Dependency-free geometry; bounds describe outer edges."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Geometry:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    width: int
    height: int

    @property
    def gx(self):
        return (self.xmax - self.xmin) / self.width

    @property
    def gy(self):
        return (self.ymax - self.ymin) / self.height

    def xy(self, c, r):
        return self.xmin + (c + 0.5) * self.gx, self.ymax - (r + 0.5) * self.gy

    def pixel(self, x, y):
        return (x - self.xmin) / self.gx - 0.5, (self.ymax - y) / self.gy - 0.5

    def validate(self):
        assert (
            self.width > 0
            and self.height > 0
            and self.xmax > self.xmin
            and self.ymax > self.ymin
        )
        assert math.isclose(self.gx, 5, abs_tol=1e-6) and math.isclose(
            self.gy, 5, abs_tol=1e-6
        )

    def crop_box(self, x, y, f):
        c = (x - self.xmin) / self.gx
        r = (self.ymax - y) / self.gy
        return (
            c - f / (2 * self.gx),
            r - f / (2 * self.gy),
            c + f / (2 * self.gx),
            r + f / (2 * self.gy),
        )


def axis_grid(lo, hi, stride):
    assert stride > 0 and hi >= lo
    a = [lo + i * stride for i in range(math.floor((hi - lo) / stride) + 1)]
    if hi - a[-1] > 1e-8:
        a.append(hi)
    return a


def grid(g, stride):
    return [
        (x, y)
        for y in axis_grid(g.ymin + g.gy / 2, g.ymax - g.gy / 2, stride)
        for x in axis_grid(g.xmin + g.gx / 2, g.xmax - g.gx / 2, stride)
    ]


def split_records(rows, footprint, fraction):
    ys = sorted(r["y"] for r in rows)
    cut = ys[min(len(ys) - 1, int(len(ys) * (1 - fraction)))]
    tr = [r for r in rows if r["y"] < cut - footprint]
    va = [r for r in rows if r["y"] >= cut]
    gap = [r for r in rows if cut - footprint <= r["y"] < cut]
    if not tr or not va:
        raise ValueError("Empty spatial split; inspect coordinate coverage")
    return tr, va, gap, cut
