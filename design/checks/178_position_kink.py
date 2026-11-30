"""design/178 の 14 節の確認：位置のポテンシャル（ライブラリの `interface.heights.position`）が、静止の釣り合い（平面の界面）で
体積率について滑らかかどうか。時間発展はしない（ソルバーは動かさない。ライブラリの幾何の関数を、合成の体積率に当てるだけ）。

平面の界面（法線 (sin θ, cos θ)、箱の中心から法線方向に offset セル）の厳密な体積率 f0 に対して、壁から 6 セル以上離れた
界面のセル j の体積率を ±d だけ変え、界面のセル i のポテンシャル φ_i の変化から、片側の微分
    J+_ij = (φ_i(f0 + d e_j) − φ_i(f0)) / d,    J−_ij = (φ_i(f0) − φ_i(f0 − d e_j)) / d
を出す。滑らかなら J+ = J−。「折れ」の指標 K = max|J+ − J−| / max|J|。

実行：PYTHONPATH=. python design/checks/178_position_kink.py     （numpy。約 1 分）
"""

import math
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from basilisk_cupy import BoundaryConditions, CartesianGrid  # noqa: E402
from basilisk_cupy.interface.fractions import fraction  # noqa: E402
from basilisk_cupy.interface.heights import NODATA, position  # noqa: E402


def kink(n, offset_cells, theta=45.0, d=1e-7, margin=6):
    th = math.radians(theta)
    nx, ny = math.sin(th), math.cos(th)
    grid, bc = CartesianGrid((n, n)), BoundaryConditions()
    off = offset_cells / n
    f0 = np.asarray(fraction(grid, lambda x, y: -(nx * (x - 0.5) + ny * (y - 0.5 - off))))
    G1, Z = ((1e-3 - 1.0) * (-nx), (1e-3 - 1.0) * (-ny)), (0.5, 0.5 + off)
    phi = lambda f: np.asarray(position(f, bc, grid, G1, Z))  # noqa: E731
    p0 = phi(f0)
    i = np.arange(n)
    wd = np.minimum.reduce([i[:, None] + 0 * i, n - 1 - i[:, None] + 0 * i, i[None, :] + 0 * i[:, None],
                            n - 1 - i[None, :] + 0 * i[:, None]])
    cells = [tuple(c) for c in np.argwhere((f0 > 1e-12) & (f0 < 1 - 1e-12) & (wd >= margin))]
    m = len(cells)
    J = {s: np.zeros((m, m)) for s in (1.0, -1.0)}
    for b, cb in enumerate(cells):
        for s in (1.0, -1.0):
            f = f0.copy()
            f[cb] += s * d
            p = phi(f)
            for a, ca in enumerate(cells):
                ok = p[ca] != NODATA and p0[ca] != NODATA
                J[s][a, b] = (p[ca] - p0[ca]) / (s * d) if ok else 0.0
    mean = 0.5 * (J[1.0] + J[-1.0])
    scale = np.abs(mean).max()
    fr = np.unique(np.round(f0[tuple(np.array(cells).T)], 3))
    return {"cells": m, "fractions": fr, "phi0": float(np.abs(p0[tuple(np.array(cells).T)]).max()),
            "K": float(np.abs(J[1.0] - J[-1.0]).max() / scale), "scale": float(scale)}


if __name__ == "__main__":
    print("位置のポテンシャルの折れ K = max|J+ − J−| / max|J|（N = 32。内部の界面のセル）")
    out = {}
    for theta, offsets in ((45.0, (8.0, 8.02, 8.25, 8.44, 8.5, 8.75, 8.98, 1.0, 3.0, 3.44)),
                           (26.565, (4.0, 4.25, 4.5, 4.75, 7.4)), (40.0, (4.0, 4.44, 7.4)), (10.0, (4.0, 4.44))):
        for off in offsets:
            r = kink(32, off, theta)
            out[theta, off] = r["K"]
            print("  θ = %-7g offset %-5g セル：界面のセル %2d、体積率 %s、|φ0| の最大 %.0e、K = %.3f" % (
                theta, off, r["cells"], np.array2string(r["fractions"][:5], precision=3), r["phi0"], r["K"]))
    assert out[45.0, 8.0] < 1e-3 and out[45.0, 1.0] < 1e-3 and out[45.0, 3.0] < 1e-3      # the lattice phase: smooth
    assert all(out[45.0, o] > 0.5 for o in (8.25, 8.44, 8.5, 8.75, 3.44))                # off the lattice: a kink of the size of J
    print("ok")
