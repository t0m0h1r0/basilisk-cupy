"""design/240 15.3 節 (2) の数値の再計算（docs/figures/r0t_v0_2.json）：連成、CFL 1/64 との差の最大、N = 32 -> 64 の比。"""
import json

import numpy as np

R = {(r["mode"], r.get("nu"), r["n"], round(r["cfl"], 6)): np.array(r["u"])[0]
     for r in json.load(open("docs/figures/r0t_v0_2.json")) if "u" in r}


def m(nu, n, c, dmin=None, cells=None):
    d = np.abs(R[("coupled", nu, n, c)] - R[("coupled", nu, n, round(1 / 64, 6))])
    i = np.arange(n)
    s = np.minimum(i, n - 1 - i)
    w = np.minimum.outer(s, s)
    sel = (w + 0.5) / n >= dmin if dmin is not None else w >= cells
    return d[sel].max()


for nu in (0.1, 4.0):
    for label, kw in (("dist>=0.125", dict(dmin=0.125)), ("dist>=0.25", dict(dmin=0.25)), (">=4 cells", dict(cells=4)),
                      ("all", dict(cells=0))):
        print("nu=%-4g %-12s %s" % (nu, label, " / ".join("%.2f" % (m(nu, 32, c, **kw) / m(nu, 64, c, **kw)) for c in (0.5, 0.25, 0.125))))
