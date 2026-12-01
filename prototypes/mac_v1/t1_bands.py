"""#319 design/319 10.15 T1 (the user's directive 14, 1; F's assignment): from the existing V-1 error fields only (no
new runs), the box (E-6) errors of the prototype and of the current by the distance from the nearest wall, in bands
of [0, 0.5] split in 8 (width 1/16): per band the max |error| over both components and its ratio prototype / current
and difference. Each method's error field against the exact values of its own representation (the prototype: face
values against the exact face values; the current: cell values against the exact cell averages; design/319 12.7),
each placed at its own points (faces / cell centres). Also: the distance from the wall of the interior's
(>= 0.125) max of each method.

    MAC_V1_FIELDS=<prototype fields> R0T_V1_B_FIELDS=<current fields> python -m prototypes.mac_v1.t1_bands
"""

from __future__ import annotations

import json
import sys

import numpy as np

from prototypes.mac_v1 import controls as K
from prototypes.mac_v1 import v1

BANDS = np.linspace(0.0, 0.5, 9)


def _dist(x, y):
    return np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))


def bands(nu, n, dt, t):
    f = K.load(K.key("V1", "D", nu, n, dt), t)
    cur, name = v1._current_field("box", nu, n, dt, t)
    if f is None or cur is None:
        return None
    h = 1.0 / n
    eu, ev = v1._exact("box", n, nu, t)
    pu, pv = np.abs(f[0] - eu), np.abs(f[1] - ev)                 # faces: u (n+1, n), v (n, n+1)
    xf, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    du = _dist(*np.meshgrid(xf, xc, indexing="ij"))
    dv = _dist(*np.meshgrid(xc, xf, indexing="ij"))
    cu_e, cv_e = v1._exact_cells("box", nu, n, t)
    cu, cv = np.abs(cur[0] - cu_e), np.abs(cur[1] - cv_e)
    dc = _dist(*np.meshgrid(xc, xc, indexing="ij"))
    pe, pd = np.concatenate([pu.ravel(), pv.ravel()]), np.concatenate([du.ravel(), dv.ravel()])
    ce, cd = np.concatenate([cu.ravel(), cv.ravel()]), np.concatenate([dc.ravel(), dc.ravel()])
    rows = []
    for a, b in zip(BANDS[:-1], BANDS[1:]):
        mp = (pd >= a) & (pd < b + (1e-12 if b == 0.5 else 0))
        mc = (cd >= a) & (cd < b + (1e-12 if b == 0.5 else 0))
        p = float(pe[mp].max()) if mp.any() else None
        c = float(ce[mc].max()) if mc.any() else None
        rows.append({"band": [float(a), float(b)], "prototype": p, "current": c,
                     "ratio": p / c if (p is not None and c) else None,
                     "difference": p - c if (p is not None and c is not None) else None})
    ip, ic = pd >= 0.125, cd >= 0.125
    return {"nu": nu, "n": n, "dt": dt, "t": t, "current_file": name, "bands": rows,
            "interior_max": {"prototype": float(pe[ip].max()), "current": float(ce[ic].max()),
                             "prototype_at_distance": float(pd[ip][np.argmax(pe[ip])]),
                             "current_at_distance": float(cd[ic][np.argmax(ce[ic])])}}


def main(out="docs/figures/mac_v1_t1_bands.json"):
    K.RUNS.clear()                                        # a field is read only for a finished run (controls.load)
    K.RUNS.update(json.load(open(v1.RECORDS))["runs"])
    res = []
    for nu in (0.05, 0.18):
        for n in (64, 128):
            for dt in (1 / 1024, 1 / 2048, 1 / 4096):
                for t in (0.5, 1.0):
                    r = bands(nu, n, dt, t)
                    if r is not None:
                        res.append(r)
    with open(out, "w") as fh:
        json.dump({"rows": res}, fh, indent=1)
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
