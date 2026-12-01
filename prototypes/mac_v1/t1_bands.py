"""#319 design/319 10.15 T1 (the user's directive 14, 1; F's assignment): from the existing V-1 error fields only (no
new runs), the box (E-6) errors of the prototype and of the current by the distance from the nearest wall, in bands
of [0, 0.5] split in 8 (width 1/16): per band the max |error| over both components and its ratio prototype / current
and difference. Each method's error field against the exact values of its own representation (the prototype: face
values against the exact face values; the current: cell values against the exact cell averages; design/319 12.7),
each placed at its own points (faces / cell centres). Also: the distance from the wall of the interior's
(>= 0.125) max of each method. T1' (F's decision on #374, the reading fixed before the values): the prototype's error
also against the exact POINT values at the face centres (``prototype_point``), its bands and grid ratios -- compared
only with the prototype's own error against the face averages, never with the current (whose error is against its
cell averages: a ratio of two different representations; PR #374 C). The current
fields' sha256 are checked against the published F reading (``mac_v1_main_read.json``).

    MAC_V1_FIELDS=<prototype fields> R0T_V1_B_FIELDS=<current fields> python -m prototypes.mac_v1.t1_bands
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

from prototypes.mac_v1 import controls as K
from prototypes.mac_v1 import v1

BANDS = np.linspace(0.0, 0.5, 9)


def _dist(x, y):
    return np.minimum(np.minimum(x, 1 - x), np.minimum(y, 1 - y))


def _band_max(e, d):
    out = []
    for a, b in zip(BANDS[:-1], BANDS[1:]):
        m = (d >= a) & (d < b + (1e-12 if b == 0.5 else 0))
        out.append(float(e[m].max()) if m.any() else None)
    return out


def bands_from(f, cur, nu, n, t):
    """The bands of the given fields: f the prototype's face values (u (n+1, n), v (n, n+1)), cur the current's cell
    values; each against its own exact values. Also (T1', F's decision on #374) the prototype's error against the
    exact POINT values at the face centres."""
    from cases import r0_box_exact as B

    h = 1.0 / n
    eu, ev = v1._exact("box", n, nu, t)                            # the exact face averages
    xf, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    Xu, Yu = np.meshgrid(xf, xc, indexing="ij")
    Xv, Yv = np.meshgrid(xc, xf, indexing="ij")
    pu_pt, _ = B.velocity(Xu, Yu, t)                              # the exact point values at the face centres
    _, pv_pt = B.velocity(Xv, Yv, t)
    pe = np.concatenate([np.abs(f[0] - eu).ravel(), np.abs(f[1] - ev).ravel()])
    pe_pt = np.concatenate([np.abs(f[0] - pu_pt).ravel(), np.abs(f[1] - pv_pt).ravel()])
    pd = np.concatenate([_dist(Xu, Yu).ravel(), _dist(Xv, Yv).ravel()])
    cu_e, cv_e = v1._exact_cells("box", nu, n, t)
    dc = _dist(*np.meshgrid(xc, xc, indexing="ij")).ravel()
    ce, cd = np.concatenate([np.abs(cur[0] - cu_e).ravel(), np.abs(cur[1] - cv_e).ravel()]), np.concatenate([dc, dc])
    P, C, Q = _band_max(pe, pd), _band_max(ce, cd), _band_max(pe_pt, pd)
    rows = [{"band": [float(a), float(b)], "prototype": p, "current": c, "prototype_point": q,
             "ratio": p / c if (p is not None and c) else None,
             "difference": p - c if (p is not None and c is not None) else None}
            for a, b, p, c, q in zip(BANDS[:-1], BANDS[1:], P, C, Q)]
    ip, ic = pd >= 0.125, cd >= 0.125
    return {"bands": rows,
            "interior_max": {"prototype": float(pe[ip].max()), "current": float(ce[ic].max()),
                             "prototype_point": float(pe_pt[ip].max()),
                             "prototype_at_distance": float(pd[ip][np.argmax(pe[ip])]),
                             "current_at_distance": float(cd[ic][np.argmax(ce[ic])])}}


def _recorded_sha():
    """The current fields' sha256 in the published F reading (PR #374 C's minor 3)."""
    out = {}

    def walk(x):
        if isinstance(x, dict):
            if "sha256" in x and "file" in x:
                out[x["file"]] = x["sha256"]
            for v in x.values():
                walk(v)
    walk(json.load(open(str(v1.RECORDS).replace(".json", "_read.json"))))
    return out


def bands(nu, n, dt, t, shas=None):
    f = K.load(K.key("V1", "D", nu, n, dt), t)
    cur, name = v1._current_field("box", nu, n, dt, t)
    if f is None or cur is None:
        return None
    with open(os.path.join(v1.CURRENT_FIELDS, name), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    r = {"nu": nu, "n": n, "dt": dt, "t": t, "current_file": name, "current_sha256": sha,
         "current_sha256_matches_record": (shas or {}).get(name) == sha}
    r.update(bands_from(f, cur, nu, n, t))
    return r


def main(out="docs/figures/mac_v1_t1_bands.json"):
    K.RUNS.clear()                                        # a field is read only for a finished run (controls.load)
    K.RUNS.update(json.load(open(v1.RECORDS))["runs"])
    shas = _recorded_sha()
    res = []
    for nu in (0.05, 0.18):
        for n in (64, 128):
            for dt in (1 / 1024, 1 / 2048, 1 / 4096):
                for t in (0.5, 1.0):
                    r = bands(nu, n, dt, t, shas)
                    if r is not None:
                        res.append(r)
    files = sorted({r["current_file"] for r in res})
    if len(res) != 24:                                    # PR #374 E's minor: never a record with missing fields
        raise SystemExit("only %d of the 24 pairs could be read (fields missing)" % len(res))
    ok = all(r["current_sha256_matches_record"] for r in res)
    if not ok:                                            # PR #374 C's note 2: never a record from unchecked fields
        raise SystemExit("the current fields do not match the published sha256: " +
                         ", ".join(r["current_file"] for r in res if not r["current_sha256_matches_record"]))
    with open(out, "w") as fh:
        json.dump({"current_files": files, "current_sha256_all_match": ok, "rows": res}, fh, indent=1)
    return res


if __name__ == "__main__":
    main(*sys.argv[1:])
