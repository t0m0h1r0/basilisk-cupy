"""#268 G1 (B, F 12-02 08:48): the y direction's COMPACT wall closure of D (design/268_g1_wall_closure.md 6.2, 6.3;
the coefficients of design/checks/268_g1_compact_selection.py select(C6.hc_block(5), "acc") -- saved by A to
docs/figures/g1_compact_sol.json with scipy, since the research venv has none). `build` is D's `build` transcribed
(numpy only), checked bitwise against D's output. Point values in y: u, phi at the centres, v at the vertices; T = A^{-1}
(interior rows (-17, 308, 5178, 308, -17)/5760), D = (Dl T) / (H_c h), G = -H_v^{-1} D^T H_c, L_u = D G (no-slip),
L_v = (G D) on the interior vertices.
"""

from __future__ import annotations

import json
import os

import numpy as np

_SOL = None


def sol():
    global _SOL
    if _SOL is None:
        p = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "figures", "g1_compact_sol.json")
        d = json.load(open(p))
        d["B"] = np.array(d["B"])
        d["INNER"] = np.array(d["INNER"])
        _SOL = d
    return _SOL


def build(n, mutant=None):
    """mutant \"hv0_half\" (C's important 1 on #469, a detection check only): the wall vertex weight H_v0 = 1/2 (the
    interior's extension) instead of D's (#477's wall conditions dropped)."""
    S = sol()
    R, NCOL, INNER = S["R"], S["NCOL"], S["INNER"]
    h = 1.0 / n
    A = np.zeros((n + 1, n + 1))
    A[0, 0] = A[n, n] = 1.0
    hv, hc = np.ones(n + 1), np.ones(n)
    for r in range(R + 1, n - R):
        A[r, r - 2:r + 3] = INNER
    for r in range(1, R + 1):
        for c in range(NCOL):
            A[r, c] = A[n - r, n - c] = S["B"][r - 1, c] / S["hv"][r - 1]
        hv[r] = hv[n - r] = S["hv"][r - 1]
    hv[0] = hv[n] = 0.5 if mutant == "hv0_half" else S["hv0"]
    for i in range(len(S["hc"])):
        hc[i] = hc[n - 1 - i] = S["hc"][i]
    Tm = np.linalg.inv(A)
    Dl = np.zeros((n, n + 1))
    for j in range(n):
        Dl[j, j], Dl[j, j + 1] = -1.0, 1.0
    Dfull = (Dl @ Tm) / (hc[:, None] * h)
    Hc, Hv = hc * h, hv * h
    Gfull = -(Dfull.T * Hc) / Hv[:, None]
    return {"Dy": Dfull[:, 1:n], "Gy": Gfull[1:n, :], "Lu": Dfull @ Gfull, "Lv": (Gfull @ Dfull)[1:n, 1:n],
            "Hc": Hc, "Hv": Hv, "cond": float(np.linalg.cond(A))}
