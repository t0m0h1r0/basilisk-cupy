"""#252 (B's item 4): why the static drop started from an EXACTLY zero velocity takes another branch than one with a
1e-12 perturbation (note 134: 2.9e-6 apart after 60 steps, while two perturbed runs agree to 7e-13). The two runs
(cases.r0_252.static_drop's set-up, N = 32, the child average) compared after every step: max|du|, max|df|,
max|dp|, dt, and the cells with 0 < f <= 1e-10 or 1 - 1e-10 <= f < 1 (slivers) and with f exactly 0 / 1 next to
the interface.

    python -m cases.r0_252_branch      # docs/figures/r0_252_branch.json
"""
import json
import os
import sys

import numpy as np


def run(perturb, steps=60, n=32, seed=1):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    g = CartesianGrid((n, n))
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10, mu=1e-2)
    c = (0.5 + 0.3 / n, 0.5 + 0.2 / n)
    f = fraction(g, lambda x, y: 0.2 ** 2 - (x - c[0]) ** 2 - (y - c[1]) ** 2, refine=4)
    tp = TwoPhase(ns, CellField.from_interior(g, f, BoundaryConditions.periodic(2)), rho1=1.0, rho2=1e-3,
                  mu1=1e-2, mu2=1e-2 / 55, conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
    tp.add_surface_tension(1.0)
    if perturb:
        rng = np.random.default_rng(seed)
        for comp in ns.u.components:
            comp.interior = comp.interior + perturb * rng.standard_normal((n, n))
    ns.start()
    hist = []
    for _ in range(steps):
        ns.step()
        ff = np.asarray(tp.f.interior)
        hist.append({"u": np.stack([np.asarray(q.interior).copy() for q in ns.u.components]), "f": ff.copy(),
                     "p": np.asarray(ns.p.interior).copy(), "dt": float(ns.clock.dt),
                     "slivers": int(((ff > 0) & (ff <= 1e-10)).sum() + ((ff < 1) & (ff >= 1 - 1e-10)).sum()),
                     "tiny": int(((ff > 0) & (ff < 1e-6)).sum()), "zero": int((ff == 0).sum())})
    return hist


if __name__ == "__main__":
    A, B, C = run(0.0), run(1e-12), run(1e-12, seed=2)
    out = []
    for k, (a, b, c) in enumerate(zip(A, B, C)):
        row = {"step": k + 1, "du_AB": float(np.abs(a["u"] - b["u"]).max()), "du_BC": float(np.abs(b["u"] - c["u"]).max()),
               "df_AB": float(np.abs(a["f"] - b["f"]).max()), "dp_AB": float(np.abs(a["p"] - b["p"]).max()),
               "dt_AB": a["dt"] - b["dt"], "slivers": (a["slivers"], b["slivers"], c["slivers"]),
               "tiny_f": (a["tiny"], b["tiny"], c["tiny"]), "f_zero": (a["zero"], b["zero"], c["zero"])}
        out.append(row)
        if k < 12 or k % 10 == 9:
            print(row, flush=True)
    json.dump(out, open(os.path.join("docs", "figures", "r0_252_branch.json"), "w"), default=float)
