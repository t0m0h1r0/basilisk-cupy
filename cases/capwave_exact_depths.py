"""design/168 R9: the exact linear capillary wave with the interface off the channel's middle (depths 1/2 + y0 below
and 1/2 - y0 above), the reference of the shifted heights. The formulation is the audit's (C-2,
audit/pr177/capwave_exact.py on the branch audit/20261128-pr177: the linearised Navier-Stokes of two layers between
slip walls, Laplace transform, closed-form layers, the four interface conditions), with the two depths separate; the
inversion is Talbot's (docs/notes/124: de Hoog of degree 24 fails beyond t ~ 2.5).

    python -m cases.capwave_exact_depths      # docs/figures/capwave_exact_depths.json (y0 = 0.3 h, 0.5 h; N = 32, 64, 128)
"""

from __future__ import annotations

import json
import os

import mpmath as mp
import numpy as np

mp.mp.dps = 50
K, SIG, A0 = 2 * mp.pi, mp.mpf(1), mp.mpf("0.01")
RL, RU, ML, MU = mp.mpf(1), mp.mpf("1e-3"), mp.mpf("1e-2"), mp.mpf("1e-2") / 55


def eta_hat(s, h1, h2):
    """The Laplace transform of the interface's amplitude; h1 the lower (heavy) layer's depth, h2 the upper's."""
    k = K
    m1 = mp.sqrt(k * k + s * RL / ML)
    m2 = mp.sqrt(k * k + s * RU / MU)

    def lower(q, d):
        return q ** d * (mp.tanh(q * h1) if d % 2 == 0 else 1)

    def upper(q, d):
        return (-q) ** d * (mp.tanh(q * h2) if d % 2 == 0 else 1)

    L = lambda d: [lower(k, d), lower(m1, d), 0, 0]  # noqa: E731
    U = lambda d: [0, 0, upper(k, d), upper(m2, d)]  # noqa: E731
    comb = lambda *terms: [sum(c * v[j] for c, v in terms) for j in range(4)]  # noqa: E731
    rows = [comb((1, L(0)), (-1, U(0))),
            comb((1, L(1)), (-1, U(1))),
            comb((ML, L(2)), (ML * k * k, L(0)), (-MU, U(2)), (-MU * k * k, U(0))),
            comb((MU / k, U(3)), (-MU * k - RU * s / k, U(1)), (-ML / k, L(3)), (ML * k + RL * s / k, L(1)),
                 (-2 * k * (MU - ML), L(1)), (SIG * k ** 3 / s, L(0)))]
    phi0 = L(0)
    x = mp.lu_solve(mp.matrix(rows), mp.matrix([0, 0, 0, -1j * SIG * k ** 2 * A0 / s]))
    phi = sum(phi0[j] * x[j] for j in range(4))
    return (A0 - 1j * k * phi) / s


def amplitude(t, y0=0.0):
    h1, h2 = mp.mpf("0.5") + mp.mpf(y0), mp.mpf("0.5") - mp.mpf(y0)
    return float(mp.invertlaplace(lambda s: eta_hat(s, h1, h2), mp.mpf(float(t)), method="talbot").real)


def times(t_end=4.03, every=0.004):
    """The samples of cases.r0_eval.capillary_wave."""
    return [round(k * every, 6) for k in range(1, int(round(t_end / every)) + 1)]


def _point(a):
    return amplitude(*a)


def main() -> None:
    import multiprocessing as mp_

    cases = [(n, dy) for n in (32, 64, 128) for dy in (0.3, 0.5)]
    T = times()
    J = [(t, dy / n) for n, dy in cases for t in T]
    with mp_.get_context("spawn").Pool(int(os.environ.get("NP", "24"))) as pool:
        a = pool.map(_point, J, chunksize=8)
    out = {"source": "cases.capwave_exact_depths (the audit's formulation, audit/pr177/capwave_exact.py, with the two "
                     "depths 1/2 +- y0; Talbot)", "t": T, "cases": []}
    for k, (n, dy) in enumerate(cases):
        out["cases"].append({"n": n, "dy_cells": dy, "y0": dy / n, "a": a[k * len(T):(k + 1) * len(T)]})
    with open(os.path.join("docs", "figures", "capwave_exact_depths.json"), "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
