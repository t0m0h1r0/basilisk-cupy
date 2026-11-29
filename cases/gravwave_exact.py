"""#179 T4 (design/179 15.2): the exact linear gravity wave of cases/r0_trials.gravity_wave (two layers of depth 1/2
between slip walls, rho 1 / 1e-3, mu 1e-2 / (1e-2 / 55), reduced gravity g = 10, no surface tension, a0 = 0.01,
k = 2 pi). The audit's capillary-wave formulation (audit/pr177/capwave_exact.py: linearised Navier-Stokes, Laplace
transform, closed-form layers) with the normal-stress restoring term sigma k^2 replaced by (rho1 - rho2) g, i.e. sigma
replaced by S = (rho1 - rho2) g / k^2; inverted with Talbot's method (docs/notes/124)."""

from __future__ import annotations

import mpmath as mp
import numpy as np

mp.mp.dps = 50
K, A0, H = 2 * mp.pi, mp.mpf("0.01"), mp.mpf("0.5")
RL, RU, ML, MU = mp.mpf(1), mp.mpf("1e-3"), mp.mpf("1e-2"), mp.mpf("1e-2") / 55


def eta_hat(s, g=10.0, sigma=0.0):
    k = K
    S = mp.mpf(sigma) + (RL - RU) * mp.mpf(g) / k ** 2
    m1 = mp.sqrt(k * k + s * RL / ML)
    m2 = mp.sqrt(k * k + s * RU / MU)

    def lower(q, d):
        return q ** d * (mp.tanh(q * H) if d % 2 == 0 else 1)

    def upper(q, d):
        return (-q) ** d * (mp.tanh(q * H) if d % 2 == 0 else 1)

    L = lambda d: [lower(k, d), lower(m1, d), 0, 0]  # noqa: E731
    U = lambda d: [0, 0, upper(k, d), upper(m2, d)]  # noqa: E731
    comb = lambda *terms: [sum(c * v[j] for c, v in terms) for j in range(4)]  # noqa: E731
    rows = [comb((1, L(0)), (-1, U(0))),
            comb((1, L(1)), (-1, U(1))),
            comb((ML, L(2)), (ML * k * k, L(0)), (-MU, U(2)), (-MU * k * k, U(0))),
            comb((MU / k, U(3)), (-MU * k - RU * s / k, U(1)), (-ML / k, L(3)), (ML * k + RL * s / k, L(1)),
                 (-2 * k * (MU - ML), L(1)), (S * k ** 3 / s, L(0)))]
    phi0 = L(0)
    x = mp.lu_solve(mp.matrix(rows), mp.matrix([0, 0, 0, -1j * S * k ** 2 * A0 / s]))
    return (A0 - 1j * k * sum(phi0[j] * x[j] for j in range(4))) / s


def amplitude(t, g=10.0, sigma=0.0):
    return float(mp.invertlaplace(lambda s: eta_hat(s, g, sigma), mp.mpf(float(t)), method="talbot").real)


def read(t, a):
    """cases/r0_trials.gravity_wave's reading: the period from the zero crossings, the damping from the extrema."""
    t, a = np.asarray(t), np.asarray(a)
    ext = [k for k in range(1, len(a) - 1) if abs(a[k]) >= abs(a[k - 1]) and abs(a[k]) >= abs(a[k + 1])]
    zc = [t[k] - a[k] * (t[k + 1] - t[k]) / (a[k + 1] - a[k]) for k in range(len(a) - 1) if a[k] * a[k + 1] < 0]
    return float(2 * np.mean(np.diff(zc))), float(-np.polyfit(t[ext], np.log(np.abs(a[ext])), 1)[0])


def _pt(t):
    return amplitude(t)


if __name__ == "__main__":
    import json
    import multiprocessing

    # check: sigma = 1, g = 0 is the audit's capillary wave (docs/figures/capwave_exact_10periods.json)
    d = json.load(open("docs/figures/capwave_exact_10periods.json")) if __import__("os").path.exists(
        "docs/figures/capwave_exact_10periods.json") else None
    if d:
        print("check vs capillary table", max(abs(amplitude(d["t"][i], 0.0, 1.0) - d["a"][i]) for i in (99, 299, 749)))
    t = list(np.arange(1, int(2.4 / 0.008) + 1) * 0.008)
    with multiprocessing.get_context("spawn").Pool(16) as p:
        a = p.map(_pt, t)
    per, dmp = read(t, a)
    json.dump({"t": t, "a": a, "period": per, "damping": dmp,
               "source": "cases.gravwave_exact (the audit's capillary formulation with sigma k^2 -> (rho1 - rho2) g)"},
              open("docs/figures/gravwave_exact.json", "w"))
    print("period", per, "damping", dmp)
