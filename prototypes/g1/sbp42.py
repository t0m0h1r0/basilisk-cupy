"""#268 (G1): the 4/2 staggered diagonal-norm SBP pair, coefficients as printed in Shashkin, Goyman, Tretyak (2025,
arXiv:2501.07323 v1), appendix A, eqs. (89), (91), (92) -- transcribed from C's table on #268 (C read the PDF); the
4th-order operator is attributed there to Gao, Del Rey Fernandez, Carpenter, Keyes (2019). NOT checked against Gao et
al.'s original (C's note). Placement: vertices x_v = i h (i = 0..N), centres x_c = (j + 1/2) h (j = 0..N-1).
  D_cv (centres -> vertices), H_v, H_c, extrapolations l, r; D_vc from H_v D_cv + D_vc^T H_c = e_r r^T - e_l l^T.
"""

from __future__ import annotations

import numpy as np

ROWS = [[-2, 3, -1], [-1, 1], [1 / 24, -9 / 8, 9 / 8, -1 / 24], [-1 / 71, 6 / 71, -83 / 71, 81 / 71, -3 / 71]]
HV = [7 / 18, 9 / 8, 1.0, 71 / 72]
HC = [13 / 12, 7 / 8, 25 / 24]


def ops(n):
    h = 1.0 / n
    assert n >= 10
    Dcv = np.zeros((n + 1, n))
    for i, row in enumerate(ROWS):                       # first 4 rows (vertices 0..3), columns from centre 0
        Dcv[i, :len(row)] = row
    for i in range(4, n - 3):                            # interior vertices: [1/24, -9/8, 9/8, -1/24] on c_{i-2..i+1}
        Dcv[i, i - 2:i + 2] = ROWS[2]
    for i in range(4):                                   # d_{N+2-i, N+1-j} = -d_{ij} (1-based): mirrored rows
        for j in range(len(ROWS[i])):
            Dcv[n - i, n - 1 - j] = -ROWS[i][j]
    Dcv /= h
    hv = np.ones(n + 1)
    hv[:4], hv[-4:] = HV, HV[::-1]
    hc = np.ones(n)
    hc[:3], hc[-3:] = HC, HC[::-1]
    Hv, Hc = h * np.diag(hv), h * np.diag(hc)
    l = np.zeros(n); l[:3] = np.array([15, -10, 3]) / 8.0
    r = np.zeros(n); r[-3:] = np.array([3, -10, 15]) / 8.0
    el, er = np.zeros(n + 1), np.zeros(n + 1)
    el[0], er[-1] = 1.0, 1.0
    Dvc = np.linalg.solve(Hc, (np.outer(r, er) - np.outer(l, el) - Dcv.T @ Hv))   # D_vc = H_c^{-1}(r e_r^T - l e_l^T - D_cv^T H_v)
    return Dcv, Dvc, Hv, Hc, l, r


def check(n=40):
    """The operators' accuracy on monomials (max error near the ends / inside) and the structure of D_vc."""
    h = 1.0 / n
    Dcv, Dvc, Hv, Hc, l, r = ops(n)
    xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    out = {}
    for p in range(6):
        ecv = np.abs(Dcv @ xc ** p - (p * xv ** (p - 1) if p else 0 * xv))
        evc = np.abs(Dvc @ xv ** p - (p * xc ** (p - 1) if p else 0 * xc))
        out["p%d" % p] = {"Dcv_end": float(ecv[:5].max()), "Dcv_in": float(ecv[6:-6].max()),
                          "Dvc_end": float(evc[:5].max()), "Dvc_in": float(evc[6:-6].max())}
    out["Dvc_interior_row"] = (Dvc[10, 8:13] * h).tolist()
    out["Dvc_row0"] = (Dvc[0, :6] * h).tolist()
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(check(), indent=1))
