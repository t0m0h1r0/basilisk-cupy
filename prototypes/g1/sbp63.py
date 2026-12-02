"""#268 (G1; F 12-02): the 6/3 staggered diagonal-norm SBP pair, Shashkin, Goyman, Tretyak (2025, arXiv:2501.07323 v1),
appendix A eqs. (90), (93), (96), transcribed by A from the arXiv PDF's text (the fractions read as numerator /
denominator). Free parameters: the paper's own choice for its experiments (sect. 6.1: "defined by minimization of the
objective function (16)"), eq. (95): c34 = 0.467391226104632, c55 = -0.723617281756727. A does not choose or tune them.
Three readings fixed by the paper's stated order (boundary rows exact to cubics, interior to degree 6), each the ONLY
single-coefficient change that makes all four conditions p = 0..3 hold at rounding (A's check, recorded on #268):
  d23 = (-2591700 c34 + 2846555) / 2191104 (the text reads "- 2846555": a sign lost in the extraction or a typo);
  d57 = 3 / 628 (the text "3 628"; A first guessed 3/640, which fails);
  the interior row [-3/640, 25/384, -75/64, 75/64, -25/384, 3/640] (the text reads 75/256, which is not consistent).
NOT checked against an independent source of the 6/3 coefficients (the paper says they are new).
"""

from __future__ import annotations

import numpy as np

C34, C55 = 0.467391226104632, -0.723617281756727


def rows(c34=C34, c55=C55):
    a, b = c34, c55
    return [
        [(-60711983 + 15005904 * b + 5183400 * a) / 21888000, (101173243 - 30011808 * b - 15550200 * a) / 17510400,
         (-7780959 + 1727800 * a) / 1459200, (-5183400 * a + 35609465 + 30011808 * b) / 8755200,
         (-7502952 * b - 5209847) / 2188800, (18712829 + 30011808 * b + 1727800 * a) / 29184000],
        [(-53376169 - 30011808 * b - 10366800 * a) / 43822080, (7190801 + 10003936 * b + 5183400 * a) / 5842944,
         (-2591700 * a + 2846555) / 2191104, (-27181195 - 30011808 * b + 5183400 * a) / 8764416,
         (7223559 + 10003936 * b) / 2921472, (-59866697 - 90035424 * b - 5183400 * a) / 87644160],
        [(332488 + 625246 * b + 215975 * a) / 353280, (-6326795 - 10003936 * b - 5183400 * a) / 2260992,
         (1727800 * a - 665205) / 565248, (8940511 + 10003936 * b - 1727800 * a) / 1130496,
         (-3843253 - 5001968 * b) / 565248, (21758409 + 30011808 * b + 1727800 * a) / 11304960],
        [(-17586239 - 30011808 * b - 10366800 * a) / 36541440, (14084351 + 30011808 * b + 15550200 * a) / 14616576,
         (-215975 * a) / 152256, (5183400 * a - 30011808 * b - 21697151) / 7308288,
         (25503551 + 30011808 * b) / 7308288, (-24437759 - 30011808 * b - 1727800 * a) / 24360960],
        [(9606527 + 15005904 * b + 5183400 * a) / 65111040, (-4598783 - 10003936 * b - 5183400 * a) / 17362944,
         (-4811905 + 5183400 * a) / 13022208, (5665537 - 5183400 * a + 30011808 * b) / 26044416,
         (-312623 * b) / 271296, (68894207 + 90035424 * b + 5183400 * a) / 260444160, 3 / 628],
    ]


INTERIOR = [-3 / 640, 25 / 384, -75 / 64, 75 / 64, -25 / 384, 3 / 640]   # row 6: columns c2..c7 (vertex 5)
HV = [95 / 288, 317 / 240, 23 / 30, 793 / 720, 157 / 160]
HC = [325363 / 276480, 144001 / 276480, 43195 / 27648, 86857 / 138240, 312623 / 276480, 271229 / 276480]


def ops(n):
    h = 1.0 / n
    assert n >= 16
    R = rows()
    Dcv = np.zeros((n + 1, n))
    for i, row in enumerate(R):
        Dcv[i, :len(row)] = row
    for i in range(5, n - 4):                              # interior vertices: c_{i-3..i+2}
        Dcv[i, i - 3:i + 3] = INTERIOR
    for i in range(5):
        for j in range(len(R[i])):
            Dcv[n - i, n - 1 - j] = -R[i][j]
    Dcv /= h
    hv = np.ones(n + 1); hv[:5], hv[-5:] = HV, HV[::-1]
    hc = np.ones(n); hc[:6], hc[-6:] = HC, HC[::-1]
    Hv, Hc = h * np.diag(hv), h * np.diag(hc)
    l = np.zeros(n); l[:4] = np.array([35, -35, 21, -5]) / 16.0
    r = np.zeros(n); r[-4:] = np.array([-5, 21, -35, 35]) / 16.0
    el, er = np.zeros(n + 1), np.zeros(n + 1)
    el[0], er[-1] = 1.0, 1.0
    Dvc = np.linalg.solve(Hc, (np.outer(r, er) - np.outer(l, el) - Dcv.T @ Hv))
    return Dcv, Dvc, Hv, Hc, l, r


def check(n=48):
    h = 1.0 / n
    Dcv, Dvc, Hv, Hc, l, r = ops(n)
    xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    out = {}
    for p in range(8):
        dv = p * xv ** (p - 1) if p else 0 * xv
        dc = p * xc ** (p - 1) if p else 0 * xc
        ecv, evc = np.abs(Dcv @ xc ** p - dv), np.abs(Dvc @ xv ** p - dc)
        out["p%d" % p] = {"Dcv_end": float(ecv[:6].max()), "Dcv_in": float(ecv[8:-8].max()),
                          "Dvc_end": float(evc[:7].max()), "Dvc_in": float(evc[9:-9].max())}
    out["Dvc_interior_row"] = (Dvc[20, 17:23] * h).tolist()
    out["l_exact_to_3"] = [float(abs(l @ xc ** p - (1.0 if p == 0 else 0.0))) for p in range(5)]
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(check(), indent=0))
