"""#319 / #180 (the user's instruction 20, F: V-5b's small model, a DIAGNOSIS): the time order, inside S1 (design/240 3.2),
of the carried-value forms that design/319 17.2c and design/180_r2_second_order_transport.md already have, on a
one-dimensional periodic linear model with a "G" term (note 161's T3 needs one; the existing 1-D models have none):

    u_t + (c u)_x = nu u_xx,  c = 0.5 (constant),  exact: u = sin(2 pi (x - c t)) exp(-4 pi^2 nu t)  (cell averages)
S1 (one step): P  U^h = u + (dt/2) [-A(u) + G(U^h)]  (backward Euler, G = nu D2, solved exactly);
               T  u* = u_base - dt * flux difference of the carried value (face values from the form below);
                  a = (u* - u_base) / dt;
               C1 U1 = u + g dt a + g dt G(U1);  C2 U2 = u + (1 - g) dt k1 + g dt a + g dt G(U2)  (SDIRK2, g = 1 - 1/sqrt 2).
Forms (the carried face value at x_{k+1/2}, c > 0, G = the donor k, U = k - 1, D = k + 1, C = c dt / h)
  donor   u_base = u, face = u_G                                (the current prototype; one sweep in 1-D)
  KA      u_base = u, face = u_G + (1 - C)/6 [(2 - C) a + (1 + C) b]      (design/180 2.2; single phase: K-B = K-A)
  C2      u_base = u, face = U^h_G (the donor of U^h)            (17.2c's C2; single phase: C1 = C2, 17.2c (1) 3.)
  V1KA    u_base = u + (dt/2) G_h, face = K-A's on u_base        (note 161's DIAGNOSTIC variant, not a candidate)
  V1donor u_base = u + (dt/2) G_h, face = u_base's donor          (the same, donor)
          G_h = (U^h - u - (dt/2)(-A(u))) / (dt/2)   (the predictor's non-advective increment, as note 161)
Runs: N = 128, T = 0.5, dt = T/16 .. T/256 (5 values), nu = 0 and 0.01.
SECOND RUN (fixed after the first run's result, before the second run): the first run's coarse dt had the Courant
numbers C = 2 and 1 (K-A's face formula assumes C <= 1; at C = 1 the 1-D uniform advection is an exact shift and the
differences vanish): its nu = 0 rows for K-A and C2 read "どちらとも言えない" (kept as they are). The second run uses
dt = T/64 .. T/1024 (C = 0.5 .. 0.03125), the same words, lines and predictions; mode "fine".
Reading (fixed before the runs; per form and nu): r_k = |u(dt_k) - u(dt_{k+1})|_max / |u(dt_{k+1}) - u(dt_{k+2})|_max
  (3 ratios); all three in [3.3, 4.7] -> "2 次"; all three in [1.7, 2.3] -> "1 次"; otherwise "どちらとも言えない".
  Recorded too: the error against the exact cell averages at dt = T/256.
Predictions (A's, from note 161's table; weak):
  nu = 0:    donor 1 次 (T1); KA 2 次 (no G: T3 absent, 1-D: no T2); C2 2 次; V1KA 2 次; V1donor 1 次
  nu = 0.01: donor 1 次; KA 1 次 (T3); C2 2 次; V1KA 2 次; V1donor 1 次 (T1)
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

GAM = 1.0 - 1.0 / math.sqrt(2.0)
FORMS = ("donor", "KA", "C2", "V1KA", "V1donor")


def _avg(n, t, c, nu):
    h = 1.0 / n
    x = np.arange(n) * h
    k = 2 * np.pi
    return (np.cos(k * (x - c * t)) - np.cos(k * (x + h - c * t))) / (k * h) * math.exp(-k * k * nu * t)


def _D2(n, nu):
    h = 1.0 / n
    L = (np.roll(np.eye(n), 1, 0) - 2 * np.eye(n) + np.roll(np.eye(n), -1, 0)) / (h * h)
    return nu * L


def _face(q, form, C):
    """The carried value on the right face of every cell (c > 0)."""
    if form in ("donor", "C2", "V1donor"):
        return q.copy()
    a, b = np.roll(q, -1) - q, q - np.roll(q, 1)
    return q + (1 - C) / 6 * ((2 - C) * a + (1 + C) * b)


def _A(q, c, h):
    """The advective rate with the donor face (the predictor's A, as the current prototype's donor rate)."""
    return c * (q - np.roll(q, 1)) / h


def step(u, dt, n, c, nu, form):
    h = 1.0 / n
    G = _D2(n, nu)
    I = np.eye(n)
    C = c * dt / h
    A_P = -_A(u, c, h) if form in ("donor", "C2", "V1donor") else \
        -c * (_face(u, "KA", 0.0) - np.roll(_face(u, "KA", 0.0), 1)) / h            # the predictor's rate (C = 0)
    Uh = np.linalg.solve(I - 0.5 * dt * G, u + 0.5 * dt * A_P)
    if form in ("V1KA", "V1donor"):
        Gh = (Uh - u - 0.5 * dt * A_P) / (0.5 * dt)
        base = u + 0.5 * dt * Gh
    else:
        base = u
    if form == "C2":
        face = Uh.copy()                                   # the donor of U^h
    else:
        face = _face(base, "KA" if form in ("KA", "V1KA") else "donor", C)
    us = base - C * (face - np.roll(face, 1))
    a = (us - base) / dt
    gd = GAM * dt
    U1 = np.linalg.solve(I - gd * G, u + gd * a)
    k1 = (U1 - u) / gd
    U2 = np.linalg.solve(I - gd * G, u + (1 - GAM) * dt * k1 + gd * a)
    return U2


def run(form, nu, n=128, T=0.5, c=0.5, ks=(4, 5, 6, 7, 8)):
    fields = []
    for k in ks:
        dt = T / 2 ** k
        u = _avg(n, 0.0, c, nu)
        for s in range(2 ** k):
            u = step(u, dt, n, c, nu, form)
        fields.append(u)
    d = [float(np.abs(fields[i] - fields[i + 1]).max()) for i in range(len(fields) - 1)]
    r = [d[i] / d[i + 1] for i in range(len(d) - 1)]
    err = float(np.abs(fields[-1] - _avg(n, T, c, nu)).max())
    if all(3.3 <= x <= 4.7 for x in r):
        w = "2 次"
    elif all(1.7 <= x <= 2.3 for x in r):
        w = "1 次"
    else:
        w = "どちらとも言えない"
    return {"form": form, "nu": nu, "differences": d, "r": r, "word": w, "error_T256": err}


PRED = {(0.0, "donor"): "1 次", (0.0, "KA"): "2 次", (0.0, "C2"): "2 次", (0.0, "V1KA"): "2 次", (0.0, "V1donor"): "1 次",
        (0.01, "donor"): "1 次", (0.01, "KA"): "1 次", (0.01, "C2"): "2 次", (0.01, "V1KA"): "2 次",
        (0.01, "V1donor"): "1 次"}


def main(out, mode="first"):
    ks = (4, 5, 6, 7, 8) if mode == "first" else (6, 7, 8, 9, 10)
    res = {"diagnosis": True, "mode": mode, "ks": list(ks), "rows": []}
    for nu in (0.0, 0.01):
        for f in FORMS:
            r = run(f, nu, ks=ks)
            r["prediction"] = PRED[(nu, f)]
            r["hit"] = r["word"] == r["prediction"]
            res["rows"].append(r)
            print("nu=%g %-8s r=%s word=%s pred=%s err=%.2e" % (nu, f, ["%.2f" % x for x in r["r"]], r["word"],
                                                               r["prediction"], r["error_T256"]), flush=True)
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
