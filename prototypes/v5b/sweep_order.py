"""#180 G2a (B, F 12-02 10:03; F allowed 16 runs over the cap): a DIAGNOSIS -- is the 2-D prototype's dt type a
direction-SPLITTING error? The single-phase T1, path (ii) (nu = 0; P1b = K-A bitwise there), V-5b's configuration
(prototypes/mac_v3/y0.y011_run, N = 64, 128, dt = T/64 / 2^k, k = 0..3, K-A), with the sweep order FIXED every step:
"xy" (x then y) or "yx" (y then x) -- the prototype alternates them every step (design/319 0.0's new row), which is
V-5b's T1 (ii) already: "Δt 型が残る" ((b), a = 2.51).
Quantity: design/checks/319_dt_coefficient.classify on (i) the AVERAGE of the two fixed-order fields (per N, k),
(ii) each fixed order alone; the floor: V-5b's T1 K-A path (ii) floor runs (tol 1e-13, k = 3) of the same N. Recorded:
the projection rho = <a_yx, a_xy> / |a_xy|^2 of the dt-coefficient fields (N = 128).
Word (the average; NOISE separate): (0) / (a) -> "平均で Δt 型が消える（分け方の誤差の型と合う）"; (b) / (c) -> "平均でも残る
（分け方の誤差の型ではない）"; NOISE on both grids -> "床より小さい（判定しない）"; otherwise the classify word.
Prediction (B's reading; A's weak): "平均で Δt 型が消える".
"""

from __future__ import annotations

import contextlib
import json
import os
import sys

import numpy as np

T = 0.25


@contextlib.contextmanager
def fixed_order(order):
    from prototypes.mac_v3 import grid3 as G3
    orig = G3.Transport3Box.step

    def step(self, *a, **k):
        self.order = 0 if order == "xy" else 1
        return orig(self, *a, **k)
    G3.Transport3Box.step = step
    try:
        yield
    finally:
        G3.Transport3Box.step = orig


def job(arg):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y011_run
    order, n, k = arg
    with default_ka(), fixed_order(order):
        u, v = y011_run(T / 64 / 2 ** k, n=n, nu=0.0, T=T, path="ii")
    print("run=%s n%d k%d" % arg, flush=True)
    return arg, np.concatenate([u.ravel(), v.ravel()])


def main(argv):
    import importlib.util
    from concurrent.futures import ProcessPoolExecutor
    floors_dir, out = argv[0], argv[1]
    spec = importlib.util.spec_from_file_location("dc", os.path.join("design", "checks", "319_dt_coefficient.py"))
    DC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(DC)
    jobs = [(o, n, k) for o in ("xy", "yx") for n in (64, 128) for k in range(4)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        F = dict(ex.map(job, sorted(jobs, key=lambda a: -(a[1] ** 2) * 2 ** a[2])))
    fl = {}
    for n in (64, 128):
        z = np.load(os.path.join(floors_dir, "T1_KA_ii_n%d_k3_tol1e-13.npz" % n))
        z3 = np.load(os.path.join(floors_dir, "T1_KA_ii_n%d_k3_tol1e-12.npz" % n))
        fl[n] = (np.concatenate([z["u"].ravel(), z["v"].ravel()]), np.concatenate([z3["u"].ravel(), z3["v"].ravel()]))
    res = {"diagnosis": True}

    def cls(S):
        floors = [DC.noise_floor(S[n][3], fl[n][0]) for n in (64, 128)]
        return DC.classify(S[64], S[128], T / 64, floors=floors, kind="max")
    for name, S in (("xy", {n: [F[("xy", n, k)] for k in range(4)] for n in (64, 128)}),
                    ("yx", {n: [F[("yx", n, k)] for k in range(4)] for n in (64, 128)}),
                    ("average", {n: [0.5 * (F[("xy", n, k)] + F[("yx", n, k)]) for k in range(4)] for n in (64, 128)})):
        c = cls(S)
        res[name] = {"word": c["word"], "s": c.get("s"), "a128": c["info"][1].get("a"), "coarse": c.get("coarse"),
                     "fine": c.get("fine")}
    A = {o: np.asarray(DC.grid_word([F[(o, 128, k)] for k in range(4)], T / 64, 0.0, None, "max")[1], float) for o in ("xy", "yx")}
    res["rho"] = float(A["yx"] @ A["xy"] / (A["xy"] @ A["xy"]))
    c = res["average"]
    w = c["word"]
    res["reading"] = ("平均で Δt 型が消える（分け方の誤差の型と合う）" if w.startswith("(0)") or w.startswith("(a)") else
                      "平均でも残る（分け方の誤差の型ではない）" if w.startswith("(b)") or w.startswith("(c)") else
                      "床より小さい（判定しない）" if c["coarse"] == "NOISE" and c["fine"] == "NOISE" else w)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: (v["word"] if isinstance(v, dict) else v) for k, v in res.items()},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
