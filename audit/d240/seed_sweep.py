"""監修：design/240 の模型の結論（硬い場合も 2 次、硬い極限の半径 < 1）が、1 つの乱数の種（3）に依らないか。
模型は design/checks/214_viscous_time.model(seed=s)、スキームは design/checks/240_stage_stokes そのまま。
usage: OMP_NUM_THREADS=1 python -u audit/d240/seed_sweep.py"""
import importlib.util
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")
_p = os.path.join(os.path.dirname(__file__), "..", "..", "design", "checks", "240_stage_stokes.py")
_s = importlib.util.spec_from_file_location("v240", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

STEPS = (40, 80, 160, 320, 640, 1280)


def errors(M, sc, name, u0, ref):
    out = []
    for n in STEPS:
        u = m.run(M, sc, name, None, u0, 1.0, n)[0]
        e = np.abs(u - ref).max()
        out.append(e if np.isfinite(e) else np.nan)
    return out


if __name__ == "__main__":
    for sc in (2.0, 0.02):
        print("scale of V = %g: ratio e(N)/e(2N) for steps 40->80 ... 640->1280" % sc)
        for seed in range(12):
            M = m.v214.model(seed=seed)
            u0 = M["P"] @ np.random.default_rng(1).standard_normal(M["n"])
            try:
                ref = m.v214.reference(M, u0, 1.0, sc)
            except Exception as exc:  # noqa: BLE001
                print("  seed %2d: reference failed" % seed)
                continue
            if not np.isfinite(ref).all() or np.abs(ref).max() > 1e3:
                print("  seed %2d: the reference itself blows up, skipped" % seed)
                continue
            lam = np.abs(np.linalg.eigvals(M["V"] * sc)).max()
            line = "  seed %2d |lambda| %-7.3g" % (seed, lam)
            for name in ("S1", "c"):
                e = errors(M, sc, name, u0, ref)
                line += "  %s: %s (e320 %.1e)" % (name, " ".join("%.2f" % (a / b) for a, b in zip(e[:-1], e[1:])), e[3])
            print(line, flush=True)
    print("stiff limit: spectral radius of the S1 step at |lambda| dt ~ 1.6e4 (scale 1e3), and the largest over scales")
    for seed in range(12):
        M = m.v214.model(seed=seed)
        M0 = dict(M, T=np.zeros_like(M["T"]), F=lambda t: 0.0)
        n = M["n"]
        radii = []
        for sc in (0.1, 1.0, 10.0, 100.0, 1000.0):
            step = m.make_step(M0, sc, "S1")
            A = np.array([step(M["P"] @ e, 0.0, 0.01, np.zeros(n))[0] for e in np.eye(n)]).T
            radii.append(np.abs(np.linalg.eigvals(A)).max())
        print("  seed %2d: radius at scales 0.1 .. 1000: %s" % (seed, " ".join("%.3f" % r for r in radii)))
