"""監修：design/198 の 8 節の候補 (a2) の線形の模型を、設計の表より広い範囲で調べる（界面の位置、Δt N、密度比、全ての x モード）。
usage: OMP_NUM_THREADS=1 python -u audit/d198a2/sweep.py"""
import importlib.util
import os

import numpy as np

_p = os.path.join(os.path.dirname(__file__), "..", "..", "design", "checks", "198_linear_mode.py")
_s = importlib.util.spec_from_file_location("lm", _p)
lm = importlib.util.module_from_spec(_s)
_s.loader.exec_module(lm)

KINDS = (("current", {}), ("(a)", {"mass_faces": True}), ("(a2)", {"mass_faces": "one-sided"}))
FS = (0.0, 1e-6, 1e-3, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999, 1 - 1e-6)

for n in (32, 64):
    for ratio in (1000.0, 1e4):
        for mu in ((1.0, 1.0 / 55.0), (1e-2, 1e-2 / 55.0), (1.0, 1.0)):
            for dtn in (1.0, 0.5, 0.29, 0.1):
                row = []
                for name, kw in KINDS:
                    best = max((lm.radius(n, m, dtn, ratio=ratio, mu=mu, f_int=f, **kw), f, m)
                               for f in FS for m in range(1, n // 2 + 1))
                    row.append("%s %.3f (f %.3g, m %d)" % (name, best[0], best[1], best[2]))
                print("N %d ratio %-6g mu1 %-5g mu2/mu1 %-6.3g dtN %-5g : %s" % (n, ratio, mu[0], mu[1] / mu[0], dtn, " | ".join(row)),
                      flush=True)
