"""#252 の診断（修正の提案ではない）：粗い格子の密度の作り方だけを変えて、1 サイクルの誤差の増幅を測る。
  PYTHONPATH=. OMP_NUM_THREADS=1 python audit/i252/coarse_rho.py
"""
import contextlib
import importlib.util
import io
import os
import warnings

import numpy as np

from basilisk_cupy import FaceField
from basilisk_cupy.linear import viscosity as V

warnings.filterwarnings("ignore")
_s = importlib.util.spec_from_file_location("it", os.path.join(os.path.dirname(__file__), "iteration.py"))
it = importlib.util.module_from_spec(_s)
_s.loader.exec_module(it)
p = it.p
ORIG = V.ViscosityProblem._coefficients


def blocks(a):
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).transpose(0, 2, 1, 3).reshape(a.shape[0] // 2, a.shape[1] // 2, 4)


MEANS = {"arithmetic (library)": None, "harmonic": lambda r: 4.0 / (1.0 / blocks(r)).sum(-1),
         "geometric": lambda r: np.exp(np.log(blocks(r)).mean(-1)), "minimum": lambda r: blocks(r).min(-1)}


def patched(mean):
    def coefficients(self, mu, rho):
        mus, rhos = ORIG(self, mu, rho)
        if mean is not None and hasattr(rho, "shape"):
            for lev in range(len(rhos) - 2, -1, -1):
                rhos[lev] = np.array(mean(rhos[lev + 1]), order="C")
        return mus, rhos

    return coefficients


if __name__ == "__main__":
    p.BC.viscosity = it.grab
    for name in ("base: viscosity ratio 1, centre", "viscosity ratio 55"):
        it.CAP.clear()
        V.ViscosityProblem._coefficients = ORIG
        with contextlib.redirect_stdout(io.StringIO()):
            p.run(steps=2, **p.CASES[name])
        u, mus, rho, dt, _ = it.CAP[1]
        mu = FaceField(u.grid, mus, "mu")
        r = rho[:, 6:11]
        print("%s: fine rho across the interface (rows 6..10) %s" % (name, " ".join("%.3g" % v for v in r[0])))
        for label, mean in MEANS.items():
            V.ViscosityProblem._coefficients = patched(mean)
            out = ["%d relax %.3g" % (nr, it.operator(u, mu, rho, dt, "v", nrelax=nr)[0]) for nr in (4, 20)]
            print("    coarse rho = %-22s one cycle: %s" % (label, " | ".join(out)), flush=True)
