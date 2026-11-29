"""#252 C4: on a GPU (small grid), the coarse densities give the CPU's result and add no host sync.

  (a) R10 (1000, 1), the interface in a cell's centre and 0.3 h off a face, N = 32, the three kinds, harmonic and min:
      the GPU's velocity at t = 0.07 against the CPU's: max |u_gpu - u_cpu| <= 2 S tol (as C3).
  (b) the calls to the host transfers (backend.to_float / to_numpy) made inside ``viscosity()`` over the run: the
      same for the mean, the harmonic mean and the minimum (the interface on a face, where the mean converges).

    python -m cases.r0_252_gpu        # docs/figures/r0_252_gpu.json
"""

from __future__ import annotations

import json
import os

import numpy as np


def count_syncs(mode):
    import basilisk_cupy.backend as be
    import basilisk_cupy.linear.multigrid as mg
    import basilisk_cupy.linear.viscosity as lv
    from basilisk_cupy.time import basilisk_centered as bcm
    from cases.r0_252 import layers

    calls = {"n": 0}
    inside = {"on": False}
    patched = []
    for mod in (be, mg, lv):
        for name in ("to_float", "to_numpy"):
            if hasattr(mod, name):
                orig = getattr(mod, name)

                def wrap(*a, _o=orig, **k):
                    if inside["on"]:
                        calls["n"] += 1
                    return _o(*a, **k)

                patched.append((mod, name, orig))
                setattr(mod, name, wrap)
    orig_v = bcm.viscosity

    def visc(*a, **k):
        inside["on"] = True
        try:
            return orig_v(*a, **k)
        finally:
            inside["on"] = False

    bcm.viscosity = visc
    try:
        r = layers(kind="poiseuille", drive="force", ratio=(1000.0, 1.0), position="face", n=32, mode=mode,
                   backend="cupy")
    finally:
        bcm.viscosity = orig_v
        for mod, name, orig in patched:
            setattr(mod, name, orig)
    return {"mode": mode, "syncs_in_viscosity": calls["n"], "cycles_total": r["cycles_total"], "steps": r["steps"]}


def main():
    from cases.r0_252 import KINDS, layers

    out = {"agreement": [], "syncs": []}
    for kind, drive in KINDS:
        for pos in ("centre", "0.3h"):
            for mode in ("harmonic", "min"):
                kw = dict(kind=kind, drive=drive, ratio=(1000.0, 1.0), position=pos, n=32, mode=mode)
                c, g = layers(**kw), layers(backend="cupy", **kw)
                d = float(np.abs(np.array(c["u"]) - np.array(g["u"])).max())
                bound = 2 * c["steps"] * c["tolerance"]
                rec = dict(kw, max_diff=d, bound=bound, ok=d <= bound, steps=(c["steps"], g["steps"]),
                           not_converged=(c["not_converged_steps"], g["not_converged_steps"]),
                           cycles=(c["cycles_total"], g["cycles_total"]))
                out["agreement"].append(rec)
                print(rec, flush=True)
    for mode in ("mean", "harmonic", "min"):
        out["syncs"].append(count_syncs(mode))
        print(out["syncs"][-1], flush=True)
    with open(os.path.join("docs", "figures", "r0_252_gpu.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
