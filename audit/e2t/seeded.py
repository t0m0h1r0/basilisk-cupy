"""監修 PR #265：擾乱つきの P0（修正の前 − φ0）で、φ0 の定義されないセルが界面に加わるか（引かれない φ が力になる）。
cases.r0_178_t の配置（45°、N = 32、mean、角から 0.44 セル）に、初期のセルの速度へ ε × 乱数を足す。
  PYTHONPATH=. python audit/e2t/seeded.py"""
import json
import multiprocessing as mp
import os


def job(a):
    form, eps, t_end = a
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings

    import numpy as np

    warnings.filterwarnings("ignore")
    from basilisk_cupy.interface.heights import NODATA
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_178_t as T

    orig_start = CenteredNS.start

    def start(self, *x, **k):
        rng = np.random.default_rng(0)
        for c in self.u:
            c.interior = c.interior + eps * (2 * rng.random(c.interior.shape) - 1)
        return orig_start(self, *x, **k)

    CenteredNS.start = start
    stats = {"new_cells_max": 0, "new_phi_max": 0.0, "first_new_t": None}
    from basilisk_cupy.interface import two_phase

    orig_add = two_phase.TwoPhase.add_reduced_gravity
    with T.potentials(form, {}):
        add = two_phase.TwoPhase.add_reduced_gravity

        def add_and_watch(self, *x, **k):
            add(self, *x, **k)
            pot = self.potentials[-1]
            state = {"first": None}

            def watched(tp):
                out = np.asarray(pot(tp))
                defined = out < NODATA / 2
                if state["first"] is None:
                    state["first"] = defined.copy()
                new = defined & ~state["first"]
                if new.any():
                    stats["new_cells_max"] = max(stats["new_cells_max"], int(new.sum()))
                    stats["new_phi_max"] = max(stats["new_phi_max"], float(np.abs(out[new]).max()))
                    if stats["first_new_t"] is None:
                        stats["first_new_t"] = float(tp.ns.clock.t)
                return tp.f.grid.xp.asarray(out)

            self.potentials[-1] = watched

        two_phase.TwoPhase.add_reduced_gravity = add_and_watch
        import importlib

        from cases.r0_178_e2 import plane_fraction
        from cases.r0p2_pressure_momentum import hydrostatic

        fr = importlib.import_module("basilisk_cupy.interface.fractions")
        fr.fraction = lambda grid, phi, **k: grid.xp.asarray(plane_fraction(grid, 45.0, 0.0137))
        samples = tuple(float(x) for x in (0.1, 1, 2, 3, 4, 5, 6, 8, 10) if x <= t_end)
        out = hydrostatic("mean", 45.0, "reduced", 32, t_end=t_end, offset=0.0137, samples=samples)
    two_phase.TwoPhase.add_reduced_gravity = orig_add
    return {"form": form, "eps": eps, "u": {x["t"]: float("%.3g" % x["cells"]) for x in out["history"]},
            "failed": out["failed"], **stats}


if __name__ == "__main__":
    J = [(f, e, 6.0) for f in ("library+sub", "a1b1") for e in (1e-14, 1e-12, 1e-10)]
    with mp.get_context("spawn").Pool(6) as p:
        for r in p.imap_unordered(job, J):
            print(json.dumps(r), flush=True)
