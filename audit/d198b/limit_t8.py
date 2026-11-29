"""監修：G1 の読み（t = 8、後半の最大 <= 3 x 前半の最大）が、現行の補間 + Pi = 0.3 の崩れを見つけるか。時系列も出す。
  PYTHONPATH=<main> python limit_t8.py"""
import json
import multiprocessing as mp
import os


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings

    import numpy as np

    warnings.filterwarnings("ignore")
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0_198 import poiseuille

    hist = []
    orig = CenteredNS.step

    def step(self, *x, **k):
        orig(self, *x, **k)
        u, v = np.asarray(self.u[0].interior), np.asarray(self.u[1].interior)
        hist.append((float(self.clock.t), max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))))

    CenteredNS.step = step
    mod, dtn = a
    r = poiseuille(mod=mod, ratio=1000.0, dtn=dtn, offset=0.0, seed=1e-12, t_end=8.0, n=32)
    at = {t: max((d for s, d in hist if t - 1 < s <= t), default=0.0) for t in range(1, 9)}
    return {"mod": mod, "dtn": dtn, "blew": r["blew"], "first_half": r["xdev_first"], "second_half": r["xdev_second"],
            "G1_reads_grows": r["grows"], "max_per_unit_time": {k: float("%.3g" % v) for k, v in at.items()},
            "error_max_at_end": r["error_max"], "f_change": r["f_change"]}


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(2) as p:
        for r in p.imap_unordered(job, [("base", 0.098), ("a", 0.098)]):
            print(json.dumps(r), flush=True)
