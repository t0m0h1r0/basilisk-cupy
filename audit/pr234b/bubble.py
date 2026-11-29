"""監修：#234 の上昇気泡（場合 2、N = 32）で、現行と (a) の速度の最大を時間で追う（帯の差 0.40 が何か）。"""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")


def job(mod):
    warnings.filterwarnings("ignore")
    from cases import r0_198 as R
    from cases.r0_parts import bubble
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    rec = []
    orig = CenteredNS.step

    def step(self):
        orig(self)
        sp = np.hypot(np.asarray(self.u[0].interior), np.asarray(self.u[1].interior))
        rec.append((self.clock.t, float(sp.max()), float(np.median(sp))))

    with R.configured(mod):
        CenteredNS.step = step
        try:
            r = bubble(case=2, n=32, conf={"tolerance": 1e-6, "fixes": True, "project_start": True})
        finally:
            CenteredNS.step = orig
    return mod, np.array(rec), r["v_max"], r["yc_end"]


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(2) as pool:
        out = {m: (a, v, y) for m, a, v, y in pool.map(job, ["base", "a"])}
    for m, (a, v, y) in out.items():
        t, s = a[:, 0], a[:, 1]
        print("%-4s v_max %.4f yc %.4f | max over cells of |u|: whole run %.3f (t = %.2f); per 0.5 s: %s; steps above 0.7: %d of %d" % (
            m, v, y, s.max(), t[s.argmax()], " ".join("%.3f" % s[(t > a0) & (t <= a0 + 0.5)].max() for a0 in np.arange(0, 3, 0.5)),
            int((s > 0.7).sum()), len(s)))
