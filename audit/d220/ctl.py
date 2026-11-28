"""監修：M2 の対照。V = 0、帯を 0.3 セルずらす（界面はセルの中）。途中経過を書き出す。"""
import sys, math, warnings
import numpy as np
warnings.filterwarnings("ignore")
import basilisk_cupy.time.basilisk_centered as bcm
sys.path.insert(0, "audit/d220")
import m

orig = bcm.CenteredNS.step
hist = {"n": 0}


def step(self):
    orig(self)
    hist["n"] += 1
    if hist["n"] % 50 == 0:
        u, v = np.asarray(self.u[0].interior), np.asarray(self.u[1].interior)
        dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v - v.mean(0)).max()))
        print("step %d t %.3f xdev %.2e umax %.2f mg %d %d" % (self.clock.i, self.clock.t, dev, np.abs(u).max(),
                                                               self.mgp.i, self.mgu.i), flush=True)


bcm.CenteredNS.step = step
r = m.m2(dict(V=0.0, amp=1e-9, shift=0.3, t_end=3.0))
h = np.array(r["hist"])
print("done blew", r["blew"], "f5-8 at t=0.5,1,2,3:", " ".join("%.1e" % h[h[:, 1] <= t + 1e-9][-1, 3] for t in (0.5, 1, 2, 3)))
