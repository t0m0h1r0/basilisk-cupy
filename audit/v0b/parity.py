"""V0-2 の読み（CFL 1/64 との差の平均・最大）が、2 ステップ周期の状態のどちらを取るかで動く幅。N = 32、nu = 0.1、CFL 0.5、連成。
zero.py の "alt" の 2 つの状態と、docs/figures/r0t_v0_2.json の CFL 1/64 の状態を比べる。 PYTHONPATH=. python audit/v0b/parity.py"""
import json

import numpy as np

import audit.v0b.zero as z

if __name__ == "__main__":
    ref = [np.array(r["u"])[0] for r in json.load(open("docs/figures/r0t_v0_2.json"))
           if r.get("mode") == "coupled" and r.get("nu") == 0.1 and r.get("n") == 32 and abs(r["cfl"] - 1 / 64) < 1e-9][0]
    for mode in ("coupled", "current"):
        r = z.job(("alt", mode))
        for k, u in enumerate(r["u"]):
            d = np.abs(np.array(u)[0] - ref)
            print("%-8s state n-%d: mean %.3e max %.3e" % (mode, k, d.mean(), d.max()))
