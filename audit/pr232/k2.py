"""監修 #232：K2（源の項なし）で跳びの経路が消えたと言えるかを、絶対量で確かめる。
同じ時刻 t = 0.25 の「事象あり − 事象なし」の速度の差と、1 ステップおきの振れ（絶対量）。
usage: PYTHONPATH=. python audit/pr232/k2.py"""
import sys, warnings
import numpy as np
sys.path.insert(0, "audit/pr232")
import multiprocessing as mp
import k1
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    J = [(nm, g) for nm in ("d1", "d1-nosrc", "c") for g in (None, 1e-3, 1e-7)]
    with mp.get_context("spawn").Pool(9, maxtasksperchild=1) as pool:
        out = {a: (m, np.array(l), u) for a, m, l, u in pool.map(k1.job, J, chunksize=1)}
    for nm in ("d1", "d1-nosrc", "c"):
        m0, l0, u0 = out[(nm, None)]
        for g in (None, 1e-3, 1e-7):
            m, l, u = out[(nm, g)]
            l2 = l[l[:, 2] > 0.5 * 3.5e-3]
            t, e = l2[:, 1], l2[:, 4]                                      # rms error
            zig = np.r_[0.0, np.abs(e[1:-1] - 0.5 * (e[:-2] + e[2:])), 0.0]    # absolute half zig-zag
            z = lambda s: zig[np.argmin(np.abs(t - s))]
            du = np.hypot(*(u - u0))
            print("%-8s gap %-6s err_max %.5e (jump %+.2e) | |u - u(no event)| at t=0.25: max %.2e rms %.2e | zig-zag (rms err, abs) at t=0.095/0.108/0.16/0.24: %.1e %.1e %.1e %.1e"
                  % (nm, g, m, m - m0, du.max(), np.sqrt((du ** 2).mean()), z(0.095), z(0.108), z(0.16), z(0.24)))
