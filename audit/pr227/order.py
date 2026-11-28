"""監修：E-1 の mix ν = 0.05 を、A の使っていない CFL 0.4 で。"""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
warnings.filterwarnings("ignore")


def job(a):
    from cases.r0_time179 import t3_run
    r = t3_run(*a)
    return a, [(e["t"], e["max"]) for e in r["errors"]], r.get("failed")


if __name__ == "__main__":
    J = [("v2i", n, 0.4, "mix", 0.05) for n in (64, 128, 256)]
    with mp.get_context("spawn").Pool(3, maxtasksperchild=1) as pool:
        res = {}
        for a, e, f in pool.imap_unordered(job, J[::-1]):
            res[a[1]] = e
            print(a, f, " ".join("t=%g %.3e" % x for x in e), flush=True)
    print("ratios 64->128, 128->256:", [round(a[1] / b[1], 2) for a, b in zip(res[64], res[128])],
          [round(a[1] / b[1], 2) for a, b in zip(res[128], res[256])])
