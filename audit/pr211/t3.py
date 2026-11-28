"""監修：T3 の非粘性の 2 次を、A の使っていない CFL（0.4・0.2）で確かめる。参考に CFL 0.5 の JSON の再現 1 点と、粘性ありの利得。
usage: PYTHONPATH=. python audit/pr211/t3.py"""
import os, sys, json, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
warnings.filterwarnings("ignore")


def job(a):
    from cases.r0_time179 import t3_run
    name, n, cfl, flow, nu = a
    r = t3_run(name, n, cfl, flow, nu)
    return a, [(e["t"], e["max"], e["rms"]) for e in r["errors"]], r.get("failed")


if __name__ == "__main__":
    J = [("d1", 256, 0.4, f, 0.0) for f in ("tg", "mix")]
    pass
    res = {}
    with mp.get_context("spawn").Pool(8, maxtasksperchild=1) as pool:
        for a, e, failed in pool.imap_unordered(job, sorted(J, key=lambda a: -a[1] ** 3 / a[2]), chunksize=1):
            res[a] = e
            print(a, failed, " ".join("t=%g %.3e/%.3e" % x for x in e), flush=True)
    for f in ("tg", "mix"):
        for c in (0.4, 0.2):
            k = lambda n: res[("d1", n, c, f, 0.0)]
            print("%s CFL %.1f ratio 64->128 / 128->256 (max, t=.125,.25,.5):" % (f, c),
                  [round(a[1] / b[1], 2) for a, b in zip(k(64), k(128))], [round(a[1] / b[1], 2) for a, b in zip(k(128), k(256))])
    R = {tuple(r["args"]): r for r in json.load(open("docs/figures/r0_time179_t3.json"))}
    print("json d1 tg 128 CFL .5 :", [e["max"] for e in R[("d1", 128, 0.5, "tg", 0.0)]["errors"]])
    print("max error t=0.5, N=256, c / d1 (gain):")
    for f in ("tg", "asym", "mix"):
        for nu in (0.0, 0.01, 0.05):
            c, d = (R[(s, 256, 0.5, f, nu)]["errors"][-1]["max"] for s in ("c", "d1"))
            print("   %-4s nu %-4g %.2e / %.2e  (%.1f)" % (f, nu, c, d, c / d))
