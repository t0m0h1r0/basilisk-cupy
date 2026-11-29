"""監修：D の読み「45° の離散の釣り合いの不安定は、修正の前から在る」の独立の確認。修正を入れないライブラリ（a1 = b1 = False）で、
t = 0 から丸めの水準で釣り合う 45° の配置があれば、そこから指数的に育つかを見る。N = 32。
  PYTHONPATH=. python audit/e2/preexisting.py probe | long"""
import json
import multiprocessing as mp
import os
import sys
import warnings


def run(a):
    off, kind, fix, t_end = a
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    from cases.r0_178_e2 import hydro

    samples = (0.01, 1.0) if t_end <= 1 else (0.01, 1.0, 5.0, 10.0, 15.0, 20.0)
    a1, b1 = (fix, fix) if isinstance(fix, bool) else fix
    r = hydro(45.0, off, n=32, t_end=t_end, a1=a1, b1=b1, kind=kind, samples=samples)
    return {"off": off, "kind": kind, "fixed": fix, "u": [(x["t"], x["cells"]) for x in r["history"]], "failed": r["failed"]}


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        J = [(o, "mean", False, 1.0) for o in (0.0, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.5 / 32, 0.25 / 32, 0.0137, 0.1)]
    else:
        J = [tuple(x) for x in json.loads(sys.argv[2])]
    with mp.get_context("spawn").Pool(8) as p:
        for r in p.imap_unordered(run, J):
            print(r["off"], r["kind"], {True: "A-1+B-1", False: "library"}.get(r["fixed"], "a1,b1=%s" % (r["fixed"],)) if isinstance(r["fixed"], bool) else "a1,b1=%s" % (r["fixed"],),
                  " ".join("t%g %.1e" % (t, v) for t, v in r["u"]), r["failed"] or "", flush=True)
