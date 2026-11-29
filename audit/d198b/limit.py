"""監修：design/198 の 8.8 節の予測「現行の補間 + 時間刻みの制限（Pi <= 0.3）でも増幅する」をソルバーで確かめる。
cases.r0_198.poiseuille（A のフック。F = 1、μ = (1, 1/55)、面の上、種 1e-12、N = 32）、t = 2。
  PYTHONPATH=<main> python limit.py"""
import json
import multiprocessing as mp
import os


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings

    warnings.filterwarnings("ignore")
    from cases.r0_198 import poiseuille

    mod, dtn = a
    r = poiseuille(mod=mod, ratio=1000.0, dtn=dtn, offset=0.0, seed=1e-12, t_end=2.0, n=32)
    return {k: r[k] for k in ("mod", "dtn", "t", "steps", "blew", "xdev_first", "xdev_second", "uy_max")}


if __name__ == "__main__":
    J = [("base", 0.098), ("a", 0.098), ("base", 0.03)]
    with mp.get_context("spawn").Pool(3) as p:
        for r in p.imap_unordered(job, J):
            print(json.dumps(r), flush=True)
