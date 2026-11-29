"""#252: 受け入れの条件の外の、より厳しい組で、最小値（と算術平均）の粘性の求解が収束するか（t = 0.03 まで）。
  PYTHONPATH=. python audit/p274/stress.py"""
import multiprocessing as mp
import os
import warnings


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    import cases.r0_252 as R

    ratio, pos, n, mode = a
    try:
        r = R.layers(ratio=ratio, position=pos, n=n, mode=mode, t_end=0.03)
    except Exception as e:  # noqa: BLE001
        return "%s %s N%d %-4s error %r" % (ratio, pos, n, mode, e)
    return "ratio %-16s %-6s N%-3d %-4s steps %2d cycles_max %3s not_converged %2d diverged_at %s resa_max %.1e" % (
        ratio, pos, n, mode, r["steps"], r["cycles_max"], len(r["not_converged_steps"]), r["diverged_at"], r["resa_max"])


if __name__ == "__main__":
    J = [(ra, p, n, m) for ra in ((1e4, 1.0), (1000.0, 0.1), (1e4, 100.0), (1000.0, 1000.0)) for p in ("centre", "0.3h")
         for n in (16, 64) for m in ("min", "mean")]
    with mp.get_context("spawn").Pool(8) as pool:
        for line in pool.imap(job, J):
            print(line, flush=True)
