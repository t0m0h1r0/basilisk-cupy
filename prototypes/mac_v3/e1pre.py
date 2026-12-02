"""#319 / PR #465 (E's important 2): a DIAGNOSIS before V-5a is fixed -- whether E1's premise can be met with the
draft's k = 7..10. Not a pass / fail of anything; the result only decides the k range written in note 162.

Runs: K-A (carry "KA"), Y0-11's configuration, path (ii) (nu = 0), T = 0.25, U = (0.5, 0.3), tolerance as y011_run,
N = 64, 128, dt = T / 2^k, k = 7, 8, 9, 10: 8 runs. Quantities as prototypes.mac_v3.k04b2 (R2' = R2(8, 9, 10),
R2 = R2(7, 8, 9); e(N) = max |R2' - exact|; shift = max |R2' - R2|) and the draft's second premise: the slope
log2(e(64)/e(128)) with R2' and with R2, their difference.
Words (per N; fixed before the run)
  shift <= 0.01 e(N)                -> "前提を満たす"; otherwise -> "前提を満たさない"
  the slopes' difference <= 0.1     -> "傾きは Δt の半分で変わらない"; otherwise -> "変わる"
  a run not DONE (an exception)     -> "確かめられない"
Prediction (A's, weak; d proportional to dt^3 assumed): N = 128 ratio about 0.0076 (#452's 0.0609 / 8), N = 64 about
0.00095 -> both "前提を満たす"; the slopes' difference: no prediction.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

T, U, NS, KS = 0.25, (0.5, 0.3), (64, 128), (7, 8, 9, 10)


def _job(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y011_run
    n, k = a
    try:
        with default_ka():
            u, v = y011_run(T / 2 ** k, n=n, nu=0.0, T=T, U=U, path="ii")
        print("run n=%d k=%d" % (n, k), flush=True)
        return (n, k), (u, v)
    except Exception as exc:                                  # noqa: BLE001 -- recorded
        return (n, k), repr(exc)[:300]


def main(out):
    from concurrent.futures import ProcessPoolExecutor
    from prototypes.mac_v3.y0 import _tg
    with ProcessPoolExecutor(8) as ex:
        F = dict(ex.map(_job, [(n, k) for n in NS for k in KS]))
    bad = {"%d_%d" % key: v for key, v in F.items() if isinstance(v, str)}
    res = {"diagnosis": True, "failed": bad}
    if bad:
        res["word"] = "確かめられない"
    else:
        e, ec = {}, {}
        for n in NS:
            G = {k: F[(n, k)] for k in KS}
            r2 = lambda a, b, c: [(8 * G[c][q] - 6 * G[b][q] + G[a][q]) / 3 for q in (0, 1)]  # noqa: E731
            Rf, Rc = r2(8, 9, 10), r2(7, 8, 9)
            ue, ve = _tg(n, T, 0.0, U)
            e[n] = float(max(np.abs(Rf[0] - ue).max(), np.abs(Rf[1] - ve).max()))
            ec[n] = float(max(np.abs(Rc[0] - ue).max(), np.abs(Rc[1] - ve).max()))
            d = float(max(np.abs(Rf[0] - Rc[0]).max(), np.abs(Rf[1] - Rc[1]).max()))
            res["n%d" % n] = {"e": e[n], "e_coarser": ec[n], "shift": d, "ratio": d / e[n],
                              "word": "前提を満たす" if d <= 0.01 * e[n] else "前提を満たさない",
                              "plain_errors": {k: float(max(np.abs(G[k][0] - ue).max(), np.abs(G[k][1] - ve).max()))
                                               for k in KS}}
        s, sc = math.log2(e[64] / e[128]), math.log2(ec[64] / ec[128])
        res["slopes"] = {"R2prime": s, "R2": sc, "difference": abs(s - sc),
                         "word": "傾きは Δt の半分で変わらない" if abs(s - sc) <= 0.1 else "変わる"}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print("stage=done", json.dumps({k: (v.get("word") if isinstance(v, dict) else v) for k, v in res.items()},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
