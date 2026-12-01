"""#319 / #449 (F, while the user's decision is pending): K0-4b read again with a time-SECOND-order extrapolation. A record:
not counted as evidence for adopting K-A. Fixed (lines, premise, words, predictions) and pushed BEFORE the runs.

Runs (new: PR #451's K0-4b kept only the error summaries, not the fields): K-A (carry = "KA"), Y0-11's configuration
(Taylor-Green carried by (0.5, 0.3); path (i) nu = 0.01, path (ii) nu = 0; T = 0.25; tolerance 1e-12), N = 32, 64,
128, dt = T/64, T/128, T/256, T/512 (k = 6, 7, 8, 9): 2 x 3 x 4 = 24 runs. The fields are kept (npz in the job directory)
and their sha256 recorded.

Quantities (per path and N; max over both components' faces)
  R2(a, b, c) = (8 u(c) - 6 u(b) + u(a)) / 3      (the time-second-order Richardson of dt, dt/2, dt/4: u = u* + B dt + C dt^2)
  R2' = R2(k = 7, 8, 9) (the finest; the value read);  R2 = R2(k = 6, 7, 8) (one coarser; C's reference on #451)
  error e(N) = max |R2' - exact|  (exact: the carried Taylor-Green's face averages at T, as Y0-11)
  premise: max |R2' - R2| <= 0.01 e(N)  at N = 64 and 128 (recorded at every N)
Line and words (per path)
  premise not met at 64 or 128 -> "確かめられない（前提）"
  the slope log2(e(64) / e(128)) >= 1.8 -> "通る"            otherwise -> "通らない"
  recorded too: the slope 32 -> 64; the slope >= 2.7 (design/180 2.2's one-dimensional third order) as a record only.
Predictions (A's, weak; informed by C's reference values on #451 with R2: path (ii) 2.96, 2.97; path (i) 2.71, 1.45)
  path (ii): 通る (slope near 3);  path (i): 確かめられない or 通らない (the viscous / shear part; C's 1.45).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np

T, U = 0.25, (0.5, 0.3)
NS, KS = (32, 64, 128), (6, 7, 8, 9)


def _job(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y011_run
    path, n, k, outdir = a
    p = os.path.join(outdir, "%s_n%d_k%d.npz" % (path, n, k))
    reused = os.path.exists(p)                           # C's minor: counted and recorded (expected 0: a new directory)
    if not reused:
        with default_ka():
            u, v = y011_run(T / 2 ** k, n=n, nu=0.01 if path == "i" else 0.0, T=T, U=U, path=path)
        np.savez(p + ".tmp.npz", u=u, v=v)
        os.replace(p + ".tmp.npz", p)
    print("run=%s n=%d k=%d reused=%s" % (path, n, k, reused), flush=True)
    return reused


def _load(outdir, path, n, k):
    z = np.load(os.path.join(outdir, "%s_n%d_k%d.npz" % (path, n, k)))
    return z["u"], z["v"]


def read(outdir):
    from prototypes.mac_v3.y0 import _tg
    out = {"sha256": {}}
    for path in ("i", "ii"):
        nu = 0.01 if path == "i" else 0.0
        errs, prem = [], []
        for n in NS:
            F = {k: _load(outdir, path, n, k) for k in KS}
            for k in KS:
                out["sha256"]["%s_n%d_k%d" % (path, n, k)] = hashlib.sha256(
                    np.ascontiguousarray(np.concatenate([F[k][0].ravel(), F[k][1].ravel()])).tobytes()).hexdigest()
            r2 = lambda a, b, c: [(8 * F[c][q] - 6 * F[b][q] + F[a][q]) / 3 for q in (0, 1)]  # noqa: E731
            Rf, Rc = r2(7, 8, 9), r2(6, 7, 8)
            ue, ve = _tg(n, T, nu, U)
            e = float(max(np.abs(Rf[0] - ue).max(), np.abs(Rf[1] - ve).max()))
            d = float(max(np.abs(Rf[0] - Rc[0]).max(), np.abs(Rf[1] - Rc[1]).max()))
            ec = float(max(np.abs(Rc[0] - ue).max(), np.abs(Rc[1] - ve).max()))
            errs.append(e)
            prem.append({"n": n, "shift": d, "ratio": d / e if e > 0 else float("inf"), "ok": bool(d <= 0.01 * e),
                         "error_R2_coarser": ec,
                         "third_order_remainder_est": d / 7.0})   # E's minor: R2' - u* ~ (R2 - R2') / 7 (a record)
        sl = [math.log2(errs[i] / errs[i + 1]) for i in range(2)]
        ok_p = all(p["ok"] for p in prem if p["n"] in (64, 128))
        word = "確かめられない（前提）" if not ok_p else ("通る" if sl[1] >= 1.8 else "通らない")
        out[path] = {"err": errs, "slopes": sl, "premise": prem, "word": word, "third_order_record": bool(sl[1] >= 2.7)}
    return out


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir = argv[1]
    if argv[0] == "run" and os.path.exists(outdir) and os.listdir(outdir):
        raise SystemExit("the output directory must be new and empty (C's minor on d7d6f06)")
    os.makedirs(outdir, exist_ok=True)
    if argv[0] == "run":
        jobs = [(p, n, k, outdir) for p in ("i", "ii") for n in NS for k in KS]
        jobs.sort(key=lambda a: -(a[1] ** 2) * 2 ** a[2])
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
            reused = sum(1 for r in ex.map(_job, jobs) if r)
        res = read(outdir)
        res["fields_reused"] = reused
        with open(argv[2], "w") as fh:
            json.dump(res, fh, ensure_ascii=False)
        print("stage=done", json.dumps({p: res[p]["word"] for p in ("i", "ii")}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
