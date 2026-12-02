"""#319 (the user's decision 19, item 2; F): a DIAGNOSIS of #452's path (i) slope 1.44 (N = 64 -> 128, K-A, the
time-second-order extrapolation R2' = R2(T/128, T/256, T/512)). Not a pass / fail of anything; the lines of #452 are
not changed. Readings fixed and pushed BEFORE the runs. The fields of #452 (kept in its job directory, sha256 in
docs/figures/mac_v3_k04b2.json) are reused for the comparisons; they are checked against those sha256 first.

  D1 rounding (record only): e(128) >= 1e3 x 1e-16 x max|u|  -> "丸めではない"; otherwise "丸めの程度"
  D2 the time floor (record only): max(shift, d/7) at N = 128 <= 0.1 e(128) -> "時間の床ではない（Δt の冪で並ぶ
     仮定の下で）"; otherwise "時間の床が効きうる"
  D3 the solver tolerance (3 new runs): path (i), N = 128, dt = T/128, T/256, T/512 with tol 1e-13 (#452: 1e-12);
     q = max|R2'(1e-13) - R2'(1e-12)|: q <= 0.01 e(128) -> "求解の許容ではない"; q >= 0.3 e(128) -> "求解の許容が効く";
     otherwise "どちらとも言えない"
  D4 the viscous part (6 new runs): path (i) with nu = 0 (the same code, Taylor-Green carried, no decay), N = 64, 128,
     dt = T/128, T/256, T/512; e0(N) = max|R2' - exact|; slope s0 = log2(e0(64) / e0(128)):
     s0 >= 2.5 -> "粘性なしでは道 (ii) と同じ型：道 (i) の 64 -> 128 の傾きを下げているのは粘性の項の側"
     s0 <= 1.8 -> "粘性に依らない：道 (i) の作り（粘性以外）の側"     otherwise "どちらとも言えない"
     (whether N = 128 is in the asymptotic range is NOT separated by this diagnosis: written as such)
Predictions (A's, weak): D1 丸めではない, D2 時間の床ではない (both from #452's numbers already seen), D3 求解の許容では
ない, D4 粘性の項の側.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np

T, U = 0.25, (0.5, 0.3)


def _job(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y011_run
    name, n, k, nu, tol, outdir = a
    p = os.path.join(outdir, "%s_n%d_k%d.npz" % (name, n, k))
    with default_ka():
        u, v = y011_run(T / 2 ** k, n=n, nu=nu, T=T, U=U, path="i", tol=tol)
    np.savez(p, u=u, v=v)
    print("run=%s n=%d k=%d" % (name, n, k), flush=True)
    return p


def _r2(F, ks):
    a, b, c = ks
    return [(8 * F[c][q] - 6 * F[b][q] + F[a][q]) / 3 for q in (0, 1)]


def _mx(a, b):
    return float(max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()))


def main(old_dir, outdir, out):
    from concurrent.futures import ProcessPoolExecutor
    from prototypes.mac_v3.y0 import _tg
    if os.path.exists(outdir) and os.listdir(outdir):
        raise SystemExit("the output directory must be new and empty")
    os.makedirs(outdir)
    with open("docs/figures/mac_v3_k04b2.json") as fh:
        rec = json.load(fh)
    old = {}
    for k in (7, 8, 9):
        z = np.load(os.path.join(old_dir, "i_n128_k%d.npz" % k))
        sha = hashlib.sha256(np.ascontiguousarray(np.concatenate([z["u"].ravel(), z["v"].ravel()])).tobytes()).hexdigest()
        if sha != rec["sha256"]["i_n128_k%d" % k]:
            raise SystemExit("#452's field i_n128_k%d does not match its sha256" % k)
        old[k] = (z["u"], z["v"])
    jobs = [("tol13", 128, k, 0.01, 1e-13, outdir) for k in (7, 8, 9)] + \
           [("nu0", n, k, 0.0, 1e-12, outdir) for n in (128, 64) for k in (7, 8, 9)]
    with ProcessPoolExecutor(9) as ex:
        list(ex.map(_job, jobs))
    ld = lambda name, n, k: tuple(np.load(os.path.join(outdir, "%s_n%d_k%d.npz" % (name, n, k)))[x] for x in "uv")  # noqa: E731
    res = {"diagnosis": True}
    e128 = rec["i"]["err"][2]
    umax = float(max(np.abs(old[9][0]).max(), np.abs(old[9][1]).max()))
    res["D1"] = {"e128": e128, "line": 1e3 * 1e-16 * umax,
                 "word": "丸めではない" if e128 >= 1e3 * 1e-16 * umax else "丸めの程度"}
    p128 = [p for p in rec["i"]["premise"] if p["n"] == 128][0]
    m = max(p128["shift"], p128["third_order_remainder_est"])
    res["D2"] = {"shift": p128["shift"], "d7": p128["third_order_remainder_est"], "e128": e128,
                 "word": "時間の床ではない（Δt の冪で並ぶ仮定の下で）" if m <= 0.1 * e128 else "時間の床が効きうる"}
    R_old = _r2(old, (7, 8, 9))
    R_new = _r2({k: ld("tol13", 128, k) for k in (7, 8, 9)}, (7, 8, 9))
    q = _mx(R_new, R_old)
    res["D3"] = {"q": q, "e128": e128, "ratio": q / e128,
                 "word": "求解の許容ではない" if q <= 0.01 * e128 else ("求解の許容が効く" if q >= 0.3 * e128 else "どちらとも言えない")}
    e0 = []
    for n in (64, 128):
        R = _r2({k: ld("nu0", n, k) for k in (7, 8, 9)}, (7, 8, 9))
        ue, ve = _tg(n, T, 0.0, U)
        e0.append(_mx(R, (ue, ve)))
    s0 = math.log2(e0[0] / e0[1])
    res["D4"] = {"e0": e0, "slope": s0, "path_ii_errors_452": rec["ii"]["err"][1:],
                 "word": ("粘性なしでは道 (ii) と同じ型：道 (i) の 64 -> 128 の傾きを下げているのは粘性の項の側" if s0 >= 2.5 else
                          "粘性に依らない：道 (i) の作り（粘性以外）の側" if s0 <= 1.8 else "どちらとも言えない"),
                 "note": "the asymptotic range of N = 128 is not separated by this diagnosis"}
    res["sha256_new"] = {f: hashlib.sha256(open(os.path.join(outdir, f), "rb").read()).hexdigest()
                         for f in sorted(os.listdir(outdir))}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print("stage=done", json.dumps({k: res[k]["word"] for k in ("D1", "D2", "D3", "D4")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
