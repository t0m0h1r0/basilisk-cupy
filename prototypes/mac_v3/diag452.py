"""#319 (the user's decision 19, item 2; F): a DIAGNOSIS of #452's path (i) slope 1.44 (N = 64 -> 128, K-A, the
time-second-order extrapolation R2' = R2(T/128, T/256, T/512)). Not a pass / fail of anything; the lines of #452 are
not changed. Readings fixed and pushed BEFORE the runs. The fields of #452 (kept in its job directory, sha256 in
docs/figures/mac_v3_k04b2.json) are reused for the comparisons; they are checked against those sha256 first.

  D1 rounding (record only): e(128) >= 1e3 x 1e-16 x max|u|  -> "丸めではない"; otherwise "丸めの程度"
  D2 the time floor (record only): max(shift, d/7) at N = 128 <= 0.1 e(128) -> "時間の床ではない（Δt の冪で並ぶ
     仮定の下で）"; otherwise "時間の床が効きうる"
  D3 the solver tolerance (6 new runs; C's important 1 on 7cff3e6): path (i), N = 128, dt = T/128, T/256, T/512 with
     tol 1e-13 (tighter) and 1e-11 (looser; #452: 1e-12); every run's unconverged solves counted (the multigrid's
     "not reached" warnings). q = max|R2'(1e-13) - R2'(1e-12)|, q' = max|R2'(1e-11) - R2'(1e-12)|.
     The 1e-13 side: unconverged > 0 -> "許容を厳しくできなかった：1e-13 の側は読まない"; else q <= 0.01 e(128) ->
     "求解の許容ではない（厳しくする向き）"; q >= 0.3 e(128) -> "求解の許容が効く"; otherwise "どちらとも言えない".
     The 1e-11 side: q' <= 0.01 e(128) -> "10 倍緩めても変わらない（許容に鈍い）"; q' >= 0.3 e(128) -> "求解の許容が効く";
     otherwise "どちらとも言えない".
  D4 the viscous part (8 new runs): path (i) with nu = 0 (the same code, Taylor-Green carried, no decay), N = 64, 128,
     dt = T/64 .. T/512; e0(N) = max|R2' - exact|; slope s0 = log2(e0(64) / e0(128)); premise (C's minor 1, E's minor):
     shift0(N) = max|R2' - R2(T/64, T/128, T/256)| and shift0 / 7 recorded. Premise A: shift0 <= 0.01 e0 at both N;
     premise B (C's minor on 8101f9b, fixed before the runs): shift0 / 7 <= 0.01 e0 at both N (under the assumption that
     the errors are ordered by powers of dt). A met -> the words below; only B met -> the same words + "（d/7 の仮定の
     下で）"; neither -> "前提を満たさない：記録". The words:
     s0 >= 2.5 -> "道 (i) の中で粘性を 0 にすると、傾きが回復する（粘性の項の側）"
     s0 <= 1.8 -> "道 (i) の中で粘性を 0 にしても、傾きは回復しない（粘性以外の側）"     otherwise "どちらとも言えない"
     (whether N = 128 is in the asymptotic range is NOT separated by this diagnosis: written as such)
  D2's assumption (C's minor 2): d/7 is the remainder of a dt^3 term (the errors ordered by powers of dt).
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
    import warnings
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.y0 import y011_run
    name, n, k, nu, tol, outdir = a
    p = os.path.join(outdir, "%s_n%d_k%d.npz" % (name, n, k))
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        with default_ka():
            u, v = y011_run(T / 2 ** k, n=n, nu=nu, T=T, U=U, path="i", tol=tol)
    unconv = sum(1 for w in ws if "not reached" in str(w.message))
    np.savez(p, u=u, v=v)
    print("run=%s n=%d k=%d unconverged=%d" % (name, n, k, unconv), flush=True)
    return (name, n, k), unconv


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
           [("tol11", 128, k, 0.01, 1e-11, outdir) for k in (7, 8, 9)] + \
           [("nu0", n, k, 0.0, 1e-12, outdir) for n in (128, 64) for k in (6, 7, 8, 9)]
    with ProcessPoolExecutor(10) as ex:
        unconv = dict(ex.map(_job, jobs))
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
    R13 = _r2({k: ld("tol13", 128, k) for k in (7, 8, 9)}, (7, 8, 9))
    R11 = _r2({k: ld("tol11", 128, k) for k in (7, 8, 9)}, (7, 8, 9))
    q, q1 = _mx(R13, R_old), _mx(R11, R_old)
    u13 = sum(unconv[("tol13", 128, k)] for k in (7, 8, 9))
    u11 = sum(unconv[("tol11", 128, k)] for k in (7, 8, 9))
    w13 = ("許容を厳しくできなかった：1e-13 の側は読まない" if u13 > 0 else
           "求解の許容ではない（厳しくする向き）" if q <= 0.01 * e128 else
           "求解の許容が効く" if q >= 0.3 * e128 else "どちらとも言えない")
    w11 = ("10 倍緩めても変わらない（許容に鈍い）" if q1 <= 0.01 * e128 else
           "求解の許容が効く" if q1 >= 0.3 * e128 else "どちらとも言えない")
    res["D3"] = {"q_1e-13": q, "q_1e-11": q1, "e128": e128, "unconverged_1e-13": u13, "unconverged_1e-11": u11,
                 "word_1e-13": w13, "word_1e-11": w11, "word": w13 + " / " + w11}
    e0, prem = [], []
    for n in (64, 128):
        F = {k: ld("nu0", n, k) for k in (6, 7, 8, 9)}
        R, Rc = _r2(F, (7, 8, 9)), _r2(F, (6, 7, 8))
        ue, ve = _tg(n, T, 0.0, U)
        e = _mx(R, (ue, ve))
        d = _mx(R, Rc)
        e0.append(e)
        prem.append({"n": n, "shift": d, "d7": d / 7.0, "ratio": d / e if e > 0 else float("inf"), "ok": bool(d <= 0.01 * e)})
    s0 = math.log2(e0[0] / e0[1])
    okA = all(p["ok"] for p in prem)
    okB = all(p["d7"] <= 0.01 * e for p, e in zip(prem, e0))
    if not (okA or okB):
        w4 = "前提を満たさない：記録"
    else:
        w4 = ("道 (i) の中で粘性を 0 にすると、傾きが回復する（粘性の項の側）" if s0 >= 2.5 else
              "道 (i) の中で粘性を 0 にしても、傾きは回復しない（粘性以外の側）" if s0 <= 1.8 else "どちらとも言えない")
        if not okA:
            w4 += "（d/7 の仮定の下で）"
    res["D4"] = {"e0": e0, "slope": s0, "premise": prem, "premise_A": okA, "premise_B": okB, "path_ii_errors_452": rec["ii"]["err"][1:], "word": w4,
                 "unconverged": sum(unconv[("nu0", n, k)] for n in (64, 128) for k in (6, 7, 8, 9)),
                 "note": "the asymptotic range of N = 128 is not separated by this diagnosis"}
    res["D2"]["assumption"] = "d/7: the remainder of a dt^3 term (the errors ordered by powers of dt)"
    res["sha256_new"] = {f: hashlib.sha256(open(os.path.join(outdir, f), "rb").read()).hexdigest()
                         for f in sorted(os.listdir(outdir))}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False)
    print("stage=done", json.dumps({k: res[k]["word"] for k in ("D1", "D2", "D3", "D4")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
