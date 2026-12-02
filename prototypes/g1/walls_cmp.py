"""#268 G1 (B, F 12-02 08:48): a DIAGNOSIS -- D's COMPACT wall closure in the y direction (prototypes/g1/compact_y.py)
in the 2-D G1 prototype: x candidate (a) (as #469), y compact (T = A^{-1} with D's S-acc end rows). The same placements
and solutions as #469's W-s (slip walls, M1) and W-n (no-slip, psi = sin kx g(y)). Fixed and pushed BEFORE the run.
Viscosity in y: slip -- the mirror Pade of W-s (walls_sbp.y_ops; exact doubling for M1); no-slip -- D's L_u = D G,
L_v = G D (design/268 8.1's form with the compact pair). The border only at kx = 0.
Runs (10): Cs (slip) N = 32, 64, 128 at T/16384; Cn (no-slip) N = 32, 64, 128 at T/16384; Cn time N = 64 at T/16..128.
Checks: every run's max |D q| <= the W line (1e-12 at N <= 64, 3e-12 at 128), else the run is "無効"; the border's lambda
  (N = 32) <= 1e-12; the GPU against numpy (N = 16, 8 steps) rel <= 1e-10. A failing check -> the words using it
  "確かめられない（確かめ）".
Words: space (per wall): the slope 64 -> 128 >= 3.8 -> "空間 4 次（<壁>、コンパクト）", otherwise "空間 4 次ではない" (value);
  the premise (time error): #469's W-s M1 estimate at T/16384 (d/3 = 4.3e-11) <= 1 % of e(128), else
  "確かめられない（時間の誤差）" (borrowed: no premise run here, recorded). Time: two ratios in [3.3, 4.7] -> "時間 2 次".
  Recorded: the slope 32 -> 64, the errors near the walls.
Prediction (D's model, 6.2 / 6.3: K3 4.04, the projection model 4.00; K4 4.00; K5 no growth): both walls "空間 4 次",
  時間 2 次, the divergence at rounding.
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np

from prototypes.g1 import compact_y as CY
from prototypes.g1 import formal as F
from prototypes.g1 import formal_wn as FW
from prototypes.g1 import walls_sbp as WS

GAM, K, NU, T_END = F.GAM, F.K, F.NU, F.T_END
LINE = {16: 1e-12, 32: 1e-12, 64: 1e-12, 128: 3e-12}


def build(n, b, wall, mutant=None, border_all=False):
    h = 1.0 / n
    th = 2 * np.pi * np.fft.fftfreq(n)
    d2x = -4 * np.sin(th / 2) ** 2
    Tx = 1.0 / (1.0 + d2x / 24.0)
    Lx = (d2x / h ** 2) / (1.0 + d2x / 12.0)
    Dx = (np.exp(1j * th) - 1.0) / h
    O = CY.build(n, mutant)
    if wall == "slip":
        _, _, Luy, Lvy, _, _, _ = WS.y_ops(n)          # the mirror Pade (independent of WS.ops)
    else:
        Luy, Lvy = O["Lu"], O["Lv"]
    Dy, Gy = O["Dy"], O["Gy"]
    m = n - 1
    out, divop = [], []
    for kx in range(n):
        Au = (1 - b * NU * Lx[kx]) * np.eye(n) - b * NU * Luy
        Av = (1 - b * NU * Lx[kx]) * np.eye(m) - b * NU * Lvy
        Cu = Dx[kx] * Tx[kx] * np.eye(n)
        C = np.hstack([Cu, Dy])
        Gm = np.vstack([-np.conj(Cu).T, Gy])
        A = np.zeros((3 * n, 3 * n), complex)
        A[:n, :n] = Au
        A[n:2 * n - 1, n:2 * n - 1] = Av
        A[:2 * n - 1, 2 * n - 1:3 * n - 1] = b * Gm
        A[2 * n - 1:3 * n - 1, :2 * n - 1] = C
        if kx == 0 or border_all:
            A[3 * n - 1, 2 * n - 1:3 * n - 1] = 1.0
            A[2 * n - 1:3 * n - 1, 3 * n - 1] = 1.0
        else:
            A[3 * n - 1, 3 * n - 1] = 1.0
        out.append(np.linalg.inv(A))
        divop.append(C)
    return out, divop


def fields(n, t, wall, part, sol="M1"):
    return F._fields(n, t, F.SOLUTIONS[sol], True, part) if wall == "slip" else FW.fields(n, t, part)


def run(n, steps, wall, xp_name="cupy", mutant=None, border_all=False, sol="M1"):
    xp = __import__(xp_name)
    dt = T_END / steps
    gd = GAM * dt
    t0 = time.time()
    inv, C = build(n, gd, wall, mutant, border_all)
    m = 2 * n - 1
    Ai = xp.asarray(np.stack([a[:m, :m] for a in inv]))
    Cg = xp.asarray(np.stack(C))
    del inv
    qu, qv = fields(n, 0.0, wall, "q", sol)
    Q = xp.asarray(np.concatenate([np.fft.fft(qu, axis=0), np.fft.fft(qv, axis=0)], axis=1))

    def Fq(t):
        fu, fv = fields(n, t, wall, "f", sol)
        return xp.asarray(np.concatenate([np.fft.fft(fu, axis=0), np.fft.fft(fv, axis=0)], axis=1))
    solve = lambda R: xp.matmul(Ai, R[:, :, None])[:, :, 0]      # noqa: E731
    div = 0.0
    for s in range(steps):
        t = s * dt
        U1 = solve(Q + gd * Fq(t + gd))
        k1 = (U1 - Q) / gd
        Q = solve(Q + (1 - GAM) * dt * k1 + gd * Fq(t + dt))
        d = xp.fft.ifft(xp.matmul(Cg, Q[:, :, None])[:, :, 0], axis=0).real
        div = max(div, float(xp.abs(d).max()))
    Qh = Q.get() if hasattr(Q, "get") else Q
    uu, vv = np.fft.ifft(Qh[:, :n], axis=0).real, np.fft.ifft(Qh[:, n:], axis=0).real
    ex = fields(n, T_END, wall, "q", sol)
    eu, ev = np.abs(uu - ex[0]), np.abs(vv - ex[1])
    return {"wall": wall, "n": n, "steps": steps, "error": float(max(eu.max(), ev.max())),
            "error_near_walls": float(max(np.concatenate([eu[:, :2], eu[:, -2:]], 1).max(),
                                          np.concatenate([ev[:, :2], ev[:, -2:]], 1).max())),
            "div_max": div, "seconds": time.time() - t0, "field": (uu, vv)}


def checks():
    out = {}
    inv, C = build(32, 0.01, "noslip")
    rng = np.random.default_rng(0)
    lam = 0.0
    for k in range(32):
        x = inv[k] @ np.concatenate([rng.standard_normal(63), np.zeros(33)])
        lam = max(lam, abs(x[-1]))
    out["border_lambda_n32"] = float(lam)
    for wall in ("slip", "noslip"):
        a, b = run(16, 8, wall, "cupy"), run(16, 8, wall, "numpy")
        out["gpu_vs_numpy_%s" % wall] = max(float(np.abs(a["field"][q] - b["field"][q]).max() /
                                                  np.abs(b["field"][q]).max()) for q in (0, 1))
    out["cond_A_n64"] = CY.build(64)["cond"]
    return out


def calibrate(out):
    """C's important 1, 2 on #469 (before fixing note 163's section 8): (1) the no-slip runs at T/2048, N = 32, 64, 128,
    D's build vs the mutant hv0_half -- the slope 64 -> 128 and the errors; (2) the divergence of the correct build on
    16-step runs at N = 32..256 (both walls), and the border error's type (border on every mode) at N = 32."""
    res = {"noslip_T2048": {}, "div16": {}, "border_all_n32": None}
    for mu in (None, "hv0_half"):
        e = [run(n, 2048, "noslip", mutant=mu)["error"] for n in (32, 64, 128)]
        res["noslip_T2048"][mu or "D"] = {"errors": e, "slopes": [math.log2(e[0] / e[1]), math.log2(e[1] / e[2])]}
    for wall in ("slip", "noslip"):
        res["div16"][wall] = {n: run(n, 16, wall)["div_max"] for n in (32, 64, 128, 256)}
    res["border_all_n32"] = run(32, 16, "noslip", border_all=True)["div_max"]
    json.dump(res, open(out, "w"), default=float)
    print("stage=done", json.dumps(res), flush=True)


def main(out):
    chk = checks()
    ok_chk = chk["border_lambda_n32"] <= 1e-12 and all(v <= 1e-10 for k, v in chk.items() if k.startswith("gpu"))
    print("stage=checks", json.dumps(chk), flush=True)
    R = {}
    for wall in ("slip", "noslip"):
        for n in (128, 64, 32):
            R[(wall, n, 16384)] = run(n, 16384, wall)
            print("run=%s n%d %.0fs" % (wall, n, R[(wall, n, 16384)]["seconds"]), flush=True)
    for s in (16, 32, 64, 128):
        R[("noslip", 64, s)] = run(64, s, "noslip")
    invalid = {"%s_n%d_T%d" % k: r["div_max"] for k, r in R.items() if r["div_max"] > LINE[k[1]]}
    res = {"diagnosis": True, "checks": chk, "checks_ok": bool(ok_chk), "invalid": invalid,
           "div_max": max(r["div_max"] for r in R.values())}
    prem_t = 4.296999793022375e-11                       # #469's W-s M1: d/3 at T/16384 (g1_formal.json premise_a W)
    for wall, word in (("slip", "滑り壁"), ("noslip", "粘着壁")):
        e = [R[(wall, n, 16384)]["error"] for n in (32, 64, 128)]
        s = [math.log2(e[0] / e[1]), math.log2(e[1] / e[2])]
        bad = [k for k in invalid if k.startswith(wall + "_")]
        w = ("確かめられない（確かめ）" if not ok_chk else "確かめられない（本が無効）" if bad else
             "確かめられない（時間の誤差）" if prem_t > 0.01 * e[2] else
             "空間 4 次（%s、コンパクト）" % word if s[1] >= 3.8 else "空間 4 次ではない（%s、傾き %.2f）" % (word, s[1]))
        res[wall] = {"errors": e, "slopes": s, "premise_time_error_borrowed": prem_t,
                     "near_walls": [R[(wall, n, 16384)]["error_near_walls"] for n in (32, 64, 128)], "word": w}
    tk = [("noslip", 64, s) for s in (16, 32, 64, 128)]
    d = [float(max(np.abs(R[tk[i]]["field"][q] - R[tk[i + 1]]["field"][q]).max() for q in (0, 1))) for i in range(3)]
    rt = [d[0] / d[1], d[1] / d[2]]
    res["time"] = {"differences": d, "ratios": rt,
                   "word": "確かめられない（確かめ）" if not ok_chk else "時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"}
    res["div_word"] = "離散の発散ゼロ（丸め）" if not invalid else "無効の本がある"
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: (v.get("word") if isinstance(v, dict) else v) for k, v in res.items()
                                    if k in ("slip", "noslip", "time", "div_word")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate(sys.argv[2])
    else:
        main(sys.argv[1])
