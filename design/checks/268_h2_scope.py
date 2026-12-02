"""#268（H2 の本体：前提と適用の範囲）のための確かめ 2 つ。design/268_h2_projection_conditions.md の 3 節。
小さい行列だけ。**予測は、流す前に、このコミットに固定して push する。**

対  2 次・4 次の対（`268_g1_wall_structure.py`）、6 次の対（A の写し：コミット c7a10f6 の prototypes/g1/sbp63.py を git show で
    読む。読めなければ「係数なし」）。壁（法線の速度 0）。
(N) 1 次元：圧力の式の作用素 A = −D G（G = −H_v^{-1} D^T H_c、内部の頂点）。N = 32・64・128。
    予測：(N1) 核はちょうど 1 次元（一定の圧力）：H_c で対称にした A の固有値で、2 番目に小さい物が 1 より大きい。
          (N2) その 2 番目の固有値は π²（連続の Neumann の問題の最初の固有値）に、N = 64 で 1 % 以内。
          (N3) 最大の固有値 × h² は、N に依らない定数（N = 64 と 128 で 5 % 以内）で、16 以下（弱い）。
(B) 2 次元の箱（4 辺とも壁、n = 16、テンソル積）、面の密度は乱数（対数で一様、最大と最小の比 1e6 まで。種 20261202）。
    D = [D_x ⊗ I, I ⊗ D_y]、M = ρ_f ⊙ (H_v ⊗ H_c など)、G = −M^{-1} D^T (H_c ⊗ H_c)、P = I − G (D G)^+ D。
    予測：(B1) ||M^{1/2} P M^{-1/2}||_2 <= 1 + 1e-9（質量のノルムで直交）。(B2) ||D P|| / ||D|| <= 1e-9。(B3) ||P² − P|| <= 1e-8。
          (B4) G の x の成分は (1/ρ_f) × (D_cv の内部の行 ⊗ I) に一致（相対 1e-10）：勾配の精度は密度に依らない。
          密度比 1・1e3・1e6 の 3 通り、3 つの対とも。
"""

from __future__ import annotations

import importlib.util
import math
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("nv", os.path.join(_here, "268_g1_noslip_viscous.py"))
NV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(NV)

KINDS = ["sbp21", "sbp42"] + (["sbp63"] if NV.OPS63 else [])


def one_d(kind, n):
    Dcv, Dvc, hv, hc = NV.pair(kind, n)
    Dy, Hv = Dvc[:, 1:n], hv[1:n]
    Gy = -(Dy.T * hc) / Hv[:, None]
    A = -(Dy @ Gy)
    S = (np.sqrt(hc)[:, None] * A) / np.sqrt(hc)[None, :]
    ev = np.sort(np.linalg.eigvalsh((S + S.T) / 2))
    return ev[0], ev[1], ev[-1] / n ** 2, float(np.abs(S - S.T).max() / np.abs(S).max())


def box(kind, n, ratio, seed=20261202):
    Dcv, Dvc, hv, hc = NV.pair(kind, n)
    D1, Hv, G1 = Dvc[:, 1:n], hv[1:n], Dcv[1:n, :]
    I = np.eye(n)
    D = np.hstack([np.kron(D1, I), np.kron(I, D1)])
    rng = np.random.default_rng(seed)
    rho = np.exp(rng.uniform(0.0, math.log(ratio) if ratio > 1 else 0.0, size=2 * n * (n - 1)))
    M = np.concatenate([np.kron(Hv, hc), np.kron(hc, Hv)]) * rho
    Hp = np.kron(hc, hc)
    G = -(D.T * Hp) / M[:, None]
    P = np.eye(2 * n * (n - 1)) - G @ np.linalg.pinv(D @ G, rcond=1e-12) @ D
    Ps = (np.sqrt(M)[:, None] * P) / np.sqrt(M)[None, :]
    Gref = np.kron(G1, I) / rho[:n * (n - 1), None]
    return (float(np.linalg.norm(Ps, 2)), float(np.linalg.norm(D @ P, 2) / np.linalg.norm(D, 2)),
            float(np.linalg.norm(P @ P - P, 2)), float(np.abs(G[:n * (n - 1)] - Gref).max() / np.abs(Gref).max()))


def main():
    ok = True
    for kind in KINDS:
        r = {n: one_d(kind, n) for n in (32, 64, 128)}
        n1 = all(r[n][1] > 1.0 and abs(r[n][0]) < 1e-6 for n in r)
        n2 = abs(r[64][1] - math.pi ** 2) <= 0.01 * math.pi ** 2
        n3 = abs(r[128][2] - r[64][2]) <= 0.05 * r[64][2] and r[64][2] <= 16.0
        ok &= n1 and n2 and n3
        print("(N) %s  最小 %.1e  2 番目 %s  最大×h² %s  対称性 %.1e  N1 %s N2 %s N3 %s" % (
            kind, max(abs(r[n][0]) for n in r), " ".join("%.5f" % r[n][1] for n in r), " ".join("%.3f" % r[n][2] for n in r),
            max(r[n][3] for n in r), *("当たり" if v else "外れ" for v in (n1, n2, n3))), flush=True)
    for kind in KINDS:
        for ratio in (1.0, 1e3, 1e6):
            b = box(kind, 16, ratio)
            hit = (b[0] <= 1 + 1e-9, b[1] <= 1e-9, b[2] <= 1e-8, b[3] <= 1e-10)
            ok &= all(hit)
            print("(B) %s 密度比 %g  ||P||_M %.12f  ||DP|| %.1e  ||P²−P|| %.1e  勾配の差 %.1e  %s" % (
                kind, ratio, *b, " ".join("当たり" if v else "外れ" for v in hit)), flush=True)
    if "sbp63" not in KINDS:
        print("6 次の対：係数なし（git の履歴に c7a10f6 が要る）")
    print("全て当たり" if ok else "外れあり")


if __name__ == "__main__":
    main()
