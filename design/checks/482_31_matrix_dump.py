"""#482 順 31：変分の形の射影の、小さい格子での書き出し（C の独立の実装との照合用）。計算の主張は無い。値は、順 27・28 の台本の関数（`corner_tensors`・`tensor_operators`・
`face_avg_F`）が返す物を、そのまま書く。出力：`design/checks/482_31_var_matrix_n8.txt`（引数 `--write`）。引数なしは、書き出しと同じ内容の要約と、整合の確かめだけ。

配置（周期の単位の正方形、N = 8、h = 1/8）
  界面：法線 (1, 1) の直線 2 本、z = x + y が Z0 = 0.25 + θh と Z1 = 0.75 + θh（θ = 0.1234）。重い相（ρ = 1）は Z0 ≤ z < Z1（mod 1）、軽い相は ρ = 1/1000。
  セル (i, j) = [ih, (i+1)h] × [jh, (j+1)h]、i・j = 0..7。未知数 φ はセルの中心。番号は k = 8 i + j。
  u の面 (i, j)：x = ih、y ∈ [jh, (j+1)h]（セル (i−1, j) と (i, j) の間）。面の差 g_x(i, j) = (φ(i, j) − φ(i−1, j)) / h。
  v の面 (i, j)：y = jh、x ∈ [ih, (i+1)h]（セル (i, j−1) と (i, j) の間）。面の差 g_y(i, j) = (φ(i, j) − φ(i, j−1)) / h。
  セル (i, j) の角 (sx, sy)（sx・sy = 0・1）：四半分のセル [(i + sx/2)h, (i + sx/2 + 1/2)h] × [(j + sy/2)h, (j + sy/2 + 1/2)h]。
     その角に接する面：u の面 (i + sx, j) と、v の面 (i, j + sy)。
  角ごとの量
     n = (n_x, n_y) = (1, 1)/√2、s = (−n_y, n_x)。
     fx：u の面 (i + sx, j) の差を取る線分（y = (j + 1/2)h、x ∈ [(i + sx − 1/2)h, (i + sx + 1/2)h]）の上の、重い相の長さの割合。ρ̄_x = fx + (1 − fx)/1000。
     fy：v の面 (i, j + sy) の差を取る線分（x = (i + 1/2)h、y ∈ [(j + sy − 1/2)h, (j + sy + 1/2)h]）の上の割合。ρ̄_y = fy + (1 − fy)/1000。
     fa：四半分のセルの中の、重い相の面積の割合。ρ̄_a = fa + (1 − fa)/1000、β̄_a = fa + (1 − fa)·1000。
     det = n_x² ρ̄_x + n_y² ρ̄_y。 r11 = n_x/det、r12 = n_y/det、r21 = −n_y ρ̄_y/det、r22 = n_x ρ̄_x/det（(F_n, T) = [[r11, r12], [r21, r22]] (g_x, g_y)）。
     Mxx = ρ̄_a r11² + β̄_a r21²、Mxy = ρ̄_a r11 r12 + β̄_a r21 r22、Myy = ρ̄_a r12² + β̄_a r22²。
  面の流束：u の面の流束 = 1/4 × Σ（その面に接する 4 つの角）(Mxx g_x + Mxy g_y)、v の面の流束 = 1/4 × Σ (Mxy g_x + Myy g_y)（g_x・g_y は、その角の面の差）。
  K = Gᵀ 𝔹 G（G：φ → 面の差。𝔹：面の差 → 面の流束。半正定値。φ → −(流束の発散)）。
  右辺の元の場：p = g(w) Q(z)、w = −x + y、g = 1 + 0.5 sin 2πw、Q(z) = ∫_0^z ρ(t) (cos 2πt + q0) dt、q0 は ∫_0^1 ρ (cos 2πt + q0) dt = 0 となる定数。
     F：ρ⁻¹∇p の、面の辺の上の平均（界面で辺を分けた求積）。b = Gᵀ F。解く式は K φ = b（φ(0, 0) = 0 に固定）。射影の後の場（= 誤差。正しい答えは 0）は F − 𝔹 G φ。
"""

from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spl  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("k30", os.path.join(_here, "482_30_kernel_form.py"))
K30 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K30)
P27 = K30.P27
N, RATIO, THETA = 8, 1e3, 0.1234
OUT = os.path.join(_here, "482_31_var_matrix_n8.txt")


def collect():
    n = N
    h = 1.0 / n
    K30.set_slope(1, 1)
    try:
        geo = P27.PlaneGeo(THETA)
        geo.enter(n)
        try:
            z_levels = P27.XI
            M = P27.corner_tensors(n, RATIO, geo, "var")
            i = np.arange(n)
            X, Y = np.meshgrid(i * h, i * h, indexing="ij")
            corner = {}
            for sx in (0, 1):
                for sy in (0, 1):
                    fx = geo.seg(X + sx * h - 0.5 * h, Y + 0.5 * h, 0, h)
                    fy = geo.seg(X + 0.5 * h, Y + sy * h - 0.5 * h, 1, h)
                    fa = geo.area(X + 0.5 * sx * h, Y + 0.5 * sy * h, 0.5 * h, 0.5 * h)
                    corner[(sx, sy)] = (fx, fy, fa) + M[sx][sy]
            Fu, Fv = geo.faceF(n, RATIO)
            q0 = P27._q0(RATIO)
        finally:
            geo.leave()
        Gx, Gy, Pxx, Pxy, Pyx, Pyy = P27.tensor_operators(n, M)
    finally:
        K30.set_slope(1, 2)
    G = sp.vstack([Gx, Gy]).tocsr()
    B = sp.bmat([[Pxx, Pxy], [Pyx, Pyy]]).tocsr()
    K = (G.T @ B @ G).tocsr()
    F = np.concatenate([Fu.ravel(), Fv.ravel()])
    b = np.asarray(G.T @ F)
    Kp = K.tolil()
    Kp[0, :] = 0.0
    Kp[0, 0] = 1.0
    rhs = b.copy()
    rhs[0] = 0.0
    phi = spl.spsolve(Kp.tocsc(), rhs)
    err = F - B @ (G @ phi)
    return dict(z=z_levels, corner=corner, K=K, B=B, F=(Fu, Fv), b=b, phi=phi, err=err, q0=q0)


def render(d):
    n = N
    L = []
    L.append("# 482 順 31：変分の形の射影、N = 8、法線 (1, 1)、theta = %.4f、密度比 %g。定義は design/checks/482_31_matrix_dump.py の頭の注。" % (THETA, RATIO))
    L.append("# 界面の z：Z0 = %.12f、Z1 = %.12f。q0 = %.12e" % (d["z"][0], d["z"][1], d["q0"]))
    L.append("# [A] 角ごと：i j sx sy fx fy fa Mxx Mxy Myy")
    for i in range(n):
        for j in range(n):
            for sx in (0, 1):
                for sy in (0, 1):
                    fx, fy, fa, mxx, mxy, myx, myy = (a[i, j] for a in d["corner"][(sx, sy)])
                    L.append("A %d %d %d %d %.12f %.12f %.12f %.12e %.12e %.12e" % (i, j, sx, sy, fx, fy, fa, mxx, mxy, myy))
    L.append("# [K] K = G^T B G の 0 でない成分（絶対値 > 1e-9）：行のセル (i, j)、列のセル (i2, j2)、値")
    Kc = d["K"].tocoo()
    ent = sorted((int(r), int(c), float(v)) for r, c, v in zip(Kc.row, Kc.col, Kc.data) if abs(v) > 1e-9)
    for r, c, v in ent:
        L.append("K %d %d %d %d %.12e" % (r // n, r % n, c // n, c % n, v))
    L.append("# [F] 面の辺の上の平均：種類（u・v）、i、j、値")
    for name, arr in zip(("u", "v"), d["F"]):
        for i in range(n):
            for j in range(n):
                L.append("F %s %d %d %.12e" % (name, i, j, arr[i, j]))
    L.append("# [b] b = G^T F：i j 値 ｜ [phi] 解（phi(0, 0) = 0）：i j 値")
    for i in range(n):
        for j in range(n):
            L.append("b %d %d %.12e" % (i, j, d["b"][n * i + j]))
    for i in range(n):
        for j in range(n):
            L.append("phi %d %d %.12e" % (i, j, d["phi"][n * i + j]))
    L.append("# [sum] 確かめ用の和：Σ|K| = %.12e、Σ|b| = %.12e、max|F − B G phi| = %.12e、K の成分の数 = %d" % (
        float(np.abs(d["K"]).sum()), float(np.abs(d["b"]).sum()), float(np.abs(d["err"]).max()), len(ent)))
    return "\n".join(L) + "\n"


def main():
    d = collect()
    K = d["K"]
    sym = float(abs(K - K.T).max())
    rows = float(np.abs(np.asarray(K.sum(axis=1))).max())
    # 台本の射影（tensor_solve）と同じ式かの確かめ：同じ配置を N = 64 で解いた内部の誤差が、順 30 の 4 段目の記録（1.00e-01）に合う
    K30.set_slope(1, 1)
    try:
        ref = P27.tensor_solve(64, RATIO, P27.PlaneGeo(THETA), "var")[1]
    finally:
        K30.set_slope(1, 2)
    ev = np.sort(np.linalg.eigvalsh(K.toarray()))
    text = render(d)
    print("確かめ：K の対称からのずれ %.1e、行の和の最大 %.1e、固有値（小さい方から 3 つ）%.3e・%.3e・%.3e、最大 %.3e" % (sym, rows, ev[0], ev[1], ev[2], ev[-1]))
    print("        同じ関数で N = 64 を解いた内部 1/16 の誤差 %.2e（順 30 の 4 段目の記録：1.00e-01）" % ref)
    print("        行の数 %d、[sum] の行：%s" % (text.count("\n"), text.strip().split("\n")[-1]))
    if "--write" in sys.argv:
        with open(OUT, "w") as f:
            f.write(text)
        print("書き出し：design/checks/482_31_var_matrix_n8.txt")


if __name__ == "__main__":
    main()
