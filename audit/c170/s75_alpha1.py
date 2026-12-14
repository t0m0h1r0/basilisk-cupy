"""S-α1（#640：D が主。C の独立の自前の計算：D の式・数を見る前に作った）：ライブラリの CCD の壁の閉じ方（Dirichlet・Neumann・データ 0）の D₁ について、(a) 固有値と Jordan の構造、(b) 正定値の H（HD + DᵀH）の存在。
方式の名：CCD（ライブラリの `ccd_matrices` の壁の閉じ方：内部の行は 6 次の連立、端は閉じ方）。一様な格子（h = 1）・1 次元・壁のデータ 0。"""
import sys, numpy as np, scipy.linalg as sl
sys.path.insert(0, '../..')
from basilisk_cupy.discretization.ccd import ccd_matrices, DIRICHLET, NEUMANN
def study(kind, n):
    D1, D2 = [np.asarray(x, float) for x in ccd_matrices(n, 1.0, kind, kind)[:2]]
    ev, V = np.linalg.eig(D1)
    # 幾何的な重複度（固有値ごと）：同じ固有値の集まりを、許容 1e-6 でまとめる
    order = np.argsort(ev.real * 1e3 + ev.imag); ev = ev[order]
    sv = np.linalg.svd(D1, compute_uv=False); sv2 = np.linalg.svd(D1 @ D1, compute_uv=False)
    k1 = int((sv < 1e-9 * sv[0]).sum()); k2 = int((sv2 < 1e-9 * sv2[0]).sum())
    # 重複する固有値（絶対差 1e-5）の最大の個数
    mult = 1; cnt = 1
    for a, b in zip(ev[:-1], ev[1:]):
        cnt = cnt + 1 if abs(a - b) < 1e-5 else 1; mult = max(mult, cnt)
    # Jordan：固有値 λ ごとに rank(D − λI) と代数的重複度の差（零固有値付近は D₁・D₁² の核で見る）
    cV = np.linalg.cond(V)
    return D1, ev, dict(n=n, kernel_D1=k1, kernel_D1sq=k2, max_real=float(abs(ev.real).max()), max_alg_mult=mult, condV=float(cV), spec_radius=float(abs(ev).max()), min_abs=float(abs(ev).min()))
for kind in (DIRICHLET, NEUMANN):
    print("=== 壁：%s（データ 0）" % kind)
    for n in (8, 12, 16, 24, 32, 64):
        D1, ev, st = study(kind, n)
        # (b)：D が対角化可能で固有値が純虚なら、H = (V Vᴴ)⁻¹（実）で HD + DᵀH = 0 かつ H ≻ 0
        v, V = np.linalg.eig(D1); H = np.linalg.inv(V @ V.conj().T); H = H.real if abs(H.imag).max() < 1e-8 * abs(H.real).max() else H
        res = np.abs(H @ D1 + D1.T @ H).max() / np.abs(H).max(); hm = np.linalg.eigvalsh(0.5 * (H + H.conj().T)); cond = hm.max() / hm.min()
        print("  n=%2d：|Re λ|最大 %.1e、|λ|の範囲 %.2e〜%.2f、核の次元 D₁：%d・D₁²：%d、代数的な重複（最大）%d、cond(V) %.2e｜(b) H = (VVᴴ)⁻¹：|HD + DᵀH|/|H| = %.1e、H の最小固有値 %.2e・条件数 %.2e" % (
            n, st['max_real'], st['min_abs'], st['spec_radius'], st['kernel_D1'], st['kernel_D1sq'], st['max_alg_mult'], st['condV'], res, hm.min(), cond))

print("\n=== 追加：核の鎖（rank）・‖exp(tD)‖ の育ち・Lyapunov の解の空間の次元（n = 12）")
import scipy.linalg as sl
for kind in (DIRICHLET, NEUMANN):
    n = 12; D1 = np.asarray(ccd_matrices(n, 1.0, kind, kind)[0], float)
    kd = [n - np.linalg.matrix_rank(np.linalg.matrix_power(D1, p), tol=1e-8) for p in (1, 2, 3, 4)]
    g = [np.linalg.norm(sl.expm(t * D1), 2) for t in (1, 5, 20, 80)]
    # {H 対称 : H D + Dᵀ H = 0} の次元
    idx = [(i, j) for i in range(n) for j in range(i, n)]; M = np.zeros((n * n, len(idx)))
    for c, (i, j) in enumerate(idx):
        E = np.zeros((n, n)); E[i, j] = 1; E[j, i] = 1; M[:, c] = (E @ D1 + D1.T @ E).ravel()
    dim = len(idx) - np.linalg.matrix_rank(M, tol=1e-9)
    print("  %s：dim ker D₁^p（p = 1..4）= %s、‖exp(tD₁)‖₂（t = 1, 5, 20, 80）= %s、{H 対称：HD + DᵀH = 0} の次元 = %d" % (kind, kd, np.round(g, 2), dim))

print("\n=== 追加：鏡の対称 J D₁ J = −D₁（J：節点の並びの反転）と、n の偶奇（Neumann）")
for kind in (DIRICHLET, NEUMANN):
    for n in (16, 17, 32, 33):
        D1 = np.asarray(ccd_matrices(n, 1.0, kind, kind)[0], float); J = np.eye(n)[::-1]
        kd = [n - np.linalg.matrix_rank(np.linalg.matrix_power(D1, p), tol=1e-8) for p in (1, 2, 3)]
        ev = np.linalg.eigvals(D1); g = np.linalg.norm(sl.expm(40 * D1), 2)
        print("  %s n=%d：|J D₁ J + D₁|最大 %.1e、核の鎖 dim ker D₁^p（1,2,3）= %s、max|Re λ| = %.1e、‖exp(40 D₁)‖₂ = %.1f" % (kind, n, np.abs(J @ D1 @ J + D1).max(), [int(x) for x in kd], abs(ev.real).max(), g))

print("\n=== 追加：Neumann・奇数 n の過渡の育ち（H が在っても条件数が大きいか）：sup_{t ≤ 400} ‖exp(tD₁)‖₂ と cond(V)")
for kind, ns in ((NEUMANN, (17, 33, 65)), (DIRICHLET, (16, 33, 64))):
    for n in ns:
        D1 = np.asarray(ccd_matrices(n, 1.0, kind, kind)[0], float); w, V = np.linalg.eig(D1)
        gs = [np.linalg.norm(sl.expm(t * D1), 2) for t in (10, 40, 100, 400)]
        print("  %s n=%d：‖exp(tD₁)‖₂（t = 10, 40, 100, 400）= %s、cond(V) = %.2e" % (kind, n, np.round(gs, 1), np.linalg.cond(V)))
