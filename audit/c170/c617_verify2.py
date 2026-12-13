"""#617 の直し（A の f4a8c3b4）の C の独立の確かめ：1 つの（ρ, a）の行について、
(1) 実際の段の全ての制御体積で、coef_a1 の (1−W)・X を、C の mpmath（60 桁・質量の式は m1 そのまま）と比べる、
(2) 同じ段の像を、C の厳密な係数＋行列の釣り合い＋反復の改良の解きに替えた版と比べる（ランダムな発散 0 の場・一様な場）、
(3) 一様な場の像−1（A の版・C の版）。引数：木の場所 ρ a"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import mpmath as mp, scipy.sparse as sp, scipy.sparse.linalg as spla
mp.mp.dps = 60
from prototypes.mac_v3 import band_a1 as A, band_c1 as BC, band_c2 as B2
ratio = float(sys.argv[2]); a = eval(sys.argv[3]); C = 0.25
B = BC.Band(BC.N, ratio, a, C); m2 = BC.N * BC.N
one = np.concatenate([np.ones(m2), np.zeros(m2)]); line = B2.line(ratio)
def exact(m0, m1, Fin, Fout):
    omw = np.empty(m0.size); X = np.empty(m0.size)
    for i in range(m0.size):
        x0, fi, fo = mp.mpf(float(m0[i])), mp.mpf(float(Fin[i])), mp.mpf(float(Fout[i]))
        d = (fi - fo) / x0; r = 1 + d; L = mp.mpf(1) if d == 0 else mp.log(r) / d; bb = fo / x0
        w = L if bb == 0 else (1 - mp.e ** (-bb * L)) / bb
        omw[i] = float(1 - w); X[i] = float((1 - w) / fi) if fi != 0 else np.inf
    return omw, X
# (1) coef の比べ：A の関数を包んで、渡された入力で、C の値と比べる
rec = {"n": 0, "omw": 0.0, "X": 0.0}
orig = A.coef_a1
def wrapped(m0, m1, Fin, Fout):
    W, X = orig(m0, m1, Fin, Fout)
    # C の側は、与えられた倍精度の入力から 60 桁。質量の式（A の d）と m1 の違いは、入力の丸めの内
    f, b = Fin / m0, Fout / m0
    eo, eX = exact(m0, None, Fin, Fout)
    ok = Fin > 0
    omw = 1.0 - W
    rec["n"] += int(ok.sum())
    scale = np.maximum(np.abs(eo), 1e-300)
    rec["omw"] = max(rec["omw"], float(np.max(np.abs(omw[ok] - eo[ok]) / scale[ok])))
    sX = np.maximum(np.abs(eX), 1e-300)
    rec["X"] = max(rec["X"], float(np.max(np.abs(X[ok] - eX[ok]) / sX[ok])))
    return W, X
A.coef_a1 = wrapped
rng = np.random.default_rng(5)
worst_u = 0.0; worst_x = 0.0
xs = BC.init_pert(B, "S")
Y = []
for k in range(B.nc):
    ths = A.step_points_a1(B, k)
    v, res, q = A.step_ploc_w(B, k, one, ths); worst_u = max(worst_u, float(np.abs(v - one).max()))
    x1 = A.a1_map(B, k, xs); Y.append((k, xs.copy(), x1.copy())); xs = x1
print("ρ=%g a=%s：A の版の一様な場の像−1 の最大 %.3e（量÷線 %.2e）" % (ratio, a, worst_u, worst_u / line), flush=True)
print("   coef：(1−W) の相対誤差の最大 %.2e、X の相対誤差の最大 %.2e（段の全ての制御体積・F_in>0 の %d 個）" % (rec["omw"], rec["X"], rec["n"]), flush=True)
# (2) C の版：厳密な係数＋釣り合い＋反復の改良（C の Refined）
A.coef_a1 = lambda m0, m1, Fin, Fout: (lambda o, X: (1.0 - o, X))(*exact(m0, None, Fin, Fout))
orig_sb = A.solve_balanced
def my_solve(K, R):
    K = sp.csc_matrix(K)
    r = 1.0 / np.maximum(np.abs(K).max(axis=1).toarray().ravel(), 1e-300)
    Ks = sp.diags(r).dot(K); c = 1.0 / np.maximum(np.abs(Ks).max(axis=0).toarray().ravel(), 1e-300)
    Ks = Ks.dot(sp.diags(c)).tocsc(); lu = spla.splu(Ks); b = r * R; y = lu.solve(b)
    for _ in range(12):
        dy = lu.solve(b - Ks.dot(y)); y = y + dy
        if np.linalg.norm(dy) < 1e-16 * np.linalg.norm(y): break
    my_solve.last_res = 0.0
    return c * y
my_solve.last_res = 0.0
A.solve_balanced = my_solve
du = 0.0; dx = 0.0; wu = 0.0
for (k, x0, x1) in Y:
    ths = A.step_points_a1(B, k)
    v = A.step_ploc_w(B, k, one, ths)[0]; wu = max(wu, float(np.abs(v - one).max()))
    y = A.step_ploc_w(B, k, x0, ths)[0]
    dx = max(dx, float(np.abs(y - x1).max() / max(np.abs(x1).max(), 1e-300)))
print("   C の版（厳密な係数＋釣り合い＋反復の改良）：一様な場の像−1 の最大 %.3e（量÷線 %.2e）、A の版との像の相対差の最大（S の場・全ステップ）%.2e" % (wu, wu / line, dx), flush=True)
