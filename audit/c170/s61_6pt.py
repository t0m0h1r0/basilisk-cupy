"""D 順 192 段 1（#482 7690680697・窓の幅 7690759668）の C の独立の数え：面の値 6 点・配った質量 B₂・整合する流束・窓 ±3 / ±4。
(1) 窓の外で sym(K) が 0 か（最小幅の確かめ）、(2) 制約の階数（自由な歪対称の数：式 (w−2)(w−3)/2 と SVD）、
(3) 閉じ方に依らない量：m_k（k=0..5）を 2 つの閉じ方（C の構成 / 乱数の歪対称 Δ を足した物）で。
使い方：python s61_6pt.py <base:4pt|6pt> <窓 ±半幅> [ρ_h] [N]"""
import sys, math
import numpy as np
import s55_dist as D
base = sys.argv[1]; ww = int(sys.argv[2])   # 窓＝縁の在るセル ± ww（D の数え方）
D.RHO_H = float(sys.argv[3]) if len(sys.argv) > 3 else 1000.0
N = int(sys.argv[4]) if len(sys.argv) > 4 else 64
phi = 0.5
def make(delta=None):
    m = D.Model(N, phi, base, dband=True, dflux=True); m.wcells = ww; h = m.h
    if delta is not None: m.rand_delta = delta; m.delta_scale = 0.5
    return m
def moments(m, t, edge, kmax=5):
    h = m.h
    K, mu, dmu, mex, info, Kb = m.K(t, diag=True)
    xe = m.edges(t)[edge]; W, d = m.window(xe); yc = d / h
    tau = (K @ yc ** 2)[W] - (0.5 * dmu * yc ** 2 - 2 * D.U / h * mu * yc)[W]
    ms = [(yc[W] ** k * tau).sum() for k in range(kmax + 1)]
    out_sym = np.abs(0.5 * (K + K.T)).max()
    # 窓の外の sym(Kb)（最小幅の確かめ）
    S = 0.5 * (Kb + Kb.T); mask = np.ones_like(S, bool); mask[np.ix_(W, W)] = False
    # 窓が 2 つの縁で重ならない前提：この縁の窓の外・他の縁の窓の外
    return ms, out_sym, W.size, yc[W], np.abs(S[mask]).max()
m0 = make(); h = m0.h
ts = np.linspace(0.0301 * h, 1.0301 * h, 161)[:-1]
sc = (D.RHO_H - 1.0) * D.U
print("基 %s・窓 ±%g セル・ρ_h＝%g・N＝%d" % (base, ww, D.RHO_H, N))
for edge in (0, 1):
    lab = "後ろの縁" if edge == 0 else "前の縁"
    res = {}
    for name, dl in (("C 構成", None), ("C 構成＋Δ(1)", 101), ("C 構成＋Δ(2)", 202)):
        m = make(dl); a = []
        for t in ts: a.append(moments(m, t, edge)[0] + [moments(m, t, edge)[1]])
        res[name] = np.array(a)
    w = moments(m0, ts[0], edge)[2]
    print("%s（窓 %d セル）" % (lab, w))
    for name, a in res.items():
        avg = a[:, :6].mean(0) / sc; inst = np.abs(a[:, :6]).max(0) / sc
        print("  %-12s 時間平均 m0..m5/((ρh−ρl)U)： %s | max|sym(K)|＝%.1e" % (name, " ".join("%+.2e" % v for v in avg), a[:, 6].max()))
    base_a = res["C 構成"][:, :6]
    for name in ("C 構成＋Δ(1)", "C 構成＋Δ(2)"):
        diff = np.abs(res[name][:, :6] - base_a).max(0) / sc
        print("  閉じ方で変わる量 max|Δm_k|/sc (k=0..5)：", " ".join("%.1e" % v for v in diff))
# 窓の外の sym(Kb) と階数
for t in ts[::40]:
    ms, sy, w, y, outside = moments(m0, t, 0)
    print("  t＝%.4f：窓の外の max|sym(Kb)|＝%.2e（窓 %d）" % (t / h, outside, w))
# 階数：1・y・y²…が一次独立な制約：自由な歪対称の数（式 (w−2)(w−3)/2）とモーメント汎関数の独立性
w = moments(m0, ts[0], 0)[2]; y = moments(m0, ts[0], 0)[3]
dim_free = w * (w - 1) // 2
rows = []
def wedge(u, v): return (np.outer(u, v) - np.outer(v, u))[np.triu_indices(w, 1)]
con = [wedge(np.eye(w)[i], np.ones(w)) for i in range(w)] + [wedge(np.eye(w)[i], y) for i in range(w)]
rk = np.linalg.matrix_rank(np.array(con), tol=1e-9)
print("制約（S1・Sy 指定）の階数＝%d、自由な歪対称＝%d（式 (w−2)(w−3)/2＝%d）" % (rk, dim_free - rk, (w - 2) * (w - 3) // 2))
mom = [wedge(y ** k, y ** 2) for k in (3, 4, 5)]
rk2 = np.linalg.matrix_rank(np.array(con + mom), tol=1e-9)
print("モーメント 3・4・5 を足した階数＝%d（足して増えた数＝%d：独立な条件の数）" % (rk2, rk2 - rk))
