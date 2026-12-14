"""B 7683344124 の C-2：滑らかな速度の場を、各格子の自由度へ直に写す（時間を進めない）。読み方は s50_prereg.md。"""
import math, sys
import numpy as np
K = 2 * math.pi * 4
psi = lambda x: np.sin(2 * math.pi * x) + 0.3 * np.cos(4 * math.pi * x)
Psi = lambda x: -np.cos(2 * math.pi * x) / (2 * math.pi) + 0.3 * np.sin(4 * math.pi * x) / (4 * math.pi)      # ψ の原始関数
gv = lambda x: (2 * math.pi * np.cos(2 * math.pi * x) - 0.3 * 4 * math.pi * np.sin(4 * math.pi * x)) / K       # v ＝ ψ′/K
Gv = lambda x: psi(x) / K                                                                                      # g の原始関数
def rho_int(A, B, F, rho, lo, hi):
    """∫_A^B ρ f dx（f の原始関数 F）。帯 [lo, hi)（周期の像 ±1 も）。"""
    tot = F(B) - F(A); ov = 0.0; mass = (B - A)
    ovm = 0.0
    for w in (-1.0, 0.0, 1.0):
        a_ = np.maximum(A, lo + w); b_ = np.minimum(B, hi + w)
        ok = b_ > a_
        tot = tot + (rho - 1.0) * np.where(ok, F(np.where(ok, b_, a_)) - F(a_), 0.0)
        ovm = ovm + np.where(ok, b_ - a_, 0.0)
    return tot, mass + (rho - 1.0) * ovm
def dofs(N, rho, a, kind):
    h = 1.0 / N; lo, hi = 1 / 8 + a, 3 / 8 + a
    xf = np.arange(N) * h; xc = (np.arange(N) + 0.5) * h
    if kind == 'point':
        return psi(xf), gv(xc)
    if kind == 'box2':          # 模型の質量の定義（両隣のセルの質量の平均）に合う：幅 2h の箱
        num, den = rho_int(xf - h, xf + h, Psi, rho, lo, hi)
    else:                       # 'cv1'：面を中心にした幅 h の制御体積
        num, den = rho_int(xf - h / 2, xf + h / 2, Psi, rho, lo, hi)
    u = num / den
    numv, denv = rho_int(xc - h / 2, xc + h / 2, Gv_wrap, rho, lo, hi)
    return u, numv / denv
def Gv_wrap(x): return Gv(x)
def norms(d, N, a):
    """d ＝ (u の差, v の差)：L∞・縁から ±3 セルの局所の RMS・全体の RMS。"""
    lo, hi = N / 8 + a * N, 3 * N / 8 + a * N
    i = np.arange(N, dtype=float); out = []
    mask_u = np.zeros(N, bool); mask_v = np.zeros(N, bool)
    for e in (lo, hi):
        mask_u |= np.abs(i - e) <= 3.0 + 1e-12; mask_v |= np.abs(i + 0.5 - e) <= 3.0 + 1e-12
    du, dv = d
    linf = max(np.abs(du).max(), np.abs(dv).max())
    loc = math.sqrt((np.sum(du[mask_u] ** 2) + np.sum(dv[mask_v] ** 2)) / (mask_u.sum() + mask_v.sum()))
    glob = math.sqrt((np.sum(du ** 2) + np.sum(dv ** 2)) / (2 * N))
    return np.array([linf, loc, glob])
def restrict(u, v):
    return u[0::2], 0.5 * (v[0::2] + v[1::2])
if __name__ == "__main__":
    Ns = (16, 32, 64, 128, 256)
    for rho in (1.0, 10.0, 1000.0):
        for kind in ('point', 'box2', 'cv1'):
            P2, E2 = [], []
            for phi in (0.0, 1 / 3, 2 / 3):
                a = phi / 16.0
                D = {N: dofs(N, rho, a, kind) for N in Ns}; Pt = {N: dofs(N, rho, a, 'point') for N in Ns}
                dN = {N: norms(tuple(x - y for x, y in zip(D[N], restrict(*D[2 * N]))), N, a) for N in Ns[:-1]}
                eN = {N: norms(tuple(x - y for x, y in zip(D[N], Pt[N])), N, a) for N in Ns}
                for lab, T, store in (("d", dN, P2), ("E", eN, E2)):
                    for N in (32, 64):
                        with np.errstate(divide='ignore', invalid='ignore'):
                            store.append((lab, phi, N, np.log2(T[N] / T[2 * N])))
            def summ(lst, lab):
                v = np.concatenate([p for (l, ph, N, p) in lst if l == lab]) if lst else np.array([])
                return v
            dv = summ(P2, "d"); ev = summ(E2, "E")
            f = lambda v: ("p %.2f〜%.2f（中央値 %.2f）≥1.8：%d/18 ≤1.5：%d/18" % (np.nanmin(v), np.nanmax(v), np.nanmedian(v), np.sum(v >= 1.8), np.sum(v <= 1.5))) if np.all(np.isfinite(v)) else "p に 0 または非有限の量（誤差が 0）：%s" % np.round(v, 2)
            print("rho %g 写し %-5s | 格子の間の差 d_N：%s | 写しの誤差（点の値との差）：%s" % (rho, kind, f(dv), f(ev)))
