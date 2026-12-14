"""反例の探索（B 7684118436）：2 点の基（c ＝ 1/8）のまま、縁の近くの行が 1 次の場に厳密（H3）・一様な場と運動量を保つ・sym(K) ⪯ 0 の閉じ方が、小さい例で作れるか。
窓 W（7 節点）の中の行列 X（成分は自由）を、アフィンの拘束（H3・運動量）の下で動かし、sym(K_WW) の最大固有値を最小にする（凸）：最小値が 0 以下なら閉じ方が在る・正なら無い。
前の縁・厳密な重なりの質量（重心の読み）・ρ_h/ρ_l ＝ 10（または 1e3）。基の外の行は 2 点の流束の形。"""
import math, sys
import numpy as np
from scipy.optimize import minimize
import s54_gamma190 as G
U = 1.0
def build(xs, kind, base):
    RH, RL = G.RH, G.RL
    nodes = list(range(int(math.floor(xs)) - 3 + 0, int(math.floor(xs)) + 4))      # 窓 W：7 節点
    pad = 2 if base == '4pt' else 1
    ext = [nodes[0] - k for k in range(pad, 0, -1)] + nodes + [nodes[-1] + k for k in range(1, pad + 1)]                                # 外の隣
    dt = 1e-5
    def mx(t):
        return G.masses(xs + U * t, kind, ext)
    mu0, xi0 = mx(0.0); mup, xip = mx(dt); mum, xim = mx(-dt)
    mud = (mup - mum) / (2 * dt); xid = (xip - xim) / (2 * dt)
    n = len(ext); X = xs
    y = xi0 - X                                                                  # 全節点（外の隣は ξ ＝ x_i）
    # 基の T（流束の形・2 点）：(T u)_i ＝ ½F_{i−½}(u_{i−1} + u_i) − ½F_{i+½}(u_i + u_{i+1})
    def F(face_pos): return (RH if face_pos < xs else RL) * U
    T = np.zeros((n, n))
    def face_w(a, f):
        # 面 f（節点 a と a+1 の間）の値の重み（長さ n のベクトル）
        v = np.zeros(n)
        if base == '2pt':
            v[a] += 0.5; v[a + 1] += 0.5
        else:
            v[a] += 7 / 12; v[a + 1] += 7 / 12; v[a - 1] -= 1 / 12; v[a + 2] -= 1 / 12
        return v
    for a in range(pad, n - pad):
        i = ext[a]; Fm, Fp = F(i - 0.5), F(i + 0.5)
        T[a] += Fm * face_w(a - 1, 0) - Fp * face_w(a, 0)
    W = list(range(pad, n - pad)); w = len(W)
    t1 = mud[W]; ty = mud[W] * y[W] + mu0[W] * (xid[W] - U)
    r1 = t1 - T[np.ix_(W, range(n))] @ np.ones(n); ry = ty - T[np.ix_(W, range(n))] @ y
    return dict(T=T, W=W, w=w, mu=mu0, mud=mud, y=y, r1=r1, ry=ry, ext=ext)
def solve_min(d, beta=300.0):
    w = d["w"]; W = d["W"]; yW = d["y"][W]
    # X（w×w）の拘束：X 1 ＝ r1・X yW ＝ ry・1ᵀX ＝ 0。未知数 w²。拘束を行列にして、零空間を取る
    rows = []; rhs = []
    for i in range(w):
        e = np.zeros((w, w)); e[i, :] = 1.0; rows.append(e.ravel()); rhs.append(d["r1"][i])
        e = np.zeros((w, w)); e[i, :] = yW; rows.append(e.ravel()); rhs.append(d["ry"][i])
    for j in range(w):
        e = np.zeros((w, w)); e[:, j] = 1.0; rows.append(e.ravel()); rhs.append(0.0)
    A = np.array(rows); b = np.array(rhs)
    x0, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = np.linalg.norm(A @ x0 - b)
    u_, s_, vt = np.linalg.svd(A); rank = int((s_ > 1e-10).sum()); Nsp = vt[rank:].T          # 零空間
    TWW = d["T"][np.ix_(W, W)]
    def Kmat(p):
        X = (x0 + Nsp @ p).reshape(w, w)
        return TWW + X - 0.5 * np.diag(d["mud"][W])
    def f(p):
        S = 0.5 * (Kmat(p) + Kmat(p).T); ev = np.linalg.eigvalsh(S)
        m = ev.max(); return m + math.log(np.exp(beta * (ev - m)).sum()) / beta
    p = np.zeros(Nsp.shape[1]); best = f(p)
    for it in range(6):
        res = minimize(f, p, method="BFGS", options={"gtol": 1e-10, "maxiter": 4000}); p = res.x
        beta *= 2
        def f(p, beta=beta):
            S = 0.5 * (Kmat(p) + Kmat(p).T); ev = np.linalg.eigvalsh(S); m = ev.max(); return m + math.log(np.exp(beta * (ev - m)).sum()) / beta
    S = 0.5 * (Kmat(p) + Kmat(p).T); lam = np.linalg.eigvalsh(S).max()
    return lam, resid, Nsp.shape[1], rank
if __name__ == "__main__":
    for rh in (10.0, 1000.0):
        G.RH, G.RL = rh, 1.0
        for kind, base, c in (("exact", "4pt", 1 / 24), ("b2", "4pt", 1 / 24), ("hat", "4pt", 1 / 24)):
            for th in (0.1, 0.5, 0.9):
                xs = 9.5 + th
                gam, a0, a1 = G.gamma(xs, kind, c)
                d = build(xs, kind, base)
                lam, resid, dim, rank = solve_min(d)
                print("ρ_h/ρ_l=%g %s・%s・θ=%.1f：γ(式の値)＝%+.3e・拘束の整合 ‖残り‖＝%.1e・自由度 %d・sym(K) の最大固有値の最小値 ＝ %+.3e  → %s" % (rh, kind, base, th, gam, resid, dim, lam, "閉じ方が在る（≤ 1e-9）" if lam < 1e-9 else "無い（> 0）"), flush=True)
