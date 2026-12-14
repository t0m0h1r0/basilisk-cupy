"""D 順 192 段 4（#482 7690872529・D の固定した読み：#518 の枝の commit 8318e1f の 482_192b_sixth_order_check.py の頭の文）の、C の自前の実装。
s55_dist.Model（配った B₂・整合する流束・補題 190-2 の閉じ方の C の構成）に、面の値 6 点・窓 ±3（縁の在るセル）・補題 192-1 の S（3〜6 次を各時刻に 0）を足した疎な版。
D の実装は使わない（式の側の読みだけ借りる）。S6 ＝ kill=(3,4,5,6)、N6 ＝ kill=()、R4 ＝ 4 点の基（窓 ±2）。"""
import math, sys
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
import s55_dist as D

W1 = {-3: 1 / 60, -2: -8 / 60, -1: 37 / 60, 0: 37 / 60, 1: -8 / 60, 2: 1 / 60}      # 面 i−½ の値の重み（節点 i + 相対）
W2 = {-2: 1 / 60, -1: -8 / 60, 0: 37 / 60, 1: 37 / 60, 2: -8 / 60, 3: 1 / 60}        # 面 i+½
W1_4 = {-2: -1 / 12, -1: 7 / 12, 0: 7 / 12, 1: -1 / 12}
W2_4 = {-1: -1 / 12, 0: 7 / 12, 1: 7 / 12, 2: -1 / 12}

class Fast6(D.Model):
    def __init__(self, N, phi, base="6pt", kill=(3, 4, 5, 6), wcells=3):
        super().__init__(N, phi, base, dband=True, dflux=True)
        self.wcells = wcells; self.kill = tuple(kill); self._c = {}
    def Ks(self, t):
        key = round(t, 15)
        if key in self._c: return self._c[key]
        N = self.N; h = self.h; F = self.Fface(t); Fi = np.roll(F, 1); idx = np.arange(N)
        w1, w2 = (W1, W2) if self.base == "6pt" else (W1_4, W2_4)
        rows, cols, vals = [], [], []
        for off in sorted(set(w1) | set(w2)):
            v = Fi * w1.get(off, 0.0) - F * w2.get(off, 0.0)
            rows.append(idx); cols.append((idx + off) % N); vals.append(v)
        mex = Fi - F
        T = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
        Kb = (T - 0.5 * sp.diags(mex)).tocsr()
        mu, dmu = self.mass(t), self.dmass(t)
        Zr, Zc, Zv = [], [], []
        for xe in self.edges(t):
            W, dd = self.window(xe); w = W.size; y = dd[W]
            Kbs = Kb[W][:, W].toarray(); Nw = 0.5 * (Kbs + Kbs.T)
            zeta = 0.5 * (dmu - mex)[W]
            qv = 0.5 * dmu[W] * y - D.U * mu[W] - (Kb @ dd)[W]
            gam = y @ qv + y @ Nw @ y
            ym = y.mean(); yc = y - ym; nrm = np.linalg.norm(yc); yh = yc / nrm
            alpha = -gam / nrm ** 2; P = alpha * np.outer(yh, yh); Sig = -Nw - P
            b = qv + Nw @ y + P @ y
            v1 = np.ones(w) / math.sqrt(w); v2 = yh; a_ = zeta / math.sqrt(w); b_ = (b - ym * zeta) / nrm; c = a_ @ v2
            Om = np.outer(a_, v1) - np.outer(v1, a_) + np.outer(b_, v2) - np.outer(v2, b_) + c * (np.outer(v1, v2) - np.outer(v2, v1))
            Z = Sig + Om
            if self.kill:                                           # 補題 192-1：S = a v₂ᵀ − v₂ aᵀ
                ycf = dd / h; ycW = ycf[W]
                tau = (Kb[W] @ ycf ** 2) + Z @ ycW ** 2 - (0.5 * dmu * ycf ** 2 - 2 * D.U / h * mu * ycf)[W]
                Bm = np.column_stack([np.ones(w), ycW]); Qm, _ = np.linalg.qr(Bm); Pq = np.eye(w) - Qm @ Qm.T
                vk = {k: Pq @ ycW ** k for k in range(2, 8)}; n2 = vk[2] @ vk[2]
                A = np.array([vk[2]] + [vk[k] for k in self.kill]); rhs = np.array([0.0] + [-(ycW ** k * tau).sum() / n2 for k in self.kill])
                a = Pq @ np.linalg.lstsq(A, rhs, rcond=None)[0]
                Z = Z + np.outer(a, vk[2]) - np.outer(vk[2], a)
            rr, cc = np.meshgrid(W, W, indexing="ij"); Zr.append(rr.ravel()); Zc.append(cc.ravel()); Zv.append(Z.ravel())
        Kt = (Kb + sp.coo_matrix((np.concatenate(Zv), (np.concatenate(Zr), np.concatenate(Zc))), shape=(N, N)).tocsr()).tocsr()
        A = (sp.diags(1.0 / mu) @ (Kt - 0.5 * sp.diags(dmu))).tocsc()
        if len(self._c) > 4: self._c.clear()
        self._c[key] = (A, Kt, mu, dmu)
        return self._c[key]

def run(N, phi, base, kill, wcells, times, rtol=1e-10, atol=1e-12, ratio=1000.0):
    D.RHO_H = ratio
    m = Fast6(N, phi, base, kill, wcells); h = m.h; T = times[-1]
    u = np.sin(2 * math.pi * m.x); ts = [0.0]
    for e0 in m.edges(0.0):
        k0 = math.floor(e0 / (0.5 * h)) + 1
        for k in range(k0, k0 + int(4 * N * T) + 5):
            t = k * 0.5 * h - e0
            if 0 < t < T: ts.append(t)
    ts = sorted(set(ts + list(times))); out = {}
    mu0 = m.mass(0.0); E0 = 0.5 * float(mu0 @ (u * u)); M0 = float(mu0.sum())
    for a_, b_ in zip(ts[:-1], ts[1:]):
        sol = solve_ivp(lambda t, y: m.Ks(t)[0] @ y, (a_, b_), u, method="Radau", jac=lambda t, y: m.Ks(t)[0], rtol=rtol, atol=atol)
        u = sol.y[:, -1]
        if not np.isfinite(u).all() or np.abs(u).max() > 1e6: raise RuntimeError("発散 N=%d φ=%.1f t=%.4f" % (N, phi, b_))
        for tt in times:
            if abs(b_ - tt) < 1e-13:
                mu = m.mass(tt); ex = np.sin(2 * math.pi * (m.x - tt)); e = u - ex
                out[tt] = {"linf": float(np.abs(e).max()), "mass": float(np.linalg.norm(np.sqrt(mu) * e) / np.linalg.norm(np.sqrt(mu) * ex)),
                           "dE": (0.5 * float(mu @ (u * u)) - E0) / E0, "msum": float(mu.sum()) / M0 - 1.0}
    return out
if __name__ == "__main__":
    import time
    t0 = time.time(); r = run(128, 0.5, "6pt", (3, 4, 5, 6), 3, [0.125]); print(r, "%.1fs" % (time.time() - t0))
