"""s55_dist.Model の K(t) を疎行列で（4 点の基）：O(N) の組み立て。結果は s55_dist の密な版と一致（s58 の道具の行：差 ≤ 1e-9）。"""
import math
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp
import s55_dist as D
class Fast(D.Model):
    def Ksparse(self, t, want_mu=False):
        N = self.N; F = self.Fface(t); Fi = np.roll(F, 1); idx = np.arange(N)
        d = {-2: -Fi / 12, -1: 7 * Fi / 12 + F / 12, 0: 7 * Fi / 12 - 7 * F / 12, 1: -Fi / 12 - 7 * F / 12, 2: F / 12}
        rows = []; cols = []; vals = []
        for off, v in d.items():
            rows.append(idx); cols.append((idx + off) % N); vals.append(v)
        mex = Fi - F
        T = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)).tocsr()
        Kb = (T - 0.5 * sp.diags(mex)).tocsr()
        mu, dmu = self.mass(t), self.dmass(t)
        Zr = []; Zc = []; Zv = []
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
            rr, cc = np.meshgrid(W, W, indexing="ij"); Zr.append(rr.ravel()); Zc.append(cc.ravel()); Zv.append(Z.ravel())
        Kt = (Kb + sp.coo_matrix((np.concatenate(Zv), (np.concatenate(Zr), np.concatenate(Zc))), shape=(N, N)).tocsr()).tocsr()
        return Kt, mu, dmu
    def rhs_sparse(self, t):
        K, mu, dmu = self.Ksparse(t)
        return (sp.diags(1.0 / mu) @ (K - 0.5 * sp.diags(dmu))).tocsc()
def run_times_fast(N, phi, times, rtol=1e-10):
    m = Fast(N, phi, "4pt"); h = m.h; T = times[-1]
    u = np.sin(2 * math.pi * m.x); ts = [0.0]
    for e0 in m.edges(0.0):
        k0 = math.floor(e0 / (0.5 * h)) + 1
        for k in range(k0, k0 + int(4 * N * T) + 5):
            t = k * 0.5 * h - e0
            if 0 < t < T: ts.append(t)
    ts = sorted(set(ts + list(times))); out = {}
    for a_, b_ in zip(ts[:-1], ts[1:]):
        sol = solve_ivp(lambda t, y: m.rhs_sparse(t) @ y, (a_, b_), u, method="Radau", jac=lambda t, y: m.rhs_sparse(t), rtol=rtol, atol=1e-12)
        u = sol.y[:, -1]
        for tt in times:
            if abs(b_ - tt) < 1e-13: out[tt] = (u.copy(), m.mass(tt), m.edges(tt)[0])
    return m, out

class Fast2(Fast):
    """RHS を、疎行列を作らずに直接（O(N)）。ヤコビアンだけ疎行列（Ksparse）。"""
    def _parts(self, t):
        N = self.N; F = self.Fface(t); Fi = np.roll(F, 1)
        mu, dmu = self.mass(t), self.dmass(t); mex = Fi - F
        return F, Fi, mu, dmu, mex
    def rhs_direct(self, t, u):
        F, Fi, mu, dmu, mex = self._parts(t); N = self.N
        um1, up1, um2, up2 = np.roll(u, 1), np.roll(u, -1), np.roll(u, 2), np.roll(u, -2)
        Tu = Fi * (7 * (um1 + u) - (um2 + up1)) / 12 - F * (7 * (u + up1) - (um1 + up2)) / 12
        Kb_u = Tu - 0.5 * mex * u
        def Kb_vec(vec):
            v1, v2, v3, v4 = np.roll(vec, 1), np.roll(vec, -1), np.roll(vec, 2), np.roll(vec, -2)
            return Fi * (7 * (v1 + vec) - (v3 + v2)) / 12 - F * (7 * (vec + v2) - (v1 + v4)) / 12 - 0.5 * mex * vec
        # 窓の閉じ方 Z
        Ku = Kb_u.copy()
        d = {-2: -Fi / 12, -1: 7 * Fi / 12 + F / 12, 0: 7 * Fi / 12 - 7 * F / 12 - 0.5 * mex, 1: -Fi / 12 - 7 * F / 12, 2: F / 12}
        for xe in self.edges(t):
            W, dd = self.window(xe); w = W.size; y = dd[W]
            Kbs = np.zeros((w, w)); pos = {int(n): k for k, n in enumerate(W)}
            for r, node in enumerate(W):
                for off, v in d.items():
                    c = int((node + off) % N)
                    if c in pos: Kbs[r, pos[c]] += v[node]
            Nw = 0.5 * (Kbs + Kbs.T); zeta = 0.5 * (dmu - mex)[W]
            Kbd = Kb_vec(dd)[W]
            qv = 0.5 * dmu[W] * y - D.U * mu[W] - Kbd
            gam = y @ qv + y @ Nw @ y
            ym = y.mean(); yc = y - ym; nrm = np.linalg.norm(yc); yh = yc / nrm
            alpha = -gam / nrm ** 2; P = alpha * np.outer(yh, yh); Sig = -Nw - P
            b = qv + Nw @ y + P @ y
            v1 = np.ones(w) / math.sqrt(w); v2 = yh; a_ = zeta / math.sqrt(w); b_ = (b - ym * zeta) / nrm; c = a_ @ v2
            Om = np.outer(a_, v1) - np.outer(v1, a_) + np.outer(b_, v2) - np.outer(v2, b_) + c * (np.outer(v1, v2) - np.outer(v2, v1))
            Ku[W] += (Sig + Om) @ u[W]
        return (Ku - 0.5 * dmu * u) / mu
def run_times_fast2(N, phi, times, rtol=1e-10, atol=1e-12):
    m = Fast2(N, phi, "4pt"); h = m.h; T = times[-1]
    u = np.sin(2 * math.pi * m.x); ts = [0.0]
    for e0 in m.edges(0.0):
        k0 = math.floor(e0 / (0.5 * h)) + 1
        for k in range(k0, k0 + int(4 * N * T) + 5):
            t = k * 0.5 * h - e0
            if 0 < t < T: ts.append(t)
    ts = sorted(set(ts + list(times))); out = {}
    for a_, b_ in zip(ts[:-1], ts[1:]):
        sol = solve_ivp(m.rhs_direct, (a_, b_), u, method="Radau", jac=lambda t, y: m.rhs_sparse(t), rtol=rtol, atol=atol)
        u = sol.y[:, -1]
        for tt in times:
            if abs(b_ - tt) < 1e-13: out[tt] = (u.copy(), m.mass(tt), m.edges(tt)[0])
    return m, out
