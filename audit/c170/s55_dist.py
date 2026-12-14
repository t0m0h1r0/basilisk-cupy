"""B 7684506249：D の順 190b の (a)(c) の、C の自前の実装（読み方は s55_prereg.md）。配った質量（B₂）＋ 補題 190-2 の構成（C が拘束から導いた閉じ方）。"""
import math, sys
import numpy as np
from scipy.integrate import solve_ivp
RHO_H, U = 1000.0, 1.0
def _ccd_w(K=45, n=256):
    sys.path.insert(0, '../..')
    from basilisk_cupy.discretization.ccd import ccd_matrices, PERIODIC
    D1 = np.asarray(ccd_matrices(n, 1.0, PERIODIC, PERIODIC)[0], float)[n // 2]
    r = {k: D1[(n // 2 + k) % n] for k in range(-K, K + 1)}
    return {s_: sum(r[k] for k in range(s_, K + 1)) for s_ in range(-K + 1, K + 1)}
try:
    _CCD_W = _ccd_w()
except Exception:
    _CCD_W = {}
def width_cells(N):
    return 5.5 * N / 16 if (5.5 * N / 16) % 1 == 0.5 else math.floor(5.5 * N / 16) + 0.5
def b2(z):
    a = np.abs(z); return np.where(a <= 0.5, 0.75 - a * a, np.where(a <= 1.5, 0.5 * (1.5 - a) ** 2, 0.0))
def cum(z):
    z = np.asarray(z, float)
    return np.where(z <= -1.5, 0.0, np.where(z <= -0.5, (z + 1.5) ** 3 / 6, np.where(z <= 0.5, 1 / 6 + 0.75 * (z + 0.5) - (z ** 3 + 0.125) / 3, np.where(z <= 1.5, 1 - (1.5 - z) ** 3 / 6, 1.0))))
class Model:
    def __init__(self, N, phi, base, dband=False, dflux=False, wwin=2.0):
        self.N, self.h, self.phi, self.base = N, 1.0 / N, phi, base
        self.dband, self.dflux, self.wwin = dband, dflux, wwin
        self.W = (5.0 * N / 16 + 0.5) if dband else width_cells(N); self.x = np.arange(N) / N
    def edges(self, t):
        xb = ((self.N / 8 + self.phi) if self.dband else (self.N // 4 + self.phi)) * self.h + U * t; return xb, xb + self.W * self.h
    def mass(self, t):
        h = self.h; xb, xf = self.edges(t); mu = np.full(self.N, h)
        for k in range(int(math.floor(xb)) - 1, int(math.floor(xf)) + 3):
            mu = mu + (RHO_H - 1.0) * h * (cum((xf - self.x - k) / h) - cum((xb - self.x - k) / h))
        return mu
    def dmass(self, t):
        h = self.h; xb, xf = self.edges(t); d = np.zeros(self.N)
        for k in range(int(math.floor(xb)) - 1, int(math.floor(xf)) + 3):
            d = d + (RHO_H - 1.0) * U * (b2((xf - self.x - k) / h) - b2((xb - self.x - k) / h))
        return d
    def Fface(self, t):
        """面 i+½ ＝ x_i + h/2 の流束。dflux：配った質量と整合する流束（F̃_{i+½} ＝ ρ_l U − Σ_{k≤i} μ_k′）。"""
        if self.dflux:
            dmu = self.dmass(t); xb0 = self.edges(t)[0]; ks = int(math.floor(xb0 / self.h)) - 6
            F = np.zeros(self.N); acc = 0.0
            for j in range(self.N):
                k = (ks + j) % self.N; acc += dmu[k]; F[k] = 1.0 * U - acc
            return F
        xb, xf = self.edges(t); xfc = self.x + self.h / 2; inb = np.zeros(self.N, bool)
        for k in range(int(math.floor(xb)) - 1, int(math.floor(xf)) + 3): inb |= (xfc > xb - k) & (xfc < xf - k)
        return np.where(inb, RHO_H, 1.0) * U
    def Tbase(self, t):
        N = self.N; F = self.Fface(t); Fi = np.roll(F, 1); T = np.zeros((N, N)); idx = np.arange(N)
        def facew(i):                       # 面 i+½ の値の重み（長さ N）
            v = np.zeros(N)
            if self.base == "2pt": v[i % N] += 0.5; v[(i + 1) % N] += 0.5
            elif self.base == "ccd":      # CCD の D₁ から導いた面の値（流束の形）：I_{j+½} − I_{j−½} = (D₁u)_j、w_s = Σ_{k≥s} r_k（s ＝ 節点 − i）
                for s_, w_ in _CCD_W.items(): v[(i + s_) % N] += w_
            elif self.base == "6pt":      # 面の値 6 点（D 順 192 段 1：[37(uL+uR) − 8(uL−1+uR+1) + (uL−2+uR+2)]/60）
                v[i % N] += 37 / 60; v[(i + 1) % N] += 37 / 60; v[(i - 1) % N] -= 8 / 60; v[(i + 2) % N] -= 8 / 60
                v[(i - 2) % N] += 1 / 60; v[(i + 3) % N] += 1 / 60
            else: v[i % N] += 7 / 12; v[(i + 1) % N] += 7 / 12; v[(i - 1) % N] -= 1 / 12; v[(i + 2) % N] -= 1 / 12
            return v
        for i in range(N): T[i] = Fi[i] * facew(i - 1) - F[i] * facew(i)
        return T, Fi - F          # T と m'_ex ＝ F_{i−½} − F_{i+½}
    def window(self, xe):
        """縁 xe から ±2 節点（|x_i − xe| ≤ 2h、周期の最短距離）の節点の番号と、y_i ＝ x_i − xe（最短距離）。"""
        d = self.x - xe; d = (d + 0.5) % 1.0 - 0.5
        if getattr(self, "wcells", None) is not None:     # D 順 192 の数え方：縁の在るセル（最も近い節点）± wcells（2 wcells + 1 セル）
            k = int(np.argmin(np.abs(d)))
            return np.array([(k + j) % self.N for j in range(-self.wcells, self.wcells + 1)]), d
        W = np.where(np.abs(d) <= self.wwin * self.h + 1e-12)[0]
        return W, d
    def K(self, t, diag=False):
        N = self.N; T, mex = self.Tbase(t); Kb = T - 0.5 * np.diag(mex)
        mu, dmu = self.mass(t), self.dmass(t); Ktot = Kb.copy(); info = []
        Ssym = 0.5 * (Kb + Kb.T)
        for xe in self.edges(t):
            W, d = self.window(xe); w = W.size; y = d[W]; yfull = d
            zeta = 0.5 * (dmu - mex)[W]
            qv = 0.5 * dmu[W] * y - U * mu[W] - (Kb @ yfull)[W]          # q ＝ ½μ′y ＋ μy′ − K_b y（y′ ＝ −U）
            Nw = Ssym[np.ix_(W, W)]
            gam = y @ qv + y @ Nw @ y
            ym = y.mean(); yc = y - ym; nrm = np.linalg.norm(yc); yh = yc / nrm
            alpha = -gam / nrm ** 2
            P = alpha * np.outer(yh, yh)
            Sig = -Nw - P
            b = qv + Nw @ y + P @ y
            v1 = np.ones(w) / math.sqrt(w); v2 = yh
            a_ = zeta / math.sqrt(w); b_ = (b - ym * zeta) / nrm
            c = a_ @ v2
            Om = np.outer(a_, v1) - np.outer(v1, a_) + np.outer(b_, v2) - np.outer(v2, b_) + c * (np.outer(v1, v2) - np.outer(v2, v1))
            Z = Sig + Om
            if getattr(self, 'rand_delta', None) is not None:      # 別の閉じ方：Δ ＝ P_⊥ S P_⊥（S 乱数の歪対称・P_⊥ ＝ 1 と y に直交する射影）：sym(K)＝0・H3・運動量を保つ
                rng = np.random.default_rng(self.rand_delta + w)
                B_ = np.column_stack([np.ones(w), y]); Qm, _ = np.linalg.qr(B_); Pp = np.eye(w) - Qm @ Qm.T
                Sk = rng.normal(size=(w, w)); Sk = Sk - Sk.T
                Z = Z + self.delta_scale * (Pp @ Sk @ Pp)
            Ktot[np.ix_(W, W)] += Z
            if getattr(self, "zeromom", None):     # D 順 192 補題 192-1：S = a v₂ᵀ − v₂ aᵀ（a ∈ Q = {1, y}⊥・a·v₂ = 0・a·v_k = −m_k⁰/‖v₂‖²）で m_k（k ∈ zeromom）を各時刻に 0 に
                hh = self.h; ycf = d / hh; ycW = ycf[W]
                tau = (Ktot @ ycf ** 2)[W] - (0.5 * dmu * ycf ** 2 - 2 * U / hh * mu * ycf)[W]
                Bm = np.column_stack([np.ones(w), ycW]); Qm, _ = np.linalg.qr(Bm); Pq = np.eye(w) - Qm @ Qm.T
                vk = {k: Pq @ ycW ** k for k in range(2, 8)}
                ks = list(self.zeromom); n2 = vk[2] @ vk[2]
                A = np.array([vk[2]] + [vk[k] for k in ks]); rhs = np.array([0.0] + [-(ycW ** k * tau).sum() / n2 for k in ks])
                a = np.linalg.lstsq(A, rhs, rcond=None)[0]; a = Pq @ a
                Ktot[np.ix_(W, W)] += np.outer(a, vk[2]) - np.outer(vk[2], a)
            info.append(dict(W=W, gam=gam, comp=(1.0 @ qv if False else qv.sum() + zeta @ y, y @ b)))
        if diag: return Ktot, mu, dmu, mex, info, Kb
        return Ktot, mu, dmu
    def rhs_matrix(self, t):
        K, mu, dmu = self.K(t)
        return (K - 0.5 * np.diag(dmu)) / mu[:, None]
def run_times(N, phi, base, times, rtol=1e-10, dband=False, dflux=False, wwin=2.0):
    """時刻の列 times（昇順）での (u, μ, 位置) を返す。"""
    m = Model(N, phi, base, dband, dflux, wwin); h = m.h; T = times[-1]
    u = np.sin(2 * math.pi * m.x); ts = [0.0]
    for e0 in m.edges(0.0):
        k0 = math.floor(e0 / (0.5 * h)) + 1
        for k in range(k0, k0 + int(4 * N * T) + 5):
            t = k * 0.5 * h - e0
            if 0 < t < T: ts.append(t)
    ts = sorted(set(ts + list(times)))
    out = {}
    for a_, b_ in zip(ts[:-1], ts[1:]):
        sol = solve_ivp(lambda t, y: m.rhs_matrix(t) @ y, (a_, b_), u, method='Radau', jac=lambda t, y: m.rhs_matrix(t), rtol=rtol, atol=1e-12)
        u = sol.y[:, -1]
        for tt in times:
            if abs(b_ - tt) < 1e-13: out[tt] = (u.copy(), m.mass(tt), m.edges(tt)[0])
    return m, out


def run(N, phi, base, T=1.0 / 8, rtol=1e-10, dband=False, dflux=False, wwin=2.0):
    m = Model(N, phi, base, dband, dflux, wwin); h = m.h
    u = np.sin(2 * math.pi * m.x)
    ev = set()
    for e0 in (m.edges(0.0)[0], m.edges(0.0)[1]):
        for j in range(0, 4 * N):
            t = (j * 0.5 * h - (e0 % (0.5 * h)) + 0.5 * h * 0) if False else None
    # 縁 e(t) ＝ e0 ＋ t が、0.5 h の倍数を通る時刻
    ts = [0.0]
    for e0 in m.edges(0.0):
        k0 = math.floor(e0 / (0.5 * h)) + 1
        for k in range(k0, k0 + int(4 * N * T) + 3):
            t = k * 0.5 * h - e0
            if 0 < t < T: ts.append(t)
    ts = sorted(set(ts)) + [T]
    E0 = 0.5 * np.sum(m.mass(0.0) * u * u)
    for a_, b_ in zip(ts[:-1], ts[1:]):
        tm = 0.5 * (a_ + b_)
        sol = solve_ivp(lambda t, y: m.rhs_matrix(t) @ y, (a_, b_), u, method="Radau", jac=lambda t, y: m.rhs_matrix(t), rtol=rtol, atol=1e-12)
        u = sol.y[:, -1]
    muT = m.mass(T); e = u - np.sin(2 * math.pi * (m.x - T))
    ET = 0.5 * np.sum(muT * u * u)
    return math.sqrt(np.sum(muT * e * e) / np.sum(muT)), np.abs(e).max(), (ET - E0) / E0, u
