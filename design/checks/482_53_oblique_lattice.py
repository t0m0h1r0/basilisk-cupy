"""#482 順 53：T2 の配置（斜めの 2 層のずり流れ + 並進。`cases/r0_shear.py` の `Shear(n=(1, 2), U=(1.0, 0.37))`、粘度は一様）を、1 次元の格子に帰着した模型。
門つき（`_template.entry`）。**D の小さい模型で、試作ではない。**

帰着【証】
  解も、密度も、z = x + 2y だけの関数。N × N の周期の MAC の格子は、(i, j) → (i + 2, j − 1) の並進で不変なので、どの量も m = i + 2j（mod N）だけの関数になる。
  セル (i, j) は z ∈ [m h, (m + 3) h]、u の面（セルの左）は z ∈ [m h, (m + 2) h]、v の面（セルの下）は z ∈ [m h, (m + 1) h]。
  発散（セル m）= [u_{m+1} − u_m + v_{m+2} − v_m]/h、勾配 G = −Dᵀ、5 点のラプラシアンは m ± 1・m ± 2。**圧力・動く質量・斜めの切れ方を、そのまま持つ。**
  セルの質量は、z の向きに「幅 h の箱 ⊗ 幅 2h の箱」で平均した密度（厳密）：界面は**セルの角から入る**ので、質量は時間の 2 次で立ち上がる（格子にそろった界面では 1 次）。

試作と同じ段の構造であること（最初の 1 行。`prototypes/mac_v3/s1v3.py` の `step`、`p1b.py` の `transport_step`、`mac_v2/tp.py` の `StageSolver.solve`）
  粘性と圧力は**連成の段**（(M/θ + K)U + Gp = (M/θ)r、DU = 0。予測 1 回・土台 1 回・補正 2 回）、輸送は**分けて 1 回**（予測と補正の間）。この模型も同じ（下の `step_p1c`）。
  違う所：(1) 運ぶ流束は、一様な並進 U だけ（ずりの成分が自分を運ぶ分を落とした線形化）。(2) 体積率・質量の流束は、平らな界面の厳密な値（試作は PLIC）。
        (3) 向きごとの掃引は、毎ステップ x → y の順。(4) 面の質量 = 両隣のセルの平均、運ぶ値は帯の面で提供側・内部の面で K-A（`ka.py` の式と集合の決め方）。

輸送の選び方
  KA1：試作の形（1 ステップ。帯は提供側の値、内部は K-A）、 D1：全ての面で提供側の値、
  KAf：同じ式を、**刻みに依らない固定の小さいステップ** δ = T/(148·2^6) の積にした物（集合も小さいステップごとに取る）。輸送の流れが刻みに依らないので、
       逐次の差には、輸送の 1 ステップの時間の誤差が入らない（形・係数の時刻・分け方の誤差だけが残る）。
       （最初の形〔1 ステップを 16 に分ける〕は、Δt の 1 次の項が 1/16 だけ残り、道具の行 T3 が 3.39・2.98 で外れたので、この形に替えた。）
形（`482_46a` と同じ記号）：P1c（試作）、P1b、R2（対称な鎖）、R2c。
読む量：同じ格子で刻みを半分にした時の、逐次の差 d_k = ‖u(τ_k) − u(τ_{k+1})‖（領域ごとの 2 乗平均：重い相の内部・軽い相の内部・帯。帯 = K-A の「内部」でない面）、比 d_k/d_{k+1}。
  刻みは試作の列：τ_k = T/(148·2^k)、T = 1/(U_x + 2U_y)。クーラン数 C = V τ N（V = 0.778：法線の向きの速さ）。s₁ = r C、s₂ = r C²/(2 n̂_x n̂_y) = r C²/0.8。

2 段の実行
  1 段目 `--tools`
    (T1) 幾何：掃引の後のセルの質量 = 厳密な平均（1e-13）。面の質量の更新 = 両隣のセルの平均（1e-13）。流出 ≤ 質量。
    (T2) 輸送：一様な場を変えない（1e-13）、運動量 Σ m′q′ = Σ m q（1e-13。KA1・D1）。段：D·𝒮 = 0（1e-10）、一様な場を変えない、Σ M U = Σ M r（1e-12）。
    (T3) 答えの分かっている行：密度比 1・輸送 KAf で、P1c の逐次の差の比（N = 32、k = 0〜3、t = T/4）が [3.6, 4.4]（単相の P1c は 2 次：`482_46a`）。
    (T4) 試作の記録との突き合わせ：密度比 1000・N = 64・P1c・KA1・t = T で、重い相の内部と帯の比（k = 0〜3 の 2 つずつ）が [1.6, 2.5]
         （記録：`docs/figures/v5c_t2_n128.json` の `T2.regions.*.differences["64"]`：重い相の内部 3.70e-4・1.92e-4・9.17e-5〔比 1.93・2.09〕、帯 7.18e-4・3.65e-4・1.76e-4〔比 1.97・2.07〕）。
         差の大きさは、正規化が違うので比べない（記録するだけ）。
    (S1 感度) Δt の 1 次の項が見える事：密度比 1・P1c で、輸送を KAf から KA1 に替える（1 ステップの輸送の誤差を入れる）と、比（N = 32、k = 0〜3、t = T/4）が 3 以下に下がる。
    (T5) 通し（値は出さない）：読む行の全ての組を、小さい大きさで。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。13 秒）
    経過：1 回目は 3 行が外れ（始めの場の射影の θ の向きの誤り、密度比 1 で領域が空、小さい刻みでの流束の式の桁落ち〔運動量 1.4e-11〕）。直した 2 回目は T3 が外れ（上の KAf の注）。3 回目：
    (T1) 幾何：掃引の後の質量と厳密な平均の差 2.8e-14、流出 ≤ 質量 True  当たり
    (T2) 輸送（一様・運動量）2.1e-14、段（発散・一様・運動量）2.1e-15  当たり
    (T3) 密度比 1・KAf・P1c の比 4.00・4.00  当たり
    (T4) 密度比 1000・N = 64・P1c・KA1：重い相の内部 差 2.26e-04・1.17e-04・5.71e-05（比 1.92・2.05） ｜ 軽い相の内部 差 1.74e-04・8.21e-05・4.25e-05（比 2.12・1.93） ｜ 帯 差 2.88e-04・1.38e-04・6.83e-05（比 2.08・2.02）  当たり
    (S1 感度) 密度比 1・P1c：輸送を KA1 に替えた時の比 2.24・2.13（KAf では上の T3）  当たり
    (T5) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (S1 感度) 当たり  (T5) 当たり
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

import numpy as np  # noqa: E402
from scipy.linalg import lu_factor, lu_solve  # noqa: E402

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)
CC = (1.0 - GAMMA) / GAMMA
ALPHA, WID = 0.25, 0.5
UX, UY = 1.0, 0.37
W = UX + 2.0 * UY                               # z の向きの速さ
T_PER = 1.0 / W
VN = W / math.sqrt(5.0)                         # 法線の向きの速さ（0.778）
MU = 1e-2
M0 = 148
KF = 6
DELTA_F = T_PER / (M0 * 2**KF)                  # KAf の小さいステップ（k ≤ 6 の刻みは、その整数倍）


def H1(s):
    s = np.asarray(s, float)
    n = np.floor(s)
    return n * WID + np.clip(s - n - ALPHA, 0.0, WID)


def H2(s):
    s = np.asarray(s, float)
    n = np.floor(s)
    f = s - n
    g1 = np.where(f < ALPHA, 0.0, np.where(f < ALPHA + WID, 0.5 * (f - ALPHA) ** 2, 0.5 * WID**2 + WID * (f - ALPHA - WID)))
    g11 = 0.5 * WID**2 + WID * (1.0 - ALPHA - WID)
    return WID * n * (n - 1) / 2.0 + n * g11 + n * WID * f + g1


class Lattice:
    def __init__(self, N, ratio, mu=MU):
        self.N, self.h = N, 1.0 / N
        self.r1, self.r2 = 1.0, 1.0 / ratio
        self.mu = mu
        self.m = np.arange(N)
        self.eye = np.eye(N)
        h = self.h
        sh = lambda k: np.roll(self.eye, k, axis=1)                    # noqa: E731  (sh(k) x)_m = x_{m+k}
        self.Dm = np.hstack([(sh(1) - self.eye) / h, (sh(2) - self.eye) / h])     # 発散（N × 2N）
        self.Gm = -self.Dm.T
        lap = (sh(1) + sh(-1) + sh(2) + sh(-2) - 4.0 * self.eye) / h**2
        Z = np.zeros((N, N))
        self.K = -mu * np.block([[lap, Z], [Z, lap]])
        self._lu = {}

    # --- 幾何（d：界面の z の向きのずれ） ---
    def rho(self, frac):
        return self.r2 + (self.r1 - self.r2) * frac

    def cell_rho(self, d):
        z0 = self.m * self.h - d
        h = self.h
        return self.rho((H2(z0 + 3 * h) - H2(z0 + h) - H2(z0 + 2 * h) + H2(z0)) / (2 * h * h))

    def face_rho(self, rc):
        return 0.5 * (np.roll(rc, 1) + rc), 0.5 * (np.roll(rc, 2) + rc)       # u_m：セル m − 1・m、v_m：セル m − 2・m

    def _line(self, a, w):
        return (H1(a + w) - H1(a)) / w

    def _line_avg(self, a, w, dz):
        """線の密度の割合 L(a′)（幅 w の線分）の、a′ ∈ [a − dz, a] の平均。L は区分的に 1 次なので、折れの点で分けた台形が厳密（小さい dz でも桁落ちしない）。"""
        if dz == 0.0:
            return self._line(a, w)
        lo = a - dz
        pts = [lo, a]
        for c in (ALPHA, ALPHA + WID, ALPHA - w, ALPHA + WID - w):
            b = lo + np.mod(c - lo, 1.0)                                 # lo 以上で最も近い折れの点
            pts.append(np.minimum(b, a))
        P = np.sort(np.stack(pts), axis=0)
        Lv = self._line(P, w)
        return (0.5 * (Lv[1:] + Lv[:-1]) * np.diff(P, axis=0)).sum(0) / dz

    def flux_x(self, d, dz):
        """x の掃引（z のずれ dz）の間に、セル m の左の面を通る質量 ÷ (h²·C_x)。dz = 0：その時刻の線の密度。"""
        return self.rho(self._line_avg(self.m * self.h - d, 2 * self.h, dz))

    def flux_y(self, d, dz):
        return self.rho(self._line_avg(self.m * self.h - d, self.h, dz))

    def masks(self, d):
        rc = self.cell_rho(d)
        un = np.ones(self.N, bool)
        for k in range(-3, 4):
            un &= np.abs(np.roll(rc, -k) - rc) <= 1e-12 * np.abs(rc)
        return un & np.roll(un, 1), un & np.roll(un, 2), rc              # int_u、int_v

    # --- 輸送 ---
    @staticmethod
    def _carry(q, sig, C, Iq, mode, rate=False):
        """面（提供側 m − σ と受ける側 m の間）の運ぶ値。mode："KA"（帯は提供側）か "D"。"""
        qG, qU = np.roll(q, sig), np.roll(q, 2 * sig)
        if mode == "D":
            return qG
        inter = Iq & np.roll(Iq, sig) & np.roll(Iq, 2 * sig)
        a, b = q - qG, qG - qU
        delta = (2.0 * a + b) / 6.0 if rate else (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)
        return qG + np.where(inter, delta, 0.0)

    def _sweep(self, u, v, d, tau, axis, Iu, Iv, mode):
        h = self.h
        if axis == 0:
            C, dz, sig = UX * tau / h, UX * tau, 1
            F = C * self.flux_x(d, dz)
            Pu = 0.5 * (np.roll(F, 1) + F)                               # u の体積 m に入る流束（セル m − 1 の中心）
            Pv = 0.5 * (np.roll(F, 2) + F)                               # v の体積 m に入る流束
        else:
            C, dz, sig = UY * tau / h, 2.0 * UY * tau, 2
            F = C * self.flux_y(d, dz)
            Pu = 0.5 * (np.roll(F, 1) + F)
            Pv = 0.5 * (np.roll(F, 2) + F)
        mu0, mv0 = self.face_rho(self.cell_rho(d))
        out = []
        for q, Pq, m0, Iq in ((u, Pu, mu0, Iu), (v, Pv, mv0, Iv)):
            c_in = self._carry(q, sig, C, Iq, mode)
            Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
            out.append((m0 * q - Po * c_out + Pq * c_in) / (m0 - Po + Pq))    # 分母 = 流束で更新した質量（厳密な平均と丸めで同じ：T1）
        return out[0], out[1], d + dz

    def transport(self, u, v, d, tau, mode):
        """mode：KA1・D1（1 ステップ。集合はステップの始めの配置から）、KAf（固定の小さいステップ δ の積。集合は小さいステップごと）。"""
        md = "D" if mode == "D1" else "KA"
        if mode == "KAf":
            nsub = int(round(tau / DELTA_F))
            assert nsub >= 1 and abs(nsub * DELTA_F - tau) <= 1e-12 * tau, (tau, DELTA_F)
        else:
            nsub = 1
        Iu, Iv, _ = self.masks(d)
        for _ in range(nsub):
            if mode == "KAf":
                Iu, Iv, _ = self.masks(d)
            u, v, d = self._sweep(u, v, d, tau / nsub, 0, Iu, Iv, md)
            u, v, d = self._sweep(u, v, d, tau / nsub, 1, Iu, Iv, md)
        return u, v, d

    def rate(self, u, v, d, mode):
        """予測の段の輸送の率（試作の `advect_rate_T` の形：−Δ(流束 × 運ぶ値) + q Δ(流束)、を面の質量で割る）。"""
        Iu, Iv, rc = self.masks(d)
        mu0, mv0 = self.face_rho(rc)
        md = "D" if mode == "D1" else "KA"
        au, av = np.zeros(self.N), np.zeros(self.N)
        for axis, sig in ((0, 1), (1, 2)):
            F = (UX * self.flux_x(d, 0.0) if axis == 0 else UY * self.flux_y(d, 0.0)) / self.h
            Pu, Pv = 0.5 * (np.roll(F, 1) + F), 0.5 * (np.roll(F, 2) + F)
            for q, Pq, acc, Iq in ((u, Pu, au, Iu), (v, Pv, av, Iv)):
                c_in = self._carry(q, sig, 0.0, Iq, md, rate=True)
                Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
                acc += -(Po * c_out - Pq * c_in) + q * (Po - Pq)
        return au / mu0, av / mv0

    # --- 連成の段 ---
    def _kkt(self, d, theta):
        key = (round(d, 13), round(theta, 15))
        if key not in self._lu:
            if len(self._lu) > 8:
                self._lu.clear()
            N = self.N
            mu0, mv0 = self.face_rho(self.cell_rho(d))
            Mv = np.concatenate([mu0, mv0])
            A = np.zeros((3 * N + 1, 3 * N + 1))
            A[:2 * N, :2 * N] = np.diag(Mv / theta) + self.K
            A[:2 * N, 2 * N:3 * N] = self.Gm
            A[2 * N:3 * N, :2 * N] = self.Dm
            A[2 * N:3 * N, 3 * N] = 1.0
            A[3 * N, 2 * N:3 * N] = 1.0
            self._lu[key] = (lu_factor(A), Mv)
        return self._lu[key]

    def stage(self, x, d, theta):
        lu, Mv = self._kkt(d, theta)
        N = self.N
        b = np.zeros(3 * N + 1)
        b[:2 * N] = Mv / theta * x
        s = lu_solve(lu, b)
        return s[:2 * N], s[2 * N:3 * N]

    def sdirk(self, x, d, s):
        U1, _ = self.stage(x, d, GAMMA * s)
        U2, _ = self.stage(x + CC * (U1 - x), d, GAMMA * s)
        return U2

    def corr(self, x, a, d1, tau):
        U1, _ = self.stage(x + GAMMA * tau * a, d1, GAMMA * tau)
        k1 = (U1 - x) / (GAMMA * tau)
        U2, _ = self.stage(x + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * a, d1, GAMMA * tau)
        return U2

    def step(self, form, x, d, tau, tmode):
        N = self.N
        Mv0 = np.concatenate(self.face_rho(self.cell_rho(d)))

        def T(y):
            u1, v1, d1 = self.transport(y[:N], y[N:], d, tau, tmode)
            return np.concatenate([u1, v1]), d1

        def gp():
            ac = np.concatenate(self.rate(x[:N], x[N:], d, tmode))
            _, pP = self.stage(x + 0.5 * tau * ac, d, 0.5 * tau)
            ub, pb = self.stage(x, d, 0.5 * tau)
            return ub, 0.5 * tau * (self.Gm @ (pP - pb)) / Mv0

        if form in ("P1c", "P1b"):
            if form == "P1c":
                ub, g = gp()
                ud = ub - g
            else:
                ud, _ = self.stage(x, d, 0.5 * tau)
            Tu, d1 = T(ud)
            Mv1 = np.concatenate(self.face_rho(self.cell_rho(d1)))
            us = Tu + (Mv0 / Mv1) * (x - ud)
            return self.corr(x, (us - x) / tau, d1, tau), d1
        if form in ("R2", "R2c"):
            u1 = self.sdirk(x, d, 0.5 * tau)
            if form == "R2c":
                u1 = u1 - gp()[1]
            Tu, d1 = T(u1)
            return self.sdirk(Tu, d1, 0.5 * tau), d1
        raise ValueError(form)

    # --- 始めの場と、走らせ方 ---
    def initial(self, ratio):
        from cases.r0_shear import Shear
        ex = Shear(n=(1, 2), U=(UX, UY), rho=(1.0, 1.0 / ratio), mu=(self.mu, self.mu))
        zu, zv = (self.m + 1.0) * self.h, (self.m + 0.5) * self.h
        s5 = math.sqrt(5.0)
        x = np.concatenate([-2.0 / s5 * np.asarray(ex.w_at(zu, 0.0)), 1.0 / s5 * np.asarray(ex.w_at(zv, 0.0))])
        x, _ = self.stage(x, 0.0, 1e-9)                                  # 質量で直交する射影（θ → 0。離散の発散を 0 に）
        return x

    def run(self, form, k, tmode, x0, frac=1.0):
        ns = int(round(M0 * 2**k * frac))
        tau = T_PER * frac / ns
        x, d = x0.copy(), 0.0
        for _ in range(ns):
            x, d = self.step(form, x, d, tau, tmode)
        return x, d

    def regions(self, d):
        Iu, Iv, rc = self.masks(d)
        mu0, mv0 = self.face_rho(rc)
        if self.r1 == self.r2:
            return {"全て": np.ones(2 * self.N, bool)}
        heavy = np.concatenate([Iu & (mu0 > 0.5 * (self.r1 + self.r2)), Iv & (mv0 > 0.5 * (self.r1 + self.r2))])
        light = np.concatenate([Iu & (mu0 < 0.5 * (self.r1 + self.r2)), Iv & (mv0 < 0.5 * (self.r1 + self.r2))])
        return {"重い相の内部": heavy, "軽い相の内部": light, "帯": ~(heavy | light)}


def diffs(N, ratio, form, tmode, ks, frac=1.0):
    """逐次の差（領域ごとの 2 乗平均）。戻り値：{領域: [d_k]}。"""
    L = Lattice(N, ratio)
    x0 = L.initial(ratio)
    xs = [L.run(form, k, tmode, x0, frac) for k in ks]
    reg = L.regions(xs[0][1])
    return {name: [float(np.sqrt(np.mean((xs[i][0] - xs[i + 1][0])[mk] ** 2))) for i in range(len(ks) - 1)] for name, mk in reg.items()}


def ratios(d):
    return [d[i] / d[i + 1] for i in range(len(d) - 1)]


def tools():
    ok = {}
    L = Lattice(32, 1000.0)
    w1 = w2 = 0.0
    pos = True
    for d, tau in ((0.0, T_PER / M0), (0.1234, T_PER / M0), (0.37, T_PER / (4 * M0))):
        rc0 = L.cell_rho(d)
        Cx, Cy = UX * tau / L.h, UY * tau / L.h
        Fx = Cx * L.flux_x(d, UX * tau)
        rc1 = rc0 + Fx - np.roll(Fx, -1)
        w1 = max(w1, float(np.abs(rc1 - L.cell_rho(d + UX * tau)).max()))
        Fy = Cy * L.flux_y(d + UX * tau, 2 * UY * tau)
        rc2 = rc1 + Fy - np.roll(Fy, -2)
        w1 = max(w1, float(np.abs(rc2 - L.cell_rho(d + W * tau)).max()))
        pos = pos and bool((rc0 - np.roll(Fx, -1) >= 0).all() and (rc1 - np.roll(Fy, -2) >= 0).all())
        for tt in (tau, tau / 64):                                       # 小さい刻みでも、流束の和が厳密な質量の変化に一致（桁落ちの確かめ）
            Fs = (UX * tt / L.h) * L.flux_x(d, UX * tt)
            w1 = max(w1, float(np.abs(rc0 + Fs - np.roll(Fs, -1) - L.cell_rho(d + UX * tt)).max()))
        rng = np.random.default_rng(3)
        u, v = rng.standard_normal(32), rng.standard_normal(32)
        for mode in ("KA1", "D1"):
            one = L.transport(np.ones(32), np.ones(32), d, tau, mode)
            u1, v1, d1 = L.transport(u, v, d, tau, mode)
            mu0, mv0 = L.face_rho(rc0)
            mu1, mv1 = L.face_rho(L.cell_rho(d1))
            w2 = max(w2, float(np.abs(one[0] - 1).max()), float(np.abs(one[1] - 1).max()),
                     abs(float((mu1 * u1).sum() - (mu0 * u).sum())), abs(float((mv1 * v1).sum() - (mv0 * v).sum())))
    ok["T1"] = w1 <= 1e-13 and pos
    print("(T1) 幾何：掃引の後の質量と厳密な平均の差 %.1e、流出 ≤ 質量 %s  %s" % (w1, pos, "当たり" if ok["T1"] else "外れ"))
    rng = np.random.default_rng(4)
    r = rng.standard_normal(64)
    Us, _ = L.stage(r, 0.1234, 0.01)
    Mv = np.concatenate(L.face_rho(L.cell_rho(0.1234)))
    onev, _ = L.stage(np.ones(64), 0.1234, 0.01)
    w3 = max(float(np.abs(L.Dm @ Us).max()) * L.h, float(np.abs(onev - 1).max()),
             abs(float((Mv[:32] * (Us - r)[:32]).sum())), abs(float((Mv[32:] * (Us - r)[32:]).sum())))
    ok["T2"] = w2 <= 1e-13 and w3 <= 1e-10
    print("(T2) 輸送（一様・運動量）%.1e、段（発散・一様・運動量）%.1e  %s" % (w2, w3, "当たり" if ok["T2"] else "外れ"))
    r3 = ratios(diffs(32, 1.0, "P1c", "KAf", (0, 1, 2, 3), frac=0.25)["全て"])
    ok["T3"] = all(3.6 <= x <= 4.4 for x in r3)
    print("(T3) 密度比 1・KAf・P1c の比 %s  %s" % ("・".join("%.2f" % x for x in r3), "当たり" if ok["T3"] else "外れ"))
    d4 = diffs(64, 1000.0, "P1c", "KA1", (0, 1, 2, 3))
    r4 = {k: ratios(v) for k, v in d4.items()}
    ok["T4"] = all(1.6 <= x <= 2.5 for k in ("重い相の内部", "帯") for x in r4[k])
    print("(T4) 密度比 1000・N = 64・P1c・KA1：%s  %s" % (" ｜ ".join("%s 差 %s（比 %s）" % (k, "・".join("%.2e" % x for x in d4[k]), "・".join("%.2f" % x for x in r4[k])) for k in d4),
                                                  "当たり" if ok["T4"] else "外れ"))
    r5 = ratios(diffs(32, 1.0, "P1c", "KA1", (0, 1, 2, 3), frac=0.25)["全て"])
    ok["S1 感度"] = all(x <= 3.0 for x in r5)
    print("(S1 感度) 密度比 1・P1c：輸送を KA1 に替えた時の比 %s（KAf では上の T3）  %s" % ("・".join("%.2f" % x for x in r5), "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for form in ("P1c", "P1b", "R2", "R2c"):
        for tm in ("KA1", "KAf", "D1"):
            Ls = Lattice(16, 100.0)
            x, _ = Ls.run(form, 0, tm, Ls.initial(100.0), frac=0.25 / 37 * 4)
            fin = fin and bool(np.isfinite(x).all())
    ok["T5"] = bool(fin)
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def main():
    raise SystemExit("読む行は、見込みを固定してから足す")


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
