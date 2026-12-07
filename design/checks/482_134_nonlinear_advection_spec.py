"""#482 順 134（B 7480853909・7481968930。行：G1・G2。A へ渡す単位）：単相・周期・**非線形の移流（運ぶ速度が解）**の本の、台本の値つきの仕様。#518 の 100 節。門つき（`_template.entry11`）。
**方式（同一性）**：空間は、A の定常の運ぶ場の本 `prototypes/g1/advect_steady.py` の作用素を呼ぶ（点の値の読み。差分 `δ = D₀T₆`・補間 `ι` は「CCD から導いた作用素」、粘性は CCD の `D₂`。79.1 節）。
  運ぶ形は 2 つ：歪対称の分けた形 `N_s`（主）・保存の形 `N_c`（対照）。**運ぶ場は、解そのもの（段の値：完全に陰的）**。時間の形は 4 つ（86.1 節 (a)）：S-a（いまの形）・S-b（重み 1/2・1/2）・(A1m)（中点則）・(A3)。
  **新しい方式は作っていない**（79・81・85・86 節の形に、運ぶ場として段の値を入れただけ）。台本は、密な行列の小さい計算（N ≤ 32）で、流れの解き手は呼ばない。
問題：`u_t + N(u)u = −Gp + νLu + f`、`Du = 0`。製造解（K = 2π。発散 0。波数は全て K）
  `u = U₀ + a₁(t) sin(Kx + 0.7) cos(Ky + 0.3) + a₂(t) cos(Ky − 0.4)`、`v = V₀ − a₁(t) cos(Kx + 0.7) sin(Ky + 0.3) + b₂(t) sin(Kx + 1.1)`、
  `(U₀, V₀) = (1, 0.5)`、`a₁ = 0.6 e^{−t}`、`a₂ = 0.3 cos 3t`、`b₂ = 0.3 sin(3t + 0.5)`、p = 0、`f = u_t + (u·∇)u − νΔu`（解析の式。点の値）。ν = 0.05、T = 0.25。
  始めの値：製造解の t = 0 の点の値を、離散の射影に 1 回掛けた物。
段の式（全ての時間の形で、1 つの型）：`U + c[σ_T N(U)U − σ_V νLU] + cGp = r`、`DU = 0`（Newton 法。止める線：直しの大きさ ≤ 1e-13 ×（1 + ‖U‖））。
  S-a：c = γτ、段の時刻 `t + γτ`・`t + τ`、`K₁ = (U₁ − u)/(γτ)`、2 段目の右辺 `u + (1 − γ)τK₁ + γτf₂`、`u⁺ = U₂`。
  S-b：同じ c、`a₂₁ = 1 − 2γ`、段の時刻 `t + γτ`・`t + (1 − γ)τ`、`u⁺ = u + (τ/2)(K₁ + K₂)`。
  (A1m)：`ū + (τ/2)[N(ū)ū − νLū] + (τ/2)Gp = u + (τ/2)f(t + τ/2)`、`Dū = 0`、`u⁺ = 2ū − u`。
  (A3)：① S-a・刻み τ/2・運ぶ項なし・右辺なし（Stokes）。② 中点則・粘性なし（運ぶ項と f）。③ ① と同じ。
道具の行（`--tools`）
  (K1) 既に在る記録の再現：運ぶ場を、A の本の定常の場に凍結し、A の本の製造解・右辺で流すと、86.2 節の A-3 の逐次の差（4 つの時間の形 × 3 つ）と相対 1e-3 で合う。
  (K2) 作用素の式：行列を作らない掛け算（1 次元の行列を軸ごとに）＝ A の `adv` の行列 × ベクトル（N = 8。差 ≤ 1e-12）。運ぶ場についての 1 次の形 `N(F)q = B(q)F`（Newton 法のヤコビ行列の部品。差 ≤ 1e-12）。
  (K3) 補題 115-1 の確かめ：`qᵀN_s(F)q`（乱数の q・F）÷ (‖q‖²‖F‖_∞/h) ≤ 1e-12。射影した F での `1ᵀN_s(F)q`・`1ᵀN_c(F)q` ≤ 1e-12。
  (K4) 右辺の式の確かめ：`f` − 数値の微分（4 次の中心差分、幅 1e-3）で作った `u_t + (u·∇)u − νΔu`：最大 ≤ 1e-6。製造解の発散（解析）≤ 1e-12。
  (K5 参照) 時間について厳密な半離散の解（RK4）が、線の格子（N = 16・24・32）と最小の組の格子（N = 8・12）で足りる：800 段と 1600 段の解の差の最大 ≤ 1e-11（両方の運ぶ形）。
  (S1 感度) 時間の次数の物差しが 1 次を見る：運ぶ場をステップの始めの値に凍結した S-a の、逐次の差の比 ≤ 2.6（N = 8、8・16・32 段）。
  (S2 感度) ノルムの物差しが増えを見る：陽的 Euler の 1 ステップ（既知の違反。ν = 0・CFL 0.5）のノルムの比 − 1 ≥ 1e-6。
  (S3 感度) 空間の次数の物差しが 2 次を見る：補間 `ι` を 2 点の平均に替えた時の、空間の誤差の傾き（N = 8 → 12）≤ 2.6。
  (M0) 最小の組（印字。N = 8）：時間の逐次の差（4・8・16 段。4 つの時間の形 × 歪対称、S-a × 保存）、空間の誤差（N = 8・12。2 つの運ぶ形）、Newton 法の回数。
見込み：下の PRED。**段 1（c9b337d）は、補題からの堅い行 E0・E1 だけ。**
  段 2（このコミット。M0〔N = 8：時間の比 3.989〜4.037、空間の傾き 5.63・6.18〕の後に固定）：O1（時間 2 次：8 つの腕）・O2（空間 6 次：2 つの運ぶ形）。E0・E1・O1・O2 は、まだ読んでいない。
  測るだけの行（`--measure book`・`energy`）：A の本で読む形の数と、証明の無い腕（S-a × 歪対称、保存の形）のノルムの観測。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry11  # noqa: E402
from prototypes.g1 import advect_steady as AS  # noqa: E402

KW, NU, T_END, GAM = 2 * math.pi, 0.05, 0.25, AS.GAM
U0, V0, A1, A2, B2, OM, PB = 1.0, 0.5, 0.6, 0.3, 0.3, 3.0, 0.5
FORMS = ("S-a", "S-b", "A1m", "A3")
TRN = {"s": "歪対称", "c": "保存"}
TY = "単相・周期・非線形（運ぶ場＝段の値）・点の値の読み・製造解（波数 K だけ）"
FIX = {"配置": "2 次元・周期・一辺 1・単相・密度 1", "製造解": "頭の式（波数は全て K = 2π。平均の流れ (1, 0.5)）", "運ぶ場": "解そのもの（段の値：完全に陰的。Newton 法 1e-13）",
       "読む時刻": "T = 0.25", "始めの値": "製造解の t = 0 の点の値の、離散の射影"}


# ---------------------------------------------------------------- 製造解
def amps(t):
    return (A1 * math.exp(-t), -A1 * math.exp(-t), A2 * math.cos(OM * t), -A2 * OM * math.sin(OM * t),
            B2 * math.sin(OM * t + PB), B2 * OM * math.cos(OM * t + PB))


def sol(x, y, t, nu=NU):
    """点 (x, y)・時刻 t の (u, v, f_u, f_v)。"""
    a1, d1, a2, d2, b2, db = amps(t)
    sx, cx, sy, cy = np.sin(KW * x + 0.7), np.cos(KW * x + 0.7), np.sin(KW * y + 0.3), np.cos(KW * y + 0.3)
    c2, s2, s3, c3 = np.cos(KW * y - 0.4), np.sin(KW * y - 0.4), np.sin(KW * x + 1.1), np.cos(KW * x + 1.1)
    u = U0 + a1 * sx * cy + a2 * c2
    v = V0 - a1 * cx * sy + b2 * s3
    ut, vt = d1 * sx * cy + d2 * c2, -d1 * cx * sy + db * s3
    ux, uy = a1 * KW * cx * cy, -a1 * KW * sx * sy - a2 * KW * s2
    vx, vy = a1 * KW * sx * sy + b2 * KW * c3, -a1 * KW * cx * cy
    lu, lv = -2 * KW * KW * a1 * sx * cy - KW * KW * a2 * c2, 2 * KW * KW * a1 * cx * sy - KW * KW * b2 * s3
    return u, v, ut + u * ux + v * uy - nu * lu, vt + u * vx + v * vy - nu * lv


def exact(n, t):
    xu, yu, xv, yv = AS.pts(n)
    return np.concatenate([sol(xu, yu, t)[0].ravel(), sol(xv, yv, t)[1].ravel()])


def force(n, t, nu=NU):
    xu, yu, xv, yv = AS.pts(n)
    return np.concatenate([sol(xu, yu, t, nu)[2].ravel(), sol(xv, yv, t, nu)[3].ravel()])


# ---------------------------------------------------------------- 作用素（A の本を呼ぶ）
def bmat(O, q, form):
    """`N(F) q = B(q) F`（運ぶ場について 1 次）。A の `adv` と同じ項の並び。"""
    m = O["n"] ** 2
    qu, qv = q[:m], q[m:]
    out = np.zeros((2 * m, 2 * m))
    dg = lambda A, w, Bm: A @ (w[:, None] * Bm)        # noqa: E731
    if form in ("c", "s"):
        out[:m, :m] += dg(O["Dxcv"], O["Ixc"] @ qu, O["Ixc"])
        out[:m, m:] += dg(O["Dyvc"], O["Iyv"] @ qu, O["Ixv"])
        out[m:, :m] += dg(O["Dxvc"], O["Ixv"] @ qv, O["Iyv"])
        out[m:, m:] += dg(O["Dycv"], O["Iyc"] @ qv, O["Iyc"])
    if form in ("a", "s"):
        out[:m, :m] += dg(O["Ixv"], O["Dxvc"] @ qu, O["Ixc"])
        out[:m, m:] += dg(O["Iyc"], O["Dycv"] @ qu, O["Ixv"])
        out[m:, :m] += dg(O["Ixc"], O["Dxcv"] @ qv, O["Iyv"])
        out[m:, m:] += dg(O["Iyv"], O["Dyvc"] @ qv, O["Iyc"])
    return 0.5 * out if form == "s" else out


class Fast:
    """行列を作らない掛け算（1 次元の行列を軸ごとに）と、射影の行列。半離散の式の参照（RK4）用。"""

    def __init__(self, n, iota2=False):
        O = AS.ops(n)
        self.n, self.m = n, n * n
        self.dvc, self.dcv, self.ic, self.iv = O["d1"]
        if iota2:                                          # S3 感度：補間を 2 点の平均に（頂点 i・i+1 → 中心 i）
            ic = 0.5 * (np.eye(n) + np.roll(np.eye(n), 1, axis=1))
            self.ic, self.iv = ic, ic.T
        self.L1 = AS.ccd_d2(n)
        D, G = O["D"], O["G"]
        self.P = np.eye(2 * self.m) - G @ np.linalg.pinv(D @ G) @ D

    def split(self, q):
        n = self.n
        return q[:self.m].reshape(n, n), q[self.m:].reshape(n, n)

    def nl(self, F, q, form):
        X = lambda A, a: A @ a                            # noqa: E731
        Y = lambda A, a: a @ A.T                          # noqa: E731
        Fu, Fv = self.split(F)
        qu, qv = self.split(q)
        dvc, dcv, ic, iv = self.dvc, self.dcv, self.ic, self.iv
        fxc, fyn, fxn, fyc = X(ic, Fu), X(iv, Fv), Y(iv, Fu), Y(ic, Fv)
        ou, ov = np.zeros_like(qu), np.zeros_like(qv)
        if form in ("c", "s"):
            ou += X(dcv, fxc * X(ic, qu)) + Y(dvc, fyn * Y(iv, qu))
            ov += X(dvc, fxn * X(iv, qv)) + Y(dcv, fyc * Y(ic, qv))
        if form in ("a", "s"):
            ou += X(iv, fxc * X(dvc, qu)) + Y(ic, fyn * Y(dcv, qu))
            ov += X(ic, fxn * X(dcv, qv)) + Y(iv, fyc * Y(dvc, qv))
        out = np.concatenate([ou.ravel(), ov.ravel()])
        return 0.5 * out if form == "s" else out

    def lap(self, q):
        qu, qv = self.split(q)
        L = self.L1
        return np.concatenate([(L @ qu + qu @ L.T).ravel(), (L @ qv + qv @ L.T).ravel()])

    def rhs(self, u, t, form, nu):
        return self.P @ (nu * self.lap(u) - self.nl(u, u, form) + force(self.n, t, nu))


_REF = {}


def ref(n, form, steps=1600, nu=NU, iota2=False):
    """時間について厳密な半離散の解（射影した常微分方程式を RK4 で）。返す：t = T の解。"""
    key = (n, form, steps, nu, iota2)
    if key not in _REF:
        Fz = Fast(n, iota2)
        u = Fz.P @ exact(n, 0.0)
        tau = T_END / steps
        for k in range(steps):
            t = k * tau
            k1 = Fz.rhs(u, t, form, nu)
            k2 = Fz.rhs(u + 0.5 * tau * k1, t + 0.5 * tau, form, nu)
            k3 = Fz.rhs(u + 0.5 * tau * k2, t + 0.5 * tau, form, nu)
            k4 = Fz.rhs(u + tau * k3, t + tau, form, nu)
            u = u + tau / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        _REF[key] = u
    return _REF[key]


def serr(n, form, iota2=False):
    return float(np.abs(ref(n, form, iota2=iota2) - exact(n, T_END)).max())


def slope(e1, e2, n1, n2):
    return math.log(e1 / e2) / math.log(n2 / n1)


# ---------------------------------------------------------------- 時間の形（段の式は 1 つの型。Newton 法）
class NL:
    def __init__(self, n, nu=NU, tr="s"):
        self.O, self.n, self.nu, self.tr = AS.ops(n), n, nu, tr
        self.m2, self.mp = 2 * n * n, n * n
        self.its = 0

    def solve(self, r, c, sv, st, U0, frozen=None):
        """`U + c[st N(U)U − sv νLU] + cGp = r`、`DU = 0`。frozen：運ぶ場を与えた場に凍結（1 次の式）。"""
        O, m2, mp = self.O, self.m2, self.mp
        U = U0.copy()
        M = np.zeros((m2 + mp + 1, m2 + mp + 1))
        M[:m2, m2:m2 + mp] = c * O["G"]
        M[m2:m2 + mp, :m2] = O["D"]
        M[m2:m2 + mp, -1] = 1.0
        M[-1, m2:m2 + mp] = 1.0
        Lv = sv * self.nu * O["L"]
        for it in range(60):
            Nm = st * AS.adv(O, U if frozen is None else frozen, self.tr) if st else 0.0
            J = np.eye(m2) + c * (Nm - Lv)
            res = U + c * ((Nm @ U if st else 0.0) - Lv @ U) - r
            if st and frozen is None:
                J = J + c * st * bmat(O, U, self.tr)
            M[:m2, :m2] = J
            x = sla.solve(M, np.concatenate([-res, -(O["D"] @ U), [0.0]]))
            U = U + x[:m2]
            self.its += 1
            if float(np.linalg.norm(x[:m2])) <= 1e-13 * (1.0 + float(np.linalg.norm(U))):
                return U
        raise RuntimeError("Newton 法が収束しない（c = %g）" % c)

    def sdirk(self, u, t, tau, f, a21, final, sv=1.0, st=1.0, t2=None, frozen=None):
        gt = GAM * tau
        g1 = gt * f(t + gt) if f is not None else 0.0
        U1 = self.solve(u + g1, gt, sv, st, u, frozen)
        K1 = (U1 - u) / gt
        g2 = gt * f(t2 if t2 is not None else t + tau) if f is not None else 0.0
        U2 = self.solve(u + a21 * tau * K1 + g2, gt, sv, st, U1, frozen)
        if final == "stiff":
            return U2
        K2 = (U2 - u - a21 * tau * K1) / gt
        return u + 0.5 * tau * (K1 + K2)

    def step(self, u, t, tau, form, f=None, frozen=None, lag=False):
        fr = u if lag else frozen
        if form == "S-a":
            return self.sdirk(u, t, tau, f, 1.0 - GAM, "stiff", frozen=fr)
        if form == "S-b":
            return self.sdirk(u, t, tau, f, 1.0 - 2 * GAM, "b", t2=t + (1 - GAM) * tau, frozen=fr)
        if form == "A1m":
            ub = self.solve(u + (0.5 * tau * f(t + 0.5 * tau) if f is not None else 0.0), 0.5 * tau, 1.0, 1.0, u, fr)
            return 2 * ub - u
        h = 0.5 * tau                                        # A3
        u1 = self.sdirk(u, t, h, None, 1.0 - GAM, "stiff", st=0.0)
        ub = self.solve(u1 + (0.5 * tau * f(t + 0.5 * tau) if f is not None else 0.0), 0.5 * tau, 0.0, 1.0, u1, fr)
        return self.sdirk(2 * ub - u1, t + h, h, None, 1.0 - GAM, "stiff", st=0.0)


_RUN = {}
ST = (8, 16, 32, 64)


def run(n, steps, form, tr="s", nu=NU, lag=False):
    """製造解の右辺つきで T まで。返す：t = T の解。"""
    key = (n, steps, form, tr, nu, lag)
    if key not in _RUN:
        S = NL(n, nu, tr)
        u = AS.project(S.O, exact(n, 0.0))
        tau = T_END / steps
        f = lambda s: force(n, s, nu)                       # noqa: E731
        for k in range(steps):
            u = S.step(u, k * tau, tau, form, f, lag=lag)
        _RUN[key] = (u, S.its / steps)
    return _RUN[key]


def tdiff(n, form, tr, steps, lag=False):
    us = [run(n, s, form, tr, lag=lag)[0] for s in steps]
    return [float(np.abs(us[j] - us[j + 1]).max()) for j in range(len(steps) - 1)]


def terr(n, form, tr, steps):
    r = ref(n, tr)
    return [float(np.abs(run(n, s, form, tr)[0] - r).max()) for s in steps]


def free(n, form, tr, nu, cfl, nsteps=16, explicit=False):
    """右辺なし。返す：(ノルムの比 − 1 の最大, 最小, 運動量の総量の変化の最大 × h², 発散の最大)。"""
    S = NL(n, nu, tr)
    O = S.O
    u = AS.project(O, exact(n, 0.0))
    tau = cfl / (n * float(np.abs(u).max()))
    m, h2 = n * n, 1.0 / (n * n)
    s0 = np.array([u[:m].sum(), u[m:].sum()])
    hi, lo, mom, div = -1e300, 1e300, 0.0, 0.0
    for k in range(nsteps):
        e0 = float(np.linalg.norm(u))
        if explicit:
            u = u + tau * AS.project(O, nu * O["L"] @ u - AS.adv(O, u, tr) @ u)
        else:
            u = S.step(u, k * tau, tau, form)
        r = float(np.linalg.norm(u)) / e0 - 1.0
        hi, lo = max(hi, r), min(lo, r)
        mom = max(mom, float(np.abs(np.array([u[:m].sum(), u[m:].sum()]) - s0).max()) * h2)
        div = max(div, float(np.abs(O["D"] @ u).max()))
    return hi, lo, mom, div


# ---------------------------------------------------------------- 道具の行
TOOLS = {
    "K1": {"長さ": "N = 12、8・16・32・64 段（A の本の A-3 と同じ）"},
    "K2": {"長さ": "該当しない：作用素の式（N = 8）"},
    "K3": {"長さ": "該当しない：作用素の式（N = 8）"},
    "K4": {"長さ": "該当しない：製造解の式（点 64 個・時刻 3 つ）"},
    "K5 参照": {"長さ": "N = 8・12・16・24・32、RK4 の 800 段と 1600 段（T = 0.25。陽的の安定の限りの 5 倍以上細かい）"},
    "S1 感度": {"長さ": "N = 8、8・16・32 段"},
    "S2 感度": {"長さ": "N = 8、1 ステップ"},
    "S3 感度": {"長さ": "N = 8・12、RK4 の 1600 段"},
    "M0": {"長さ": "N = 8（時間：4・8・16 段）、N = 8・12（空間：RK4 の 1600 段）。印字だけ"},
}

PRED = {
    "E0（補題 117-2・115-1：証明）歪対称の形 × 代数的に安定な時間の形（S-b・(A1m)・(A3)）：運ぶ場が解（段の値）でも、右辺の無い時、ノルムは増えない。(A1m)・(A3) の ν = 0 は、厳密に保つ": {
        "線": "N = 12・右辺なし・16 ステップ：歪対称 × (S-b・A1m・A3) × ν (0・0.05) × CFL (0.5・2・5) の 18 組で、ステップごとのノルムの比 − 1 の最大 ≤ 1e-11。(A1m)・(A3) の ν = 0 の 6 組は、最小も ≥ −1e-11",
        "見積もり": "補題 117-2（代数的に安定な方式 + 反対称の作用素：段ごとの運ぶ場が何であってもノルムは増えない）。(A3) は、各部分（Stokes の S-a：自励・対称な部分 ≤ 0／中点則 × 反対称）が増やさない。丸め + Newton 法の止める線 1e-13",
        "感度": "S2 感度",
        "時刻": "全てのステップ（16 ステップ）",
        "退化": "Newton 法が収束しない組は、読まない（外れに数える）",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 格子="N = 12", 右辺="無い", ステップ数="16"),
        "軸": {"時間の形": ["S-b", "A1m", "A3"], "粘性": [0.0, 0.05], "CFL": [0.5, 2.0, 5.0]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、補題（証明）。Newton 法が解ける事だけは、流す前に N = 8 で見た（比は見ていない）"},
        "参照": "無い：ステップごとのノルムの比で読む（参照の解を使わない）",
    },
    "E1（補題 115-1：証明）運動量の総量と離散の発散：8 つの腕の全てで、丸め": {
        "線": "N = 12・右辺なし・16 ステップ・ν = 0.05・CFL 0.5・2：運ぶ形 2 つ × 時間の形 4 つ × CFL 2 つの 16 組で、運動量の総量の変化（× h²）の最大 ≤ 1e-11、離散の発散の最大 ≤ 1e-10",
        "見積もり": "歪対称の形の運動量は、運ぶ場の離散の発散が 0 の時に保存（補題 115-1 の (2)）：段の値は `DU = 0`。保存の形は常に。S-b の更新は、拘束が時間に依らないので、拘束の中（補題 118-1）",
        "感度": "S2 感度",
        "時刻": "全てのステップ（16 ステップ）",
        "退化": "Newton 法が収束しない組は、読まない（外れに数える）",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 格子="N = 12", 右辺="無い", ステップ数="16", 粘性="0.05"),
        "軸": {"運ぶ形": ["歪対称", "保存"], "時間の形": ["S-a", "S-b", "A1m", "A3"], "CFL": [0.5, 2.0]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、補題（証明）"},
        "参照": "無い：総量と発散そのものを読む（参照の解を使わない）",
    },
    "O1（段 2。M0 の後に固定）時間 2 次：運ぶ場が解（段の値）でも、4 つの時間の形 × 2 つの運ぶ形の全てで": {
        "線": "N = 12・製造解の右辺つき・ステップ数 8・16・32・64：t = T の解の逐次の差（両成分の最大）の比 2 つが、8 つの腕の全てで [3.7, 4.3]",
        "見積もり": "補題 115-2（T-2：運ぶ場が段の時刻で 2 次の精度）。段の値そのものを運ぶ場に入れると、段の式は、常微分方程式 `z′ = F(z, t)` に同じ方式を当てた物（#489 の 1 節：拘束が時間に依らない）。M0（N = 8・4・8・16 段）の比は 3.989〜4.037",
        "感度": "S1 感度",
        "時刻": "t = T（0.25）だけ（逐次の差）。中間の時刻は読まない：製造解は T の中で周期を持たない（a₂・b₂ の角振動数 3 で、T = 0.25 は 0.12 周期）",
        "退化": "逐次の差が 1e-11 より小さい組は読まない。Newton 法が収束しない組は、外れに数える",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 格子="N = 12", 粘性="0.05"),
        "軸": {"運ぶ形": ["歪対称", "保存"], "時間の形": ["S-a", "S-b", "A1m", "A3"], "ステップ数": [8, 16, 32, 64]},
        "最小": {TY: {"組": "M0：N = 8、4・8・16 段、歪対称 × 4 つの時間の形と、保存 × S-a の、逐次の差の比（3.989〜4.037）。値＝4 から最も離れた物", "値": 4.037, "式": 4.0,
                      "軸の値": {"運ぶ形": ["歪対称", "保存"], "時間の形": ["S-a", "S-b", "A1m", "A3"], "ステップ数": [4, 8, 16]}}},
        "参照": "無い：逐次の差で読む（参照の解を使わない）",
    },
    "O2（段 2。M0 の後に固定）空間 6 次：運ぶ場が解でも、2 つの運ぶ形で": {
        "線": "半離散の式の、時間について厳密な解（RK4 の 1600 段）と製造解の差の最大：N = 16・24・32 の傾き 2 つが、歪対称・保存のどちらも [5.6, 6.4]",
        "見積もり": "79.5 節（定常の運ぶ場）の傾き：歪対称 6.00・6.01、保存 6.10・6.07。製造解の波数は同じ K。M0（N = 8 → 12）の傾きは 5.63・6.18（漸近の前）",
        "感度": "S3 感度",
        "時刻": "t = T（0.25）だけ",
        "退化": "誤差が 1e-10 より小さい格子は読まない（参照の RK4 の差 2e-14 と丸め）",
        "床": 1e3,
        "型": [TY],
        "固定": dict(FIX, 粘性="0.05", 時間="時間について厳密（RK4 の 1600 段）"),
        "軸": {"運ぶ形": ["歪対称", "保存"], "格子": [16, 24, 32]},
        "最小": {TY: {"組": "M0：N = 8・12 の空間の誤差の傾き（歪対称 5.63、保存 6.18）。値＝6 から最も離れた物", "値": 5.63, "式": 6.0,
                      "軸の値": {"運ぶ形": ["歪対称", "保存"], "格子": [8, 12]}}},
        "参照": {"道具": "K5 参照", "範囲": {"格子": [8, 12, 16, 24, 32]}},
    },
}


def tools():
    ok = {}
    # K1：凍結した運ぶ場（A の本の配置）で、86.2 節の A-3 の記録
    n = 12
    Fz = AS.field(n)
    f0 = AS.forcing0(n)
    e1 = 0.0
    for form in FORMS:
        us = []
        for s in (8, 16, 32, 64):
            S = NL(n, NU, "s")
            u = AS.u_exact(n, 0.0)
            tau = T_END / s
            for k in range(s):
                u = S.step(u, k * tau, tau, form, lambda q: f0 * math.exp(-q), frozen=Fz)
            us.append(u)
        d = [float(np.abs(us[j] - us[j + 1]).max()) for j in range(3)]
        e1 = max(e1, max(abs(d[j] / AS.D_A3[form][j] - 1.0) for j in range(3)))
    ok["K1"] = e1 <= 1e-3
    print("(K1) 運ぶ場を凍結（A の本の配置）：逐次の差 − 86.2 節の A-3 の記録（4 つの時間の形 × 3）相対の差の最大 %.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    # K2・K3
    n = 8
    O = AS.ops(n)
    rng = np.random.default_rng(1)
    q, F = rng.standard_normal(2 * n * n), rng.standard_normal(2 * n * n)
    Fp = AS.project(O, F)
    Fa = Fast(n)
    e2 = max(max(float(np.abs(Fa.nl(F, q, tr) - AS.adv(O, F, tr) @ q).max()), float(np.abs(bmat(O, q, tr) @ F - AS.adv(O, F, tr) @ q).max())) for tr in ("s", "c", "a"))
    e2 = max(e2, float(np.abs(Fa.lap(q) - O["L"] @ q).max()) * (1.0 / n) ** 2, float(np.abs(O["D"] @ (Fa.P @ q)).max()))
    ok["K2"] = e2 <= 1e-12 * n * n
    print("(K2) 行列を作らない掛け算・運ぶ場についての 1 次の形・射影：A の `adv` の行列との差の最大 %.1e  %s" % (e2, "当たり" if ok["K2"] else "外れ"))
    sc = float(q @ q) * float(np.abs(F).max()) * n
    e3 = max(abs(float(q @ (AS.adv(O, F, "s") @ q))) / sc, abs(float((AS.adv(O, Fp, "s") @ q).sum())) / sc, abs(float((AS.adv(O, F, "c") @ q).sum())) / sc)
    v3 = abs(float(q @ (AS.adv(O, F, "c") @ q))) / sc
    ok["K3"] = e3 <= 1e-12 and v3 >= 1e-4
    print("(K3) 補題 115-1：`qᵀN_s q`・射影した場での `1ᵀN_s q`・`1ᵀN_c q` ÷ 尺度 の最大 %.1e。既知の違反 `qᵀN_c q` ÷ 尺度 %.1e  %s" % (e3, v3, "当たり" if ok["K3"] else "外れ"))
    # K4
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 1, 64), rng.uniform(0, 1, 64)
    e4, ep = 0.0, 1e-3
    d1 = lambda g: (-g(2) + 8 * g(1) - 8 * g(-1) + g(-2)) / (12 * ep)                      # noqa: E731
    d2 = lambda g: (-g(2) + 16 * g(1) - 30 * g(0) + 16 * g(-1) - g(-2)) / (12 * ep * ep)   # noqa: E731
    for t in (0.0, 0.1, 0.25):
        u, v, fu, fv = sol(x, y, t)
        for c, fc in ((0, fu), (1, fv)):
            w = lambda dx, dy, dt: sol(x + dx * ep, y + dy * ep, t + dt * ep)[c]           # noqa: E731
            num = d1(lambda j: w(0, 0, j)) + u * d1(lambda j: w(j, 0, 0)) + v * d1(lambda j: w(0, j, 0)) - NU * (d2(lambda j: w(j, 0, 0)) + d2(lambda j: w(0, j, 0)))
            e4 = max(e4, float(np.abs(num - fc).max()))
        dv = d1(lambda j: sol(x + j * ep, y, t)[0]) + d1(lambda j: sol(x, y + j * ep, t)[1])
        e4 = max(e4, float(np.abs(dv).max()))
    ok["K4"] = e4 <= 1e-6
    print("(K4) 右辺の式 − 数値の微分で作った式、製造解の発散：最大 %.1e  %s" % (e4, "当たり" if ok["K4"] else "外れ"))
    # K5 参照
    e5 = 0.0
    for nn in (8, 12, 16, 24, 32):
        for tr in ("s", "c"):
            e5 = max(e5, float(np.abs(ref(nn, tr, 800) - ref(nn, tr, 1600)).max()))
    ok["K5 参照"] = e5 <= 1e-11
    print("(K5 参照) 半離散の式の参照（RK4）：800 段と 1600 段の解の差の最大（N = 8・12・16・24・32 × 運ぶ形 2 つ）%.1e  %s" % (e5, "当たり" if ok["K5 参照"] else "外れ"))
    # 感度
    d = tdiff(8, "S-a", "s", (8, 16, 32), lag=True)
    ok["S1 感度"] = d[0] / d[1] <= 2.6
    print("(S1 感度) 運ぶ場をステップの始めの値に凍結した S-a：逐次の差の比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    hi = free(8, "S-a", "s", 0.0, 0.5, nsteps=1, explicit=True)[0]
    ok["S2 感度"] = hi >= 1e-6
    print("(S2 感度) 陽的 Euler の 1 ステップ（既知の違反。ν = 0・CFL 0.5）：ノルムの比 − 1 = %+.2e  %s" % (hi, "当たり" if ok["S2 感度"] else "外れ"))
    s3 = slope(serr(8, "s", True), serr(12, "s", True), 8, 12)
    ok["S3 感度"] = s3 <= 2.6
    print("(S3 感度) 補間を 2 点の平均に替えた時の、空間の誤差の傾き（N = 8 → 12）%.2f  %s" % (s3, "当たり" if ok["S3 感度"] else "外れ"))
    m0_print()
    ok["M0"] = True
    return ok


def m0_print():
    print("(M0) N = 8：時間の逐次の差（4・8・16 段）と比、Newton 法の回数（1 ステップの平均：段の解きの直しの数）")
    for form, tr in [(f, "s") for f in FORMS] + [("S-a", "c")]:
        d = tdiff(8, form, tr, (4, 8, 16))
        print("      %-4s × %s：%s｜比 %.3f｜Newton %.1f 回" % (form, TRN[tr], "・".join("%.4e" % x for x in d), d[0] / d[1], run(8, 16, form, tr)[1]))
    for tr in ("s", "c"):
        e8, e12 = serr(8, tr), serr(12, tr)
        print("(M0) 空間の誤差（半離散・時間について厳密）%s：N = 8・12 で %.4e・%.4e、傾き %.2f" % (TRN[tr], e8, e12, slope(e8, e12, 8, 12)))


def main():
    keys = list(PRED)
    res = {}
    hit, worst, cons = True, -1e300, 0.0
    for form in ("S-b", "A1m", "A3"):
        for nu in (0.0, NU):
            for cfl in (0.5, 2.0, 5.0):
                try:
                    hi, lo, _m, _d = free(12, form, "s", nu, cfl)
                except RuntimeError as e:
                    print("    %s・ν = %g・CFL %g：%s" % (form, nu, cfl, e))
                    hit = False
                    continue
                worst = max(worst, hi)
                okc = hi <= 1e-11
                if nu == 0.0 and form in ("A1m", "A3"):
                    cons = max(cons, abs(lo), abs(hi))
                    okc = okc and lo >= -1e-11
                hit = hit and okc
                print("    歪対称 × %-3s・ν = %-4g・CFL %-3g：比 − 1 の最大 %+.2e・最小 %+.2e" % (form, nu, cfl, hi, lo))
    print("E0：ノルムの比 − 1 の最大 %+.2e（線 ≤ 1e-11）、(A1m)・(A3) の ν = 0 の |比 − 1| の最大 %.2e  %s" % (worst, cons, "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    hit, mm, dd = True, 0.0, 0.0
    for tr in ("s", "c"):
        for form in FORMS:
            for cfl in (0.5, 2.0):
                try:
                    _h, _l, mom, div = free(12, form, tr, NU, cfl)
                except RuntimeError as e:
                    print("    %s × %s・CFL %g：%s" % (TRN[tr], form, cfl, e))
                    hit = False
                    continue
                mm, dd = max(mm, mom), max(dd, div)
    hit = hit and mm <= 1e-11 and dd <= 1e-10
    print("E1：運動量の総量の変化（× h²）の最大 %.2e（線 ≤ 1e-11）、離散の発散の最大 %.2e（線 ≤ 1e-10）  %s" % (mm, dd, "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    hit = True
    for tr in ("s", "c"):
        for form in FORMS:
            try:
                d = tdiff(12, form, tr, ST)
            except RuntimeError as e:
                print("    %s × %s：%s" % (TRN[tr], form, e))
                hit = False
                continue
            okc = min(d) >= 1e-11 and all(3.7 <= d[i] / d[i + 1] <= 4.3 for i in (0, 1))
            hit = hit and okc
            print("    %s × %-3s：逐次の差 %s｜比 %.3f・%.3f  %s" % (TRN[tr], form, "・".join("%.4e" % x for x in d), d[0] / d[1], d[1] / d[2], "内" if okc else "外"))
    print("O1：時間の逐次の差の比（8 つの腕）が [3.7, 4.3]  %s" % ("当たり" if hit else "外れ"))
    res[keys[2]] = hit
    hit = True
    for tr in ("s", "c"):
        e = [serr(n, tr) for n in (16, 24, 32)]
        sl = [slope(e[0], e[1], 16, 24), slope(e[1], e[2], 24, 32)]
        okc = min(e) >= 1e-10 and all(5.6 <= x <= 6.4 for x in sl)
        hit = hit and okc
        print("    %s：空間の誤差（N = 16・24・32）%s｜傾き %.3f・%.3f  %s" % (TRN[tr], "・".join("%.6e" % x for x in e), sl[0], sl[1], "内" if okc else "外"))
    print("O2：空間の誤差の傾きが [5.6, 6.4]（2 つの運ぶ形）  %s" % ("当たり" if hit else "外れ"))
    res[keys[3]] = hit
    return res


def measure_book():
    """測るだけ（A の本で読む形の数：100 節の表）。時間の逐次の差・時間の誤差（N = 12）、空間の誤差（N = 12・16・24・32）。"""
    print("時間（N = 12。ステップ数 8・16・32・64。両成分の最大）")
    for tr in ("s", "c"):
        for form in FORMS:
            d = tdiff(12, form, tr, ST)
            e = terr(12, form, tr, ST)
            print("  %s × %-3s：逐次の差 %s（比 %.3f・%.3f）｜時間の誤差（半離散の参照との差）%s｜Newton %.1f 回/ステップ" % (
                TRN[tr], form, "・".join("%.4e" % x for x in d), d[0] / d[1], d[1] / d[2], "・".join("%.4e" % x for x in e), run(12, 64, form, tr)[1]), flush=True)
    e0 = terr(12, "S-a", "s", ST)[-1]
    print("  時間の誤差の倍率（64 段。歪対称。S-a に対して）：%s" % "・".join("%s %.2f" % (f, terr(12, f, "s", ST)[-1] / e0) for f in FORMS))
    print("空間（半離散・時間について厳密：RK4 の 1600 段。製造解との差の最大）")
    for tr in ("s", "c"):
        ns = (12, 16, 24, 32)
        e = [serr(n, tr) for n in ns]
        print("  %s：N = 12・16・24・32 で %s｜傾き %s" % (TRN[tr], "・".join("%.6e" % x for x in e), "・".join("%.3f" % slope(e[i], e[i + 1], ns[i], ns[i + 1]) for i in range(3))), flush=True)
    print("  参照の RK4（N = 24）：800 段と 1600 段の差の最大 %.1e・%.1e（歪対称・保存）" % tuple(float(np.abs(ref(24, tr, 800) - ref(24, tr, 1600)).max()) for tr in ("s", "c")))
    print("時間の誤差の、格子への依り方（S-a・歪対称・64 段。半離散の参照との差）：N = 12・16 で %.4e・%.4e" % (terr(12, "S-a", "s", (64,))[0], terr(16, "S-a", "s", (64,))[0]))


def measure_energy():
    """測るだけ（観測の行：証明の無い腕。N = 12・右辺なし・16 ステップ）。S-a × 歪対称、保存の形 × 4 つの時間の形。"""
    for tr, forms in (("s", ("S-a",)), ("c", FORMS)):
        for form in forms:
            for nu in (0.0, NU):
                row = []
                for cfl in (0.5, 2.0, 5.0):
                    try:
                        hi, lo, mom, div = free(12, form, tr, nu, cfl)
                        row.append("%+.2e／%+.2e" % (hi, lo))
                    except RuntimeError:
                        row.append("解けない")
                print("  %s × %-3s・ν = %-4g：ノルムの比 − 1 の最大／最小（CFL 0.5・2・5）%s" % (TRN[tr], form, nu, "・".join(row)), flush=True)
    # 直した量（補題 117-1 の形）：S-a × 歪対称・ν = 0
    for cfl in (0.5, 2.0, 5.0):
        S = NL(12, 0.0, "s")
        O = S.O
        u = AS.project(O, exact(12, 0.0))
        tau = cfl / (12 * float(np.abs(u).max()))
        Et = lambda w: float(w @ w) + (GAM * tau) ** 2 * float(np.linalg.norm(AS.project(O, -AS.adv(O, w, "s") @ w)) ** 2)   # noqa: E731
        e0, mx = Et(u), -1e300
        for k in range(16):
            u = S.step(u, k * tau, tau, "S-a")
            mx = max(mx, Et(u) / e0 - 1.0)
        print("  S-a × 歪対称・ν = 0・CFL %g：直した量 `Ẽ = ‖u‖² + γ²τ²‖P N(u)u‖²` の、始めの値に対する比 − 1 の最大（16 ステップ）%+.2e" % (cfl, mx), flush=True)


if __name__ == "__main__":
    entry11(tools, main, {"book": measure_book, "energy": measure_energy}, PRED, TOOLS, __file__)
