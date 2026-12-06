"""#482 順 119（B 7458357375 の 3。行：G2・G7）：時間で変わる質量（密度）の下での、離散のエネルギーの式。#518 の 83 節。門つき（`_template.entry9`）。
模型（**二相の流れではない。構造だけを見る小さい模型**。12 個の制御体積の輪。空間の方式は入らない：CCD・CD に依らない）：
  質量 `m′ = −Δ𝓕(t)`（面の質量の流束 𝓕_f(t) > 0 は与える：滑らか）。運動量 `d(m u)/dt = −Δ(𝓕 ĉ(u)) − ν K u − Dᵀ p`、拘束 `D u = 0`。
  **質量と運動量は、同じ流束 𝓕 で運ぶ**。運ぶ値 `ĉ_f = ½(u_L + u_R) − ½θ(u_R − u_L)`（θ = 0：両側の平均、θ = 1：提供側。𝓕 > 0）。K：輪のラプラシアン（K 1 = 0）。D：3 × 12、行は 1 と直交（D 1 = 0）。
変数の取り方（83.1 節）
  **g の形**：`s = √m`、`g = s u`。`s′ = −Δ𝓕/(2s)`、`g′ = A(s, t) g − C(s)ᵀ p`、`C(s) g = 0`、`A = s⁻¹ [L(𝓕) − ν K] s⁻¹`、`C = D s⁻¹`。
          `L(𝓕) u = −Δ(𝓕 ĉ(u)) + ½ u Δ𝓕`：θ = 0 で反対称、θ = 1 で「反対称 − 半正定値」。エネルギー `E = ½‖g‖² = ½ Σ m u²`、運動量 `P = Σ s g = Σ m u`。
          (s, g) の組に、同じ Runge–Kutta を当てる（段ごとに `C(S_i) G_i = 0`）。最後の段が更新でない方式は、終わりに g を `C(s_{n+1})` の零空間へ直交に射影する。
  **u の形**（比べ）：`m(t) u′ = −Δ(𝓕 ĉ(u)) + u Δ𝓕 − ν K u − Dᵀ p`（質量は、段の時刻の厳密な値）。u に Runge–Kutta を当てる（順 118 の形）。
時間の方式：81 節の係数の表（`482_117_time_method.py` の TAB）：S-a・S-b・MID・G2・R2A・L3C。
道具の行（`--tools`）
  (T1) 作用素の既知の答え：θ = 0 で `L(𝓕) + L(𝓕)ᵀ` の最大の成分 ≤ 1e-13。θ = 1 で `−(L + Lᵀ)/2` の最小の固有値 ≥ −1e-13。`1ᵀ[L u − ½ u Δ𝓕] = 0`（流束の形）。D 1 = 0、K 1 = 0。
  (T2) 質量の既知の答え：s の Runge–Kutta（G2）で進めた `s²` が、厳密な `m(t) = m₀ − Δ∫𝓕` に、ステップ数 64 で 1e-8 以内。
  (T3) 質量が一定（𝓕 を場所に依らない定数に）の時、g の形の S-a が、順 118 の台本の段の作り（u の形・S-a）と同じ解（差 ≤ 1e-11）。
  (S1 感度) エネルギーの物差しが、増えを見る：陽的 Euler（代数的に安定でない・A 安定でない）を g の形に当てると、ν = 0・θ = 0 でエネルギーの比 − 1 ≥ 1e-6（既知の違反）。
  (M0) 最小の組（印字）：ステップ数 8・16・32 の、方式ごとの、エネルギーの比の最大 − 1、運動量の変化、時間の誤差。

見込み：下の PRED。**段 1（このコミット）は、恒等式・定理の見込み E1 だけ。M0 の後、段 2 で、残りを足して固定する。**

実行の記録
  （段 1 の後に書く）
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry9  # noqa: E402

_spec = importlib.util.spec_from_file_location("p117", os.path.join(_here, "482_117_time_method.py"))
P117 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P117)
TAB = dict(P117.TAB)
TAB["EE"] = (np.array([[0.0]]), np.array([1.0]))             # 陽的 Euler（感度の行だけ）
NC, MC, T_END = 12, 3, 1.0
TYPES = ["g の形（√質量を掛けた変数）", "u の形（速度の変数）"]
TG, TU = TYPES

TOOLS = {
    "T1": {"長さ": "該当しない：12 × 12 の行列の代数"},
    "T2": {"長さ": "ステップ数 64"},
    "T3": {"長さ": "ステップ数 16"},
    "S1 感度": {"長さ": "ステップ数 64"},
    "M0": {"長さ": "ステップ数 8・16・32（印字だけ）"},
}

PRED = {
    "E1 g の形では、代数的に安定な方式は、質量が時間で変わっても、エネルギー ½Σ m u² を増やさない。M = 0 の方式（MID・G2）は、運動量 Σ m u も厳密に保つ": {
        "線": "g の形、S-b・L3C・R2A・MID・G2 × ν = 0・0.05 × θ = 0・1 × ステップ数 8・32：全てのステップで、エネルギーの比 ≤ 1 + 1e-12。"
              "MID・G2 は、全ての組で、運動量の変化 ÷ |運動量| ≤ 1e-11。ν = 0・θ = 0 の MID・G2 で、1 − エネルギーの比 ≤ 1e-6（射影の分だけ）",
        "見積もり": "g の形は、時間に依らない内積の中の式（83.1 節）：`(G_i, K_i) = (G_i, A_i G_i) ≤ 0`（段の拘束 `C_i G_i = 0` で圧力は仕事をしない）。"
                  "代数的な安定のエネルギーの恒等式（81 節）と、終わりの直交の射影（ノルムを増やさない）。運動量 `sᵀg` は (s, g) の双 1 次の量：M = 0 の方式は、双 1 次の不変量を保つ（Cooper の条件）。"
                  "射影は、D 1 = 0 なので運動量を変えない",
        "感度": "S1 感度",
        "時刻": "t = T = 1（Δt = T ÷ ステップ数）",
        "退化": "質量が正でなくなった組は読まない（m の最小 > 0.05 を道具の行で見る）",
        "床": "該当しない：比 1 との差・丸めを読む行",
        "型": [TG],
        "軸": {"方式": ["S-b", "L3C", "R2A", "MID", "G2"], "粘性": [0.0, 0.05], "θ": [0.0, 1.0], "ステップ数": [8, 32]},
        "最小": {TG: "該当しない：見積もりではなく、定理（83.2 節の補題 119-1・119-2）。この読む行そのものが最小の組"},
    },
}


# ----------------------------------------------------------- 模型 -----------------------------------------------------------
def model(const_flux=False, om=1.3):
    rng = np.random.default_rng(119)
    i = np.arange(NC)
    m0 = 1.5 + np.cos(2 * math.pi * i / NC + 0.4)                          # 0.5〜2.5
    ph = 2 * math.pi * i / NC
    if const_flux:
        Ff = lambda t: np.full(NC, 0.7)                                    # noqa: E731
        IF = lambda t: np.full(NC, 0.7 * t)                                # noqa: E731
    else:
        Ff = lambda t: 1.0 + 0.5 * np.sin(ph + om * t)                     # noqa: E731  面 f（セル f と f + 1 の間）の質量の流束
        IF = lambda t: t - 0.5 * (np.cos(ph + om * t) - np.cos(ph)) / om   # noqa: E731
    Dm = rng.standard_normal((MC, NC))
    Dm -= Dm.mean(axis=1, keepdims=True)
    K = 2 * np.eye(NC) - np.roll(np.eye(NC), 1, axis=0) - np.roll(np.eye(NC), -1, axis=0)
    u0 = rng.standard_normal(NC)
    return {"m0": m0, "F": Ff, "IF": IF, "D": Dm, "K": K, "u0": u0}


def dflux(F):
    return F - np.roll(F, 1)                                               # (Δ𝓕)_i = 𝓕_i − 𝓕_{i−1}


def Lmat(F, theta):
    """`L u = −Δ(𝓕 ĉ(u)) + ½ u Δ𝓕`、`ĉ_f = ½(u_f + u_{f+1}) − ½θ(u_{f+1} − u_f)`（𝓕 > 0）。"""
    I = np.eye(NC)
    R = np.roll(I, -1, axis=0)                                             # (R u)_f = u_{f+1}
    Cf = 0.5 * (I + R) - 0.5 * theta * (R - I)                             # 面の値
    FC = F[:, None] * Cf
    return -(FC - np.roll(FC, 1, axis=0)) + 0.5 * np.diag(dflux(F))


def exact_m(P, t):
    return P["m0"] - dflux(P["IF"](t))


def proj(g, C):
    return g - C.T @ np.linalg.solve(C @ C.T, C @ g)


def march_g(P, name, steps, nu, theta, record=False):
    """g の形：(s, g) の組に Runge–Kutta。返す：(s, g)（、エネルギーの比の最大、運動量の変化の最大 ÷ |運動量|、1 − エネルギーの比の最大）。"""
    A, b = TAB[name]
    c = A.sum(axis=1)
    ns = b.size
    tau = T_END / steps
    D, K = P["D"], P["K"]
    s = np.sqrt(P["m0"])
    g = proj(s * P["u0"], D / s[None, :])
    t = 0.0
    rmax, pmax, loss = 0.0, 0.0, 0.0
    for _ in range(steps):
        dF = [dflux(P["F"](t + c[i] * tau)) for i in range(ns)]
        Ss = [s.copy() for _ in range(ns)]
        for _it in range(200):                                             # s の段（s だけの式）：不動点の反復
            ds = [-dF[i] / (2 * Ss[i]) for i in range(ns)]
            new = [s + tau * sum(A[i, j] * ds[j] for j in range(ns)) for i in range(ns)]
            dlt = max(float(np.abs(new[i] - Ss[i]).max()) for i in range(ns))
            Ss = new
            if dlt < 1e-15:
                break
        ds = [-dF[i] / (2 * Ss[i]) for i in range(ns)]
        s1 = s + tau * sum(b[i] * ds[i] for i in range(ns))
        As = [(Lmat(P["F"](t + c[i] * tau), theta) - nu * K) / Ss[i][:, None] / Ss[i][None, :] for i in range(ns)]
        Cs = [D / Ss[i][None, :] for i in range(ns)]
        nb = NC + MC                                                       # 未知数：段ごとの (K_i, p_i)
        big = np.zeros((ns * nb, ns * nb))
        rhs = np.zeros(ns * nb)
        for i in range(ns):
            r0 = i * nb
            big[r0:r0 + NC, r0:r0 + NC] += np.eye(NC)
            big[r0:r0 + NC, r0 + NC:r0 + nb] = Cs[i].T
            for j in range(ns):
                c0 = j * nb
                big[r0:r0 + NC, c0:c0 + NC] -= tau * A[i, j] * As[i]      # K_i − A_i (g + τ Σ a_ij K_j) + C_iᵀ p_i = 0
                big[r0 + NC:r0 + nb, c0:c0 + NC] += tau * A[i, j] * Cs[i]  # C_i (g + τ Σ a_ij K_j) = 0
            rhs[r0:r0 + NC] = As[i] @ g
            rhs[r0 + NC:r0 + nb] = -Cs[i] @ g
        if name == "EE":                                                   # 陽的：拘束は、段の微分に課す（C K = 0）
            for i in range(ns):
                r0 = i * nb
                big[r0 + NC:r0 + nb, :] = 0.0
                big[r0 + NC:r0 + nb, r0:r0 + NC] = Cs[i]
                rhs[r0 + NC:r0 + nb] = 0.0
        sol = np.linalg.solve(big, rhs)
        Ks = [sol[i * nb:i * nb + NC] for i in range(ns)]
        g1 = g + tau * sum(b[i] * Ks[i] for i in range(ns))
        e_pre = float(g1 @ g1)
        g1 = proj(g1, D / s1[None, :])
        if record:
            e0, e1 = float(g @ g), float(g1 @ g1)
            rmax = max(rmax, e1 / e0)
            loss = max(loss, 1.0 - e1 / e0)
            p0, p1 = float(s @ g), float(s1 @ g1)
            pmax = max(pmax, abs(p1 - p0) / max(abs(p0), 1e-300))
        s, g, t = s1, g1, t + tau
    return (s, g, rmax, pmax, loss) if record else (s, g)


def march_u(P, name, steps, nu, theta, record=False):
    """u の形：`m(t) u′ = −Δ(𝓕 ĉ) + u Δ𝓕 − ν K u − Dᵀ p`（質量は段の時刻の厳密な値）。返す：u（、エネルギー ½Σ m u² の比の最大）。"""
    A, b = TAB[name]
    c = A.sum(axis=1)
    ns = b.size
    tau = T_END / steps
    D, K = P["D"], P["K"]
    u = P["u0"] - D.T @ np.linalg.solve(D @ D.T, D @ P["u0"])
    m0 = exact_m(P, 0.0)
    u = u - (D.T @ np.linalg.solve(D @ (D.T / m0[:, None]), D @ u)) / m0  # 質量の内積で直交に（g の形の始めの値と同じ）
    t = 0.0
    rmax = 0.0
    for _ in range(steps):
        nb = NC + MC
        big = np.zeros((ns * nb, ns * nb))
        rhs = np.zeros(ns * nb)
        for i in range(ns):
            ti = t + c[i] * tau
            F = P["F"](ti)
            Bi = (Lmat(F, theta) + 0.5 * np.diag(dflux(F)) - nu * K) / exact_m(P, ti)[:, None]   # u′ = B u − m⁻¹ Dᵀ p
            Gi = D.T / exact_m(P, ti)[:, None]
            r0 = i * nb
            big[r0:r0 + NC, r0:r0 + NC] += np.eye(NC)
            big[r0:r0 + NC, r0 + NC:r0 + nb] = Gi
            for j in range(ns):
                c0 = j * nb
                big[r0:r0 + NC, c0:c0 + NC] -= tau * A[i, j] * Bi
                big[r0 + NC:r0 + nb, c0:c0 + NC] += tau * A[i, j] * D
            rhs[r0:r0 + NC] = Bi @ u
            rhs[r0 + NC:r0 + nb] = -D @ u
        sol = np.linalg.solve(big, rhs)
        u1 = u + tau * sum(b[i] * sol[i * nb:i * nb + NC] for i in range(ns))
        if record:
            e0 = float(exact_m(P, t) @ u ** 2)
            e1 = float(exact_m(P, t + tau) @ u1 ** 2)
            rmax = max(rmax, e1 / e0)
        u, t = u1, t + tau
    return (u, rmax) if record else u


_REF = {}


def ref_u(P, nu, theta, key):
    if key not in _REF:
        s, g = march_g(P, "G2", 2048, nu, theta)
        _REF[key] = g / s
    return _REF[key]


def tools():
    ok = {}
    P = model()
    F = P["F"](0.3)
    L0, L1 = Lmat(F, 0.0), Lmat(F, 1.0)
    a = float(np.abs(L0 + L0.T).max())
    ev = float(np.linalg.eigvalsh(-(L1 + L1.T) / 2).min())
    u = np.random.default_rng(1).standard_normal(NC)
    fl = abs(float((L0 @ u - 0.5 * u * dflux(F)).sum()))
    d1 = max(float(np.abs(P["D"] @ np.ones(NC)).max()), float(np.abs(P["K"] @ np.ones(NC)).max()))
    ok["T1"] = a <= 1e-13 and ev >= -1e-13 and fl <= 1e-12 and d1 <= 1e-13
    print("(T1) θ = 0：L + Lᵀ の最大 %.1e。θ = 1：−(L + Lᵀ)/2 の最小の固有値 %.2e。流束の形の和 %.1e。D 1・K 1 %.1e  %s" % (a, ev, fl, d1, "当たり" if ok["T1"] else "外れ"))
    s, g = march_g(P, "G2", 64, 0.0, 0.0)
    dm = float(np.abs(s * s - exact_m(P, T_END)).max())
    mmin = float(min(exact_m(P, t).min() for t in np.linspace(0, T_END, 65)))
    ok["T2"] = dm <= 1e-8 and mmin > 0.05
    print("(T2) 質量：G2・64 ステップの s² と厳密な m(T) の差 %.1e。m の最小 %.3f  %s" % (dm, mmin, "当たり" if ok["T2"] else "外れ"))
    Pc = model(const_flux=True)
    sc, gc = march_g(Pc, "S-a", 16, 0.05, 0.0)
    uc = march_u(Pc, "S-a", 16, 0.05, 0.0)
    d3 = float(np.abs(gc / sc - uc).max())
    ok["T3"] = d3 <= 1e-11
    print("(T3) 質量が一定：g の形と u の形の S-a の解の差 %.1e  %s" % (d3, "当たり" if ok["T3"] else "外れ"))
    r = march_g(P, "EE", 64, 0.0, 0.0, record=True)[2] - 1.0
    ok["S1 感度"] = r >= 1e-6
    print("(S1 感度) 陽的 Euler・g の形・ν = 0・θ = 0：エネルギーの比の最大 − 1 = %+.3e  %s" % (r, "当たり" if ok["S1 感度"] else "外れ"))
    ru = ref_u(P, 0.05, 0.0, "a")
    for name in ("S-a", "S-b", "L3C", "MID", "G2"):
        row = []
        for st in (8, 16, 32):
            s, g, rmax, pmax, loss = march_g(P, name, st, 0.0, 0.0, record=True)
            sv, gv = march_g(P, name, st, 0.05, 0.0)
            row.append((rmax - 1.0, pmax, float(np.abs(gv / sv - ru).max())))
        print("(M0) g の形・%s：ν = 0・θ = 0 のエネルギーの比の最大 − 1 = %s｜運動量の変化 %s｜時間の誤差（ν = 0.05）%s（比 %.2f・%.2f）"
              % (name, "・".join("%+.1e" % x[0] for x in row), "・".join("%.1e" % x[1] for x in row), "・".join("%.2e" % x[2] for x in row),
                 row[0][2] / row[1][2], row[1][2] / row[2][2]))
    for name in ("S-a", "S-b", "L3C", "MID"):
        row = [march_u(P, name, st, 0.0, 0.0, record=True)[1] - 1.0 for st in (8, 16, 32)]
        print("(M0) u の形・%s：ν = 0・θ = 0 のエネルギーの比の最大 − 1 = %s" % (name, "・".join("%+.2e" % x for x in row)))
    ok["M0"] = True
    return ok


def main():
    res = {}
    P = model()
    worst, pw, lw = 0.0, 0.0, 0.0
    for name in ("S-b", "L3C", "R2A", "MID", "G2"):
        for nu in (0.0, 0.05):
            for th in (0.0, 1.0):
                for st in (8, 32):
                    s, g, rmax, pmax, loss = march_g(P, name, st, nu, th, record=True)
                    worst = max(worst, rmax - 1.0)
                    if name in ("MID", "G2"):
                        pw = max(pw, pmax)
                        if nu == 0.0 and th == 0.0:
                            lw = max(lw, loss)
    hit = worst <= 1e-12 and pw <= 1e-11 and lw <= 1e-6
    print("E1：g の形・代数的に安定な 5 つの方式・40 組：エネルギーの比の最大 − 1 の最大 %+.2e。MID・G2 の運動量の変化の最大 %.1e、ν = 0・θ = 0 の 1 − 比 の最大 %.1e  %s"
          % (worst, pw, lw, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("E1")][0]] = hit
    return res


if __name__ == "__main__":
    entry9(tools, main, {}, PRED, TOOLS, __file__)
