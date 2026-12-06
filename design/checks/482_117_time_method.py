"""#482 順 117（B 7458021633。行：G3。順 115 の続き）：(1) 2 次以上で代数的に安定な、既に在る時間の方式の表の材料、(2) いまの SDIRK2 の
「1 ステップの増え」が、長い時間で積もるか・上限が在るか。#518 の 81 節。門つき（`_template.entry9`）。**新しい方式の設計はしない**（既に在る方式の、
係数の表から性質を計算で出すだけ。係数は D の記憶：次数の条件を台本で確かめる。原著は開いていない）。
方式（空間）：順 115 と同じ（`482_115_time_energy.py` の部品を呼ぶ。CCD の粘性 `D₂`、CCD から導いた `δ = D₀T₆`・補間 `ι`、歪対称の分けた形。点の値・周期・単相）。
時間の方式（係数の表 A・b。c = A の行の和）
  S-a  いまの形：SDIRK2、γ = 1 − 1/√2、A = [[γ, 0], [1 − γ, γ]]、b = (1 − γ, γ)（最後の段が更新）
  S-b  同じ γ の、対称な重みの SDIRK2：A = [[γ, 0], [1 − 2γ, γ]]、b = (1/2, 1/2)（Crouzeix・Nørsett の族。γ ≥ 1/4 で代数的に安定、と D は記憶）
  MID  陰的な中点（Gauss の 1 段）：A = [[1/2]]、b = (1)
  TR   台形（Lobatto IIIA の 2 段）：A = [[0, 0], [1/2, 1/2]]、b = (1/2, 1/2)
  G2   Gauss の 2 段（4 次）、R2A Radau IIA の 2 段（3 次）、L3C Lobatto IIIC の 2 段（2 次）：段が連成する（完全に陰的）
(2) の主張（補題 117-1。81.2 節）：S-a を、線形の式 `z′ = A(t) z`（A(t) の対称な部分 ≤ 0）に当てると、直した量 `Ẽ_n = ‖z_n‖² + μ Δt² ‖A(t_n) z_n‖²`
  （μ = γ² = 0.0858）について、**`Ẽ_{n+1} ≤ Ẽ_n + μ Δt² (‖A(t_n + γΔt) z_n‖² − ‖A(t_n) z_n‖²)`**（厳密）。A が時間に依らなければ `Ẽ` は増えない。

型（見込みを当てる配置の型）
  (V) 時間で変わる運ぶ場（歪対称の形）。(S) 定常の運ぶ場。
道具の行（`--tools`）
  (T1) 係数の表の性質（計算）：次数の条件（2 次：`b·1 = 1`、`b·c = 1/2`。3 次：`b·c² = 1/3`、`b·Ac = 1/6`）の残差、代数的な安定の行列
       `M = BA + AᵀB − bbᵀ` の最小の固有値、`R(∞)`（z = −1e9 での安定関数）、最後の段が更新か。既知の答え：S-a の M = diag(−0.0858, +0.0858)（順 115 の値）、
       MID・G2 の M = 0、G2 が 4 次・R2A が 3 次、TR の M の最小の固有値 < 0。
  (T2) 一般の DIRK の刻みの関数が、順 115 の SDIRK2 の関数と同じ値を出す（S-a。差 ≤ 1e-13）。
  (S1 感度) ノルムの物差しが増えを見る：S-a・非自励・ν = 0・N = 8・CFL 0.5・ΩΔt = 1 で、比の最大 − 1 が、順 115 の記録 +1.326e-03 に相対 1e-3。
  (M0) 型ごとの最小の組（印字）：S-b の時間の誤差（N = 8、ステップ数 4・8・16）、S-a の直した量の不等式の残差（N = 8）。

見込み：下の PRED。**段 1（このコミット）は、定理の見込み R1（補題 117-1 の不等式）だけ。M0 の後、段 2 で S-b・MID の見込みを足す。**

実行の記録
  段 1（197cd96。`--tools`、数秒）：道具の行は全て当たり。
    (T1) 次数／M の固有値／R(∞)／最後の段が更新／DIRK：S-a 2／−0.0858〜+0.0858／0／はい／はい。**S-b 2／0〜+0.0858／0／いいえ／はい**。
         MID 2／0／−1／いいえ／はい。TR 2／−0.25〜+0.25／−1／はい／はい。G2 4／0／+1／いいえ／いいえ。R2A 3／0〜+0.125／0／はい／いいえ。
         L3C 2／0〜+0.5／0／はい／いいえ。
    (T2) 一般の刻みの関数と順 115 の関数の差 4.3e-15。(S1) +1.3260e-03（順 115 の記録と同じ）。
    (M0) 時間の誤差（N = 8、ステップ数 4・8・16）：S-b 2.1706e-04・5.3593e-05・1.3327e-05（比 4.05・4.02）、MID 4.4206e-04・1.0966e-04・2.7356e-05（4.03・4.01）。
         非自励・N = 8・ν = 0 の比の最大 − 1（CFL 0.5・5 × ΩΔt 1・0.25）：S-a +1.326e-03・−1.178e-02・+1.644e-04・+3.553e-04、
         S-b −1.157e-04・−1.420e-02・−9.560e-05・−2.838e-03、MID 0〜2e-16。S-a の不等式の残差 −1.7e-04〜−3.4e-02（全て負）。
  段 2（db57c80。見込み R2・R3 を固定）→ 読む行（`--read`、数秒）：**見込み 3 本、外れ 0 本**。`--ack … 0`。
    R1 当たり：S-a の不等式の残差の最大 −1.10e-15（非自励 32 組）・+2.55e-15（自励 8 組）
    R2 当たり：非自励 24 組の比の最大 − 1：S-b +1.35e-14、MID +8.88e-16。MID・ν = 0 の |比 − 1| ≤ 8.9e-16
    R3 当たり：S-b 5.4842e-05・1.3605e-05・3.3897e-06・8.4610e-07（比 4.031・4.014・4.006。S-a に対して 1.96・1.95・1.94・1.94）、
              MID 1.1198e-04・2.7890e-05・6.9659e-06・1.7411e-06（4.015・4.004・4.001。3.99）
  測るだけの行 `--measure long`（db57c80。非自励・歪対称・ν = 0・N = 12、4000 ステップ。CFL・ΩΔt = 0.5・1／0.5・0.25／2・1／2・0.25）：
    ノルムの最大 ÷ 始め：S-a 1.001088・1.000000・1.000000・1.000000、S-b・MID 1.000000。終わりのノルム：S-a 0.7206・0.5841・0.0784・0.0783、
    S-b 0.5958・0.5750・0.0784・0.0783、MID 1.000000。S-a の Ẽ の最大 ÷ 始め 1.000000（4 組とも）。上限の指数（正の増えの和）1.060・0.277・1.255・0.451。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry9  # noqa: E402

_spec = importlib.util.spec_from_file_location("p115", os.path.join(_here, "482_115_time_energy.py"))
P115 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P115)
GAM, NU, T_END = P115.GAM, P115.NU, P115.T_END
S3, S6 = math.sqrt(3.0), math.sqrt(6.0)
TAB = {
    "S-a": (np.array([[GAM, 0.0], [1 - GAM, GAM]]), np.array([1 - GAM, GAM])),
    "S-b": (np.array([[GAM, 0.0], [1 - 2 * GAM, GAM]]), np.array([0.5, 0.5])),
    "MID": (np.array([[0.5]]), np.array([1.0])),
    "TR": (np.array([[0.0, 0.0], [0.5, 0.5]]), np.array([0.5, 0.5])),
    "G2": (np.array([[0.25, 0.25 - S3 / 6], [0.25 + S3 / 6, 0.25]]), np.array([0.5, 0.5])),
    "R2A": (np.array([[5.0 / 12, -1.0 / 12], [0.75, 0.25]]), np.array([0.75, 0.25])),
    "L3C": (np.array([[0.5, -0.5], [0.5, 0.5]]), np.array([0.5, 0.5])),
}
TYPES = ["時間で変わる運ぶ場（歪対称）", "定常の運ぶ場（歪対称）"]
TV, TS = TYPES

TOOLS = {
    "T1": {"長さ": "該当しない：係数の表の代数"},
    "T2": {"長さ": "N = 8、8 ステップ"},
    "S1 感度": {"長さ": "N = 8、40 ステップ（順 115 の記録と同じ組）"},
    "M0": {"長さ": "N = 8（印字だけ）"},
}

PRED = {
    "R1 補題 117-1：いまの SDIRK2 では、直した量 Ẽ = ‖z‖² + μΔt²‖A(t)z‖² が、作用素の時間の変化の分しか増えない": {
        "線": "S-a、歪対称・非自励、N = 8・12 × ν = 0・0.05 × CFL 0.5・5 × ΩΔt = 1・0.25、40 ステップ：全てのステップで "
              "`Ẽ_{n+1} − Ẽ_n − μΔt²(‖A(t_n + γΔt) z_n‖² − ‖A(t_n) z_n‖²) ≤ 1e-12 × Ẽ_n`。自励（ΩΔt = 0）では `Ẽ_{n+1} ≤ Ẽ_n (1 + 1e-12)`",
        "見積もり": "エネルギーの恒等式（順 115 の補題 115-3 (b)）で、最後の段が更新なので `K₂ = A(t_{n+1}) z_{n+1}`、`K₁ = A₁(I − γΔtA₁)⁻¹ z_n`。"
                  "A₁ の対称な部分 ≤ 0 なら `(I − γΔtA₁)⁻¹` は縮小で A₁ と交換：`‖K₁‖ ≤ ‖A₁ z_n‖`（81.2 節の証明）",
        "感度": "S1 感度",
        "時刻": "該当しない：力の無い 40 ステップ",
        "退化": "該当しない",
        "床": "該当しない：不等式の残差（丸め）を読む行",
        "型": [TV, TS],
        "軸": {"格子": [8, 12], "粘性": [0.0, 0.05], "CFL": [0.5, 5.0], "ΩΔt": [1.0, 0.25]},
        "最小": {TV: "該当しない：見積もりではなく、証明した不等式（81.2 節）の値。この読む行そのものが最小の組",
                 TS: "該当しない：同じ（自励は A₁ = A₀ の特別な場合）"},
    },
    # ---- 段 2（道具の行 M0〔版 197cd96〕の後に足して固定。R1 は変えていない）
    "R2 代数的に安定な方式（S-b・MID）では、運ぶ場が時間で変わっても、質量のノルムは増えない。MID は ν = 0 で厳密に保つ": {
        "線": "歪対称・非自励、N = 8・12 × ν = 0・0.05 × CFL 0.5・5・50 × ΩΔt = 1・0.25、40 ステップ：S-b・MID とも、ステップごとのノルムの比の最大 ≤ 1 + 1e-12。"
              "MID は、ν = 0 の全ての組で |比 − 1| ≤ 1e-12",
        "見積もり": "代数的な安定（M ≥ 0）と、エネルギーの恒等式 `Δ‖z‖² = 2Δt Σ b_i (Z_i, K_i) − Δt² KᵀMK`：対称な部分 ≤ 0 の、時間で変わる線形の作用素で、増えない。"
                  "MID は M = 0・b > 0：歪対称なら変化 0。道具の行 T1：S-b の M の固有値 0〜+0.0858、MID の M = 0",
        "感度": "S1 感度",
        "時刻": "該当しない：力の無い 40 ステップ",
        "退化": "該当しない",
        "床": "該当しない：比 1 との差を読む行",
        "型": [TV],
        "軸": {"格子": [8, 12], "粘性": [0.0, 0.05], "CFL": [0.5, 5.0, 50.0], "ΩΔt": [1.0, 0.25], "方式": ["S-b", "MID"]},
        "最小": {TV: "該当しない：見積もりではなく、定理（代数的な安定 ⇒ 単調）の値。この読む行そのものが最小の組。M0 に N = 8 の 4 組の値（S-b −1.2e-4〜−1.4e-2、MID 0〜2e-16）"},
    },
    "R3 S-b・MID は時間 2 次。誤差の定数は、いまの形（S-a）の約 2 倍（S-b）・約 4 倍（MID）": {
        "線": "定常の運ぶ場・歪対称、N = 12、ステップ数 8・16・32・64：S-b・MID の時間の誤差の比 3 つが [3.7, 4.3]。"
              "同じステップ数での誤差の比：S-b ÷ S-a が [1.5, 2.5]、MID ÷ S-a が [3.0, 5.0]（4 つのステップ数とも）",
        "見積もり": "3 つとも古典の次数 2（道具の行 T1）。M0（N = 8）：S-b 2.1706e-04・5.3593e-05・1.3327e-05（比 4.05・4.02）、MID 4.4206e-04・1.0966e-04・2.7356e-05（4.03・4.01）、"
                  "S-a（順 115 の M0）1.1146e-04・2.7770e-05・6.9370e-06：比は 1.93〜1.95・3.95〜3.97",
        "感度": "S1 感度",
        "時刻": "t = T = 0.25、Δt = T ÷ ステップ数（厳密）",
        "退化": "該当しない",
        "床": 1000,
        "型": [TS],
        "軸": {"ステップ数": [8, 16, 32, 64], "方式": ["S-b", "MID"]},
        "最小": {TS: {"組": "この台本の M0：N = 8、ステップ数 4・8・16：S-b の比 4.05・4.02、MID 4.03・4.01。S-b ÷ S-a = 1.95・1.93・1.92、MID ÷ S-a = 3.97・3.95・3.94", "値": 1.93, "式": 2.0,
                      "軸の値": {"ステップ数": [4, 8, 16], "方式": ["S-b", "MID"]}}},
    },
}


# ----------------------------------------------------------- 係数の表の性質 -----------------------------------------------------------
def props(name):
    A, b = TAB[name]
    c = A.sum(axis=1)
    one = np.ones(b.size)
    o2 = max(abs(b @ one - 1), abs(b @ c - 0.5))
    o3 = max(abs(b @ c ** 2 - 1.0 / 3), abs(b @ (A @ c) - 1.0 / 6))
    o4 = max(abs(b @ c ** 3 - 0.25), abs(b @ (c * (A @ c)) - 0.125), abs(b @ (A @ c ** 2) - 1.0 / 12), abs(b @ (A @ (A @ c)) - 1.0 / 24))
    M = np.diag(b) @ A + A.T @ np.diag(b) - np.outer(b, b)
    ev = np.linalg.eigvalsh((M + M.T) / 2)
    z = -1e9
    Rinf = 1.0 + z * float(b @ np.linalg.solve(np.eye(b.size) - z * A, one))
    stiff = bool(np.abs(A[-1] - b).max() <= 1e-14)
    dirk = bool(np.abs(np.triu(A, 1)).max() <= 1e-14)
    order = 4 if max(o2, o3, o4) <= 1e-12 else 3 if max(o2, o3) <= 1e-12 else 2 if o2 <= 1e-12 else 1
    return {"order": order, "Mmin": float(ev.min()), "Mmax": float(ev.max()), "Rinf": Rinf, "stiff": stiff, "dirk": dirk, "M": M}


def step_rk(name, A_of_t, z, tau, steps, g_of_t=None, record=False):
    """一般の Runge–Kutta（係数の表 TAB[name]）を、線形の式 `z′ = A(t) z + g(t)` に。DIRK は段ごとに、段が連成する物はまとめて解く。
    record：ステップごとのノルムの比の最大（、S-a では補題 117-1 の不等式の残差の最大）。"""
    A, b = TAB[name]
    c = A.sum(axis=1)
    s, m = b.size, z.size
    I = np.eye(m)
    t = 0.0
    rmax, lmax = 0.0, -1e300
    mu = GAM * GAM
    for _ in range(steps):
        As = [A_of_t(t + c[i] * tau) for i in range(s)]
        gs = [g_of_t(t + c[i] * tau) if g_of_t else np.zeros(m) for i in range(s)]
        if np.abs(np.triu(A, 1)).max() <= 1e-14:
            K = []
            for i in range(s):
                base = z + tau * sum(A[i, j] * K[j] for j in range(i))
                if abs(A[i, i]) > 0:
                    Zi = np.linalg.solve(I - A[i, i] * tau * As[i], base + A[i, i] * tau * gs[i])
                else:
                    Zi = base
                K.append(As[i] @ Zi + gs[i])
        else:
            big = np.eye(s * m)
            rhs = np.zeros(s * m)
            for i in range(s):
                for j in range(s):
                    big[i * m:(i + 1) * m, j * m:(j + 1) * m] -= tau * A[i, j] * As[i]
                rhs[i * m:(i + 1) * m] = As[i] @ z + gs[i]
            Kv = np.linalg.solve(big, rhs)
            K = [Kv[i * m:(i + 1) * m] for i in range(s)]
        zn = z + tau * sum(b[i] * K[i] for i in range(s))
        if record:
            e0, e1 = float(z @ z), float(zn @ zn)
            rmax = max(rmax, math.sqrt(e1 / e0))
            if name == "S-a":
                A0, A1, A2 = A_of_t(t), As[0], A_of_t(t + tau)
                E0 = e0 + mu * tau * tau * float((A0 @ z) @ (A0 @ z))
                E1 = e1 + mu * tau * tau * float((A2 @ zn) @ (A2 @ zn))
                lmax = max(lmax, (E1 - E0 - mu * tau * tau * (float((A1 @ z) @ (A1 @ z)) - float((A0 @ z) @ (A0 @ z)))) / E0)
        z = zn
        t += tau
    return (z, rmax, lmax) if record else z


def tv_ops(n, nu):
    O = P115.ops(n)
    Z = O["Z"]
    F0 = Z @ (Z.T @ P115.w_exact(n))
    F1 = Z @ (Z.T @ P115.w_exact(n, amp=1.0, mean=(0.0, 0.0), ph=(2.1, 1.3)))
    A0 = Z.T @ (nu * P115.lap2(O) - P115.adv(O, F0, "s")) @ Z
    A1 = -Z.T @ P115.adv(O, F1, "s") @ Z
    return A0, A1, n * (np.abs(F0).max() + np.abs(F1).max())


def run_tv(name, n, nu, cfl, om, steps=40, seed=3, total=False):
    A0, A1, speed = tv_ops(n, nu)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(A0.shape[0])
    z /= np.linalg.norm(z)
    tau = cfl / speed
    out = step_rk(name, (lambda t: A0 + math.cos(om * t / tau) * A1) if om else (lambda t: A0 + A1), z, tau, steps, record=True)
    return float(np.linalg.norm(out[0])) if total else out[1:]


def time_err(name, n, steps, form="s"):
    O, Z, Az, F = P115.reduced(n, form)
    g = Z.T @ P115.forcing0(n)
    z0 = Z.T @ P115.u_exact(n, 0.0)
    zT = P115.space_error(n, form)[1]
    z = step_rk(name, lambda t: Az, z0, T_END / steps, steps, lambda t: g * math.exp(-t))
    return float(np.abs(Z @ (z - zT)).max())


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    P = {k: props(k) for k in TAB}
    for k, p in P.items():
        print("(T1) %-3s：次数 %d、M の固有値 %+.4f〜%+.4f、R(∞) = %+.3f、最後の段が更新 %s、段が連成しない（DIRK）%s"
              % (k, p["order"], p["Mmin"], p["Mmax"], p["Rinf"], p["stiff"], p["dirk"]))
    Ma = P["S-a"]["M"]
    ok["T1"] = (abs(Ma[0, 0] + 0.0858) <= 1e-4 and abs(Ma[1, 1] - 0.0858) <= 1e-4 and abs(Ma[0, 1]) <= 1e-14 and abs(P["MID"]["Mmin"]) <= 1e-14
                and max(abs(P["G2"]["Mmin"]), abs(P["G2"]["Mmax"])) <= 1e-14 and P["G2"]["order"] == 4 and P["R2A"]["order"] == 3 and P["TR"]["Mmin"] < -1e-3)
    print("(T1) 既知の答え（S-a の M、MID・G2 の M = 0、G2 4 次、R2A 3 次、TR は代数的に安定でない）  %s" % ("当たり" if ok["T1"] else "外れ"))
    O, Z, Az, F = P115.reduced(8, "s")
    z0 = Z.T @ P115.u_exact(8, 0.0)
    g = Z.T @ P115.forcing0(8)
    a = P115.sdirk(lambda t: Az, z0, T_END / 8, 8, lambda t: g * math.exp(-t))
    b_ = step_rk("S-a", lambda t: Az, z0, T_END / 8, 8, lambda t: g * math.exp(-t))
    d2 = float(np.abs(a - b_).max())
    ok["T2"] = d2 <= 1e-13
    print("(T2) 一般の刻みの関数と、順 115 の SDIRK2 の関数の差 %.1e  %s" % (d2, "当たり" if ok["T2"] else "外れ"))
    r = run_tv("S-a", 8, 0.0, 0.5, 1.0)[0] - 1.0
    ok["S1 感度"] = abs(r / 1.326e-3 - 1) <= 1e-3
    print("(S1 感度) S-a・非自励・N = 8・CFL 0.5・ΩΔt = 1：比の最大 − 1 = %+.4e（順 115 の記録 +1.326e-03）  %s" % (r, "当たり" if ok["S1 感度"] else "外れ"))
    for name in ("S-b", "MID"):
        te = [time_err(name, 8, st) for st in (4, 8, 16)]
        print("(M0) %s：時間の誤差 N = 8、ステップ数 4・8・16：%.4e・%.4e・%.4e（比 %.2f・%.2f）" % (name, te[0], te[1], te[2], te[0] / te[1], te[1] / te[2]))
    for om in (1.0, 0.25):
        for cfl in (0.5, 5.0):
            rr = {nm: run_tv(nm, 8, 0.0, cfl, om)[0] - 1.0 for nm in ("S-a", "S-b", "MID")}
            lm = run_tv("S-a", 8, 0.0, cfl, om)[1]
            print("(M0) 非自励・N = 8・ν = 0・CFL %.1f・ΩΔt = %.2f：比の最大 − 1：S-a %+.3e、S-b %+.3e、MID %+.3e。S-a の不等式の残差の最大 %+.1e" % (cfl, om, rr["S-a"], rr["S-b"], rr["MID"], lm))
    ok["M0"] = True
    return ok


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def main():
    res = {}
    key = lambda p: [k for k in PRED if k.startswith(p)][0]                # noqa: E731
    worst, worst_auto = -1e300, -1e300
    for n in (8, 12):
        for nu in (0.0, NU):
            for cfl in (0.5, 5.0):
                for om in (1.0, 0.25):
                    worst = max(worst, run_tv("S-a", n, nu, cfl, om)[1])
                A0, A1, speed = tv_ops(n, nu)
                rng = np.random.default_rng(3)
                z = rng.standard_normal(A0.shape[0])
                z /= np.linalg.norm(z)
                out = step_rk("S-a", lambda t: A0 + A1, z, cfl / speed, 40, record=True)
                worst_auto = max(worst_auto, out[2])
    hit = worst <= 1e-12 and worst_auto <= 1e-12
    print("R1：S-a の、直した量の不等式の残差の最大：非自励 32 組 %+.2e、自励 8 組 %+.2e  %s" % (worst, worst_auto, "当たり" if hit else "外れ"))
    res[key("R1")] = hit
    wb, wm, wm0 = -1.0, -1.0, 0.0
    for n in (8, 12):
        for nu in (0.0, NU):
            for cfl in (0.5, 5.0, 50.0):
                for om in (1.0, 0.25):
                    wb = max(wb, run_tv("S-b", n, nu, cfl, om)[0] - 1.0)
                    rm = run_tv("MID", n, nu, cfl, om)[0] - 1.0
                    wm = max(wm, rm)
                    if nu == 0.0:
                        wm0 = max(wm0, abs(rm))
    hit = wb <= 1e-12 and wm <= 1e-12 and wm0 <= 1e-12
    print("R2：非自励 24 組の、比の最大 − 1 の最大：S-b %+.2e、MID %+.2e。MID・ν = 0 の |比 − 1| の最大 %.1e  %s" % (wb, wm, wm0, "当たり" if hit else "外れ"))
    res[key("R2")] = hit
    te = {nm: [time_err(nm, 12, st) for st in (8, 16, 32, 64)] for nm in ("S-a", "S-b", "MID")}
    hit = True
    for nm, lo, hi in (("S-b", 1.5, 2.5), ("MID", 3.0, 5.0)):
        rt = [te[nm][i] / te[nm][i + 1] for i in range(3)]
        rel = [te[nm][i] / te["S-a"][i] for i in range(4)]
        hit = hit and all(3.7 <= v <= 4.3 for v in rt) and all(lo <= v <= hi for v in rel)
        print("R3：%s：時間の誤差 %s（N = 12、ステップ数 8・16・32・64）、比 %s、S-a に対して %s"
              % (nm, "・".join("%.4e" % v for v in te[nm]), "・".join("%.3f" % v for v in rt), "・".join("%.2f" % v for v in rel)))
    print("R3  %s" % ("当たり" if hit else "外れ"))
    res[key("R3")] = hit
    return res


# ----------------------------------------------------------- 測るだけの行（見込みは無い） -----------------------------------------------------------
def measure_long():
    """(a) いまの形（S-a）の、長い時間（4000 ステップ）での、ノルムと直した量 Ẽ の最大（始めの値で割る）。非自励・歪対称・ν = 0・N = 12。
    (b) 補題 117-1 からの上限 `exp(Σ_n μΔt²(‖A₁z_n‖² − ‖A₀z_n‖²)/Ẽ_n)` の大きさ（測った和）。(c) S-b・MID の同じ組。"""
    n = 12
    A0, A1, speed = tv_ops(n, 0.0)
    mu = GAM * GAM
    rng = np.random.default_rng(3)
    z0 = rng.standard_normal(A0.shape[0])
    z0 /= np.linalg.norm(z0)
    for cfl, om in ((0.5, 1.0), (0.5, 0.25), (2.0, 1.0), (2.0, 0.25)):
        tau = cfl / speed
        Aof = lambda t: A0 + math.cos(om * t / tau) * A1                  # noqa: E731
        out = {}
        for nm in ("S-a", "S-b", "MID"):
            z = z0.copy()
            nmax, emax, ssum = 1.0, 0.0, 0.0
            E0 = None
            for k in range(4000):
                t = k * tau
                if nm == "S-a":
                    a0, a1 = Aof(t), Aof(t + GAM * tau)
                    E = float(z @ z) + mu * tau * tau * float((a0 @ z) @ (a0 @ z))
                    E0 = E if E0 is None else E0
                    emax = max(emax, E / E0)
                    ssum += max(0.0, mu * tau * tau * (float((a1 @ z) @ (a1 @ z)) - float((a0 @ z) @ (a0 @ z))) / E)
                z = step_rk(nm, lambda s_, t0=t: Aof(t0 + s_), z, tau, 1)
                nmax = max(nmax, float(np.linalg.norm(z)))
            out[nm] = (nmax, float(np.linalg.norm(z)), emax, ssum)
        print("CFL %.1f・ΩΔt = %.2f・4000 ステップ：ノルムの最大（÷ 始め）S-a %.6f・S-b %.6f・MID %.6f。終わりのノルム S-a %.4f・S-b %.4f・MID %.6f。"
              "S-a の Ẽ の最大 ÷ 始め %.6f、上限の指数（正の増えの和）%.3e"
              % (cfl, om, out["S-a"][0], out["S-b"][0], out["MID"][0], out["S-a"][1], out["S-b"][1], out["MID"][1], out["S-a"][2], out["S-a"][3]))


if __name__ == "__main__":
    entry9(tools, main, {"long": measure_long}, PRED, TOOLS, __file__)


