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
  （段 1 の後に書く）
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
    return res


if __name__ == "__main__":
    entry9(tools, main, {}, PRED, TOOLS, __file__)
