"""#482 順 118（B 7458167312。行：G3〔G2 に掛かる〕）：重み (1/2, 1/2) の SDIRK2（81 節の S-b）の「最後の段が更新でない」事が、
拘束・質量が時間に依る時（二相）にどう効くか。#518 の 82 節。門つき（`_template.entry9`）。
模型（**二相の流れではない。構造だけを見る小さい模型**）：質量が時間で変わる、拘束つきの線形の系
    `M(t) u′ = S u + f(t) − Dᵀ p`、`D u = 0`
  u ∈ R^16、D は 5 × 16 の一定の行列（離散の発散の役：時間に依らない）、M(t) = diag(1.5 + cos(ω t + φ_i))（0.5〜2.5：面の質量の役）、
  S = −K + J（K 対称・正定値：粘性の役。J 反対称：輸送の役）、f(t) は滑らかな力。
時間の方式（81 節の係数の表）：S-a（いまの形：最後の段が更新）、S-b（重み (1/2, 1/2)：代数的に安定、最後の段が更新でない）。
  段 i：`M_i (U_i − base_i)/(a_ii Δt) = S U_i + f_i − Dᵀ p_i`、`D U_i = 0`、`base_i = u_n + Δt Σ_{j<i} a_ij K_j`、`K_i = (U_i − base_i)/(a_ii Δt)`。
  更新：`u_{n+1} = u_n + Δt Σ b_i K_i`。**質量を取る時刻** `M_i`：「段の時刻」`M(t_n + c_i Δt)` か、「終わり」`M(t_{n+1})`（基準の模型の修正の段の取り方）。
主張（82.1 節）：(Z1) D が時間に依らない線形の拘束なら、どの `M_i` でも、`D K_i = 0`・`D u_{n+1} = 0`（S-b の更新も、厳密に拘束の中）。
  (Z2) 質量を段の時刻で取れば、どちらの方式も時間 2 次。(Z3) 質量を両方の段で「終わり」に取ると、どちらの方式も 1 次。

道具の行（`--tools`）
  (T1) 基準の解の確かめ：拘束の中の座標に落とした式を `scipy.integrate.solve_ivp`（許容 1e-12・1e-13 の 2 通り）で解いた、t = 1 の解の差 ≤ 1e-9。
  (T2) 質量が一定（ω = 0）の時、S-a の 1 ステップが、81 節の台本の一般の刻みの関数（射影した式に当てた物）と同じ（差 ≤ 1e-12）：段の作りの既知の答え。
  (S1 感度) 物差しが次数を見分ける：質量が一定の時、S-a の誤差の比（ステップ数 16 → 32 → 64）が [3.7, 4.3]、陰的 Euler（1 段・1 次）の比が [1.8, 2.2]。
  (M0) 型の最小の組（印字）：ステップ数 8・16・32 の誤差と比、終わりの値の拘束の残差（方式 2 つ × 質量の時刻 2 つ）。

見込み：下の PRED。**段 1（このコミット）は、恒等式の見込み Z1 だけ。M0 の後、段 2 で Z2・Z3 を足す。**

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
from scipy.integrate import solve_ivp  # noqa: E402
from scipy.linalg import null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry9  # noqa: E402

GAM = 1.0 - 1.0 / math.sqrt(2.0)
TAB = {"S-a": (np.array([[GAM, 0.0], [1 - GAM, GAM]]), np.array([1 - GAM, GAM])),
       "S-b": (np.array([[GAM, 0.0], [1 - 2 * GAM, GAM]]), np.array([0.5, 0.5])),
       "BE": (np.array([[1.0]]), np.array([1.0]))}
NN, MC, T_END = 16, 5, 1.0
TYPES = ["質量が時間で変わる、拘束つきの線形の系（小さい模型）"]
TY = TYPES[0]

TOOLS = {
    "T1": {"長さ": "該当しない：常微分方程式の解き手の、許容 2 通り"},
    "T2": {"長さ": "1 ステップ"},
    "S1 感度": {"長さ": "ステップ数 16・32・64"},
    "M0": {"長さ": "ステップ数 8・16・32（印字だけ）"},
}

PRED = {
    "Z1 拘束の行列が時間に依らなければ、質量が時間で変わっても、S-b の更新は拘束を厳密に満たす": {
        "線": "S-a・S-b × 質量の時刻（段の時刻・終わり）× ω = 3・12、ステップ数 16・64：全てのステップで `max|D u_{n+1}| ≤ 1e-11 × max|u|`、段の微分で `max|D K_i| ≤ 1e-9`",
        "見積もり": "`D U_i = 0`・`D u_n = 0` と、`K_1 = (U_1 − u_n)/(γΔt)`、`K_2 = (U_2 − u_n − a₂₁Δt K_1)/(γΔt)` から、D が線形・一定なら `D K_i = 0`。"
                  "更新は u_n と K_i の 1 次結合。質量 M_i は、この議論に出て来ない（82.1 節の 3 行）",
        "感度": "S1 感度",
        "時刻": "t = T = 1（Δt = T ÷ ステップ数）",
        "退化": "該当しない",
        "床": "該当しない：恒等式（丸め）",
        "型": [TY],
        "軸": {"方式": ["S-a", "S-b"], "質量の時刻": ["段の時刻", "終わり"], "ω": [3.0, 12.0], "ステップ数": [16, 64]},
        "最小": {TY: "該当しない：見積もりではなく、3 行の代数（82.1 節）。この読む行そのものが最小の組"},
    },
}


def model(om):
    rng = np.random.default_rng(118)
    D = rng.standard_normal((MC, NN))
    B = rng.standard_normal((NN, NN))
    K = B @ B.T / NN + 0.5 * np.eye(NN)
    Jm = rng.standard_normal((NN, NN))
    S = -K + 0.7 * (Jm - Jm.T)
    ph = rng.uniform(0, 2 * math.pi, NN)
    f0, f1 = rng.standard_normal(NN), rng.standard_normal(NN)
    Mt = (lambda t: 1.5 + np.cos(om * t + ph)) if om else (lambda t: 1.5 + np.cos(ph))
    f = lambda t: f0 * math.cos(2.0 * t) + f1 * math.sin(3.0 * t)       # noqa: E731
    Z = null_space(D)
    u0 = Z @ (Z.T @ rng.standard_normal(NN))
    return {"D": D, "S": S, "M": Mt, "f": f, "Z": Z, "u0": u0}


def reference(P, rtol=1e-12):
    Z, S, Mt, f = P["Z"], P["S"], P["M"], P["f"]

    def rhs(t, z):
        return np.linalg.solve(Z.T @ (Mt(t)[:, None] * Z), Z.T @ (S @ (Z @ z) + f(t)))
    sol = solve_ivp(rhs, (0.0, T_END), Z.T @ P["u0"], method="DOP853", rtol=rtol, atol=rtol * 1e-2)
    return Z @ sol.y[:, -1]


def march(P, name, steps, mtime, record=False):
    """mtime："stage"（段の時刻の質量）・"end"（両方の段で、ステップの終わりの質量）。返す：u(T)（、拘束の残差の最大、D K の最大）。"""
    A, b = TAB[name]
    c = A.sum(axis=1)
    D, S, Mt, f = P["D"], P["S"], P["M"], P["f"]
    tau = T_END / steps
    u = P["u0"].copy()
    t = 0.0
    cres, kres = 0.0, 0.0
    for _ in range(steps):
        Ks = []
        for i in range(b.size):
            base = u + tau * sum(A[i, j] * Ks[j] for j in range(i))
            th = A[i, i] * tau
            ti = t + c[i] * tau
            Mi = Mt(ti) if mtime == "stage" else Mt(t + tau)
            Kk = np.zeros((NN + MC, NN + MC))
            Kk[:NN, :NN] = np.diag(Mi / th) - S
            Kk[:NN, NN:] = D.T
            Kk[NN:, :NN] = D
            sol = np.linalg.solve(Kk, np.concatenate([Mi / th * base + f(ti), np.zeros(MC)]))
            Ks.append((sol[:NN] - base) / th)
        u = u + tau * sum(b[i] * Ks[i] for i in range(b.size))
        t += tau
        if record:
            cres = max(cres, float(np.abs(D @ u).max()) / max(1e-300, float(np.abs(u).max())))
            kres = max(kres, max(float(np.abs(D @ k).max()) for k in Ks))
    return (u, cres, kres) if record else u


def errs(P, name, mtime, steps_list, ref):
    return [float(np.abs(march(P, name, s, mtime) - ref).max()) for s in steps_list]


def tools():
    ok = {}
    P = model(3.0)
    r1, r2 = reference(P, 1e-12), reference(P, 1e-13)
    d1 = float(np.abs(r1 - r2).max())
    ok["T1"] = d1 <= 1e-9
    print("(T1) 基準の解：許容 1e-12 と 1e-13 の差 %.1e  %s" % (d1, "当たり" if ok["T1"] else "外れ"))
    P0 = model(0.0)
    spec = importlib.util.spec_from_file_location("p117", os.path.join(_here, "482_117_time_method.py"))
    P117 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P117)
    Z = P0["Z"]
    Mz = Z.T @ (P0["M"](0.0)[:, None] * Z)
    Az = np.linalg.solve(Mz, Z.T @ P0["S"] @ Z)
    g = lambda t: np.linalg.solve(Mz, Z.T @ P0["f"](t))                  # noqa: E731
    tau = 0.05
    a = P117.step_rk("S-a", lambda t: Az, Z.T @ P0["u0"], tau, 1, g)
    save = globals()["T_END"]
    globals()["T_END"] = tau
    try:
        b_ = march(P0, "S-a", 1, "stage")
    finally:
        globals()["T_END"] = save
    d2 = float(np.abs(Z @ a - b_).max())
    ok["T2"] = d2 <= 1e-12
    print("(T2) 質量が一定：段の連成の解きの 1 ステップと、射影した式に当てた一般の刻みの関数の差 %.1e  %s" % (d2, "当たり" if ok["T2"] else "外れ"))
    ref0 = reference(P0)
    ea = errs(P0, "S-a", "stage", (16, 32, 64), ref0)
    eb = errs(P0, "BE", "stage", (16, 32, 64), ref0)
    ra, rb = [ea[i] / ea[i + 1] for i in range(2)], [eb[i] / eb[i + 1] for i in range(2)]
    ok["S1 感度"] = all(3.7 <= v <= 4.3 for v in ra) and all(1.8 <= v <= 2.2 for v in rb)
    print("(S1 感度) 質量が一定：S-a の比 %.2f・%.2f、陰的 Euler の比 %.2f・%.2f  %s" % (ra[0], ra[1], rb[0], rb[1], "当たり" if ok["S1 感度"] else "外れ"))
    for om in (3.0, 12.0):
        Pm = model(om)
        ref = reference(Pm)
        for name in ("S-a", "S-b"):
            for mt, nm in (("stage", "段の時刻"), ("end", "終わり")):
                e = errs(Pm, name, mt, (8, 16, 32), ref)
                _, cres, kres = march(Pm, name, 16, mt, record=True)
                print("(M0) ω = %g・%s・質量＝%s：誤差 %.3e・%.3e・%.3e（比 %.2f・%.2f）、終わりの値の拘束の残差 %.1e、D K の最大 %.1e"
                      % (om, name, nm, e[0], e[1], e[2], e[0] / e[1], e[1] / e[2], cres, kres))
    ok["M0"] = True
    return ok


def main():
    res = {}
    worst_c, worst_k = 0.0, 0.0
    for om in (3.0, 12.0):
        Pm = model(om)
        for name in ("S-a", "S-b"):
            for mt in ("stage", "end"):
                for st in (16, 64):
                    _, cres, kres = march(Pm, name, st, mt, record=True)
                    worst_c, worst_k = max(worst_c, cres), max(worst_k, kres)
    hit = worst_c <= 1e-11 and worst_k <= 1e-9
    print("Z1：16 組の、終わりの値の拘束の残差の最大 %.1e、D K の最大 %.1e  %s" % (worst_c, worst_k, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("Z1")][0]] = hit
    return res


if __name__ == "__main__":
    entry9(tools, main, {}, PRED, TOOLS, __file__)
