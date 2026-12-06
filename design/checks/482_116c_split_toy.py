"""#482 順 116 の続き（B の #482 7458357375 の 1：「順 118 の模型に、P1c と同じ分け方を載せる。1 回だけ。決まらなければ未特定で止める」）。
#518 の 80.8 節。門つき（`_template.entry9`）。
模型（**二相の流れではない。基準 P1c の「分け方」だけを、輸送の空間の形と界面を外して見る小さい線形の系**。16 元、密な行列。CCD・CD に依らない）：
    `d(M(t) u)/dt = N u + S u − Dᵀ p`、`D u = 0`
  M(t)：正の対角（面の質量の役）。N：輸送の役（運動量の流束の発散。定数の行列）。S = −K（粘性の役。対称・負定値）。D：一定の拘束（5 × 16）。
  輸送だけの式は `d(M u)/dt = N u`（速度の形では `u′ = M⁻¹(N − M′) u`）。
分け方（`482_53_oblique_lattice.py` の `Lattice.step` の P1c 337〜363 行と同じ並び）：
  予測の段：`ac = M₀⁻¹(N − M′(t_n)) uⁿ`（輸送の率）。半ステップの陰的な段（圧力・粘性。**始めの質量 M₀**）を 2 回：`(·, p_P) = 段(uⁿ + ½τ ac)`、`(u_b, p_b) = 段(uⁿ)`、
           `ũ = u_b − ½τ M₀⁻¹ Dᵀ (p_P − p_b)`。
  輸送：`T(ũ)`＝輸送だけの式を、ステップの間、**時間について十分細かく**解いた流れ（固定の小さい刻み：格子の模型の KAf の役）。`u⋆ = T(ũ) + (M₀/M₁)(uⁿ − ũ)`。
  修正の段：SDIRK2（γ = 1 − 1/√2）、`a = (u⋆ − uⁿ)/τ` を一定の力として、**終わりの質量 M₁** で 2 つの段。
質量の型（見込みを当てる配置の型）
  (S) 滑らか：`m_i(t) = 1.5 + cos(3 t + φ_i)`。
  (Ka) 折れ・境に乗る：`m_i(t) = 1 + 2 × clip((t − t_i)/Δ, 0, 1)`、Δ = T/16、t_i = (i mod 12) × T/16（折れの時刻が T/16 の倍数：ステップ数 ≥ 16 の全ての刻みで、ステップの境に乗る）。
  (Kg) 折れ・一般の位置：同じ形で、t_i = ((i mod 12) + 0.37) × T/16 × 0.93（折れが、ステップの中の一般の位置に来る）。
  （折れ＝界面がセルを通る間だけ質量が直線で変わり、通る前後は一定、という格子の模型の帯のセルの質量の時間の形の役。）
読む量：t = T = 1 の、厳密解（拘束の中の座標に落とした常微分方程式を、折れの時刻で区切って高い精度で解いた物）との差の最大。ステップ数を倍にした時の比。
道具の行（`--tools`）
  (T1) 基準の解：許容 1e-11 と 1e-12 の解の差 ≤ 1e-8（3 つの型）。
  (T2) 分け方の既知の答え：**質量が一定・輸送なし（N = 0）**では、P1c の 1 ステップは、修正の段の SDIRK2 そのもの（`a = 0`：予測の段は効かない）：
       順 118 の台本の `march`（S-a・質量が一定）と同じ値（差 ≤ 1e-12）。
  (T3) 輸送の流れの精度：小さい刻みを半分にした時の `T(u)` の差 ≤ 1e-9（3 つの型。折れの時刻でも区切って解く）。
  (S1 感度) 物差しが 1 次を見分ける：修正の段の質量を「始めの配置」に替えた分け方（格子の模型の 80.7 節で 1 次に落ちた形）は、型 (S) で、比（ステップ数 64 → 128 → 256）が [1.8, 2.3]。
  (M0) 型ごとの最小の組（印字）：ステップ数 16・32・64 の誤差と比。

見込み：下の PRED。**段 1（このコミット）は、恒等式の見込み H0 だけ。M0 の後、段 2 で、型ごとの見込みを足して固定する。読む行は 1 回だけ（B の決め）。**

実行の記録
  段 1 の初めの版（c3dc156。`--tools`、数秒）：道具の行は全て当たり（T1 1.5e-13、T2 1.1e-15、T3 9.5e-13、S1 2.05・2.03）。
    M0（ステップ数 16・32・64）：滑らかな質量 2.3246e-02・5.9581e-03・1.6653e-03（比 3.90・3.58）、折れ・境に乗る 8.0637e-03・1.7098e-03・3.9682e-04（4.72・4.31）、
    折れ・一般の位置 8.3120e-03・1.6045e-03・5.0658e-04（5.18・3.17）。
    滑らかな質量でも、比が 4 から下がって行く（3.90 → 3.58）：`c₁τ + c₂τ²` に当てると c₁ = 0.0225・c₂ = 5.38（ステップ数 16 の値を 3.6 % で再現。
    `c₂τ² + c₃τ³` では 22 % ずれる）。切り分けの最小の組（一定の質量・輸送あり／滑らかな質量・輸送なし）を M0 に足す（見込みは、その後）。
  段 1（2daef90。`--tools`）：道具の行は全て当たり。足した M0：一定の質量・輸送あり 7.0507e-03・1.6488e-03・4.0977e-04（比 4.28・4.02）、
    滑らかな質量・輸送なし 8.2613e-04・2.0755e-04・5.2023e-05（比 3.98・3.99）。**片方だけなら 2 次の側。両方在る時だけ、比が下がる。**
  段 2（799f5c9。見込み H1・H2 を固定）→ 読む行（`--read`、数秒。1 回だけ）：**見込み 3 本、外れ 1 本（H1）**。`--ack … 1`。
    H0 当たり：差 2.1e-15。
    **H1 外れ**：滑らかな質量・輸送あり：誤差 1.6653e-03・4.3729e-04・1.1188e-04・2.8285e-05、比 3.808・3.909・3.955（4 へ上がる：2 次）。
               見込みは「3.30・2.96・2.64 と下がる」。最小の組の粗い 3 点の当てはめ（`c₁τ + c₂τ²`）が誤りだった（3.58 は漸近の前）。
    H2 当たり：一定の質量・輸送あり 4.0977e-04・1.0209e-04・2.5976e-05・6.5609e-06（比 4.014・3.930・3.959）、
               滑らかな質量・輸送なし 5.2023e-05・1.3023e-05・3.2580e-06・8.1479e-07（3.995・3.997・3.999）。
  測るだけの行 `--measure more`（799f5c9）：
    (a) 折れ・境に乗る：3.9682e-04・9.4661e-05・2.3052e-05・5.6838e-06・1.4109e-06（ステップ数 64〜1024。比 4.19・4.11・4.06・4.03）。
        折れ・一般の位置：5.0658e-04・1.5509e-04・3.2979e-05・8.5050e-06・2.7946e-06（比 3.27・4.70・3.88・3.04）。
    (b) 滑らかな質量・輸送あり：2.8285e-05・7.1104e-06・1.7825e-06（ステップ数 512・1024・2048。比 3.98・3.99）。
    (c) の `c₁` の当てはめは、(b) で 2 次と分かったので、意味を持たない（値は読まない）。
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
NN, MC, T_END, NFINE = 16, 5, 1.0, 4096
TYPES = ["滑らかな質量", "折れ・境に乗る", "折れ・一般の位置"]
TSm, TKa, TKg = TYPES
TCT, TS0 = "一定の質量・輸送あり", "滑らかな質量・輸送なし"
KIND = {TSm: "S", TKa: "Ka", TKg: "Kg"}

TOOLS = {
    "T1": {"長さ": "該当しない：常微分方程式の解き手の、許容 2 通り"},
    "T2": {"長さ": "1 ステップ"},
    "T3": {"長さ": "1 ステップ（τ = 1/16）"},
    "S1 感度": {"長さ": "ステップ数 64・128・256"},
    "M0": {"長さ": "ステップ数 16・32・64（印字だけ）"},
}

PRED = {
    "H0 質量が一定・輸送なしでは、P1c の分け方は、修正の段の SDIRK2 と同じ": {
        "線": "質量が一定・N = 0、ステップ数 16・64：P1c の解と、SDIRK2（順 118 の台本の S-a）の解の差の最大 ≤ 1e-11",
        "見積もり": "輸送の率 ac = 0、T(ũ) = ũ、M₀ = M₁ なので `u⋆ = uⁿ`、`a = 0`：修正の段だけが残る。恒等式",
        "感度": "S1 感度",
        "時刻": "t = T = 1",
        "退化": "該当しない",
        "床": "該当しない：恒等式（丸め）",
        "型": [TSm],
        "軸": {"ステップ数": [16, 64]},
        "最小": {TSm: "該当しない：見積もりではなく、恒等式。この読む行そのものが最小の組"},
    },
    # ---- 段 2（道具の行 M0〔版 2daef90〕の後に足して固定。H0 は変えていない。ステップ数 128 以上の値は、まだ見ていない。読む行は 1 回だけ）
    "H1 質量が時間で変わり、輸送も在る時、P1c の分け方には Δt の 1 次の小さい項が在る（比が 4 から 2 へ下がって行く）": {
        "線": "滑らかな質量・輸送あり、ステップ数 64・128・256・512：比 3 つが、順に下がり（単調）、全て [2.3, 3.6]。ステップ数 512 の誤差が [5.2e-5, 7.7e-5]",
        "見積もり": "M0 の 3 点（2.3246e-02・5.9581e-03・1.6653e-03）を `c₁τ + c₂τ²` に当てた c₁ = 0.0225・c₂ = 5.38 から：誤差 5.04e-4・1.70e-4・6.45e-5、比 3.30・2.96・2.64。"
                  "`c₂τ² + c₃τ³`（2 次）なら、比は 4 へ上がる筈（ステップ数 16 の値の再現は 22 % ずれ：1 次の当てはめは 3.6 %）",
        "感度": "S1 感度",
        "時刻": "t = T = 1（Δt = T ÷ ステップ数。輸送は固定の小さい刻みで）",
        "退化": "誤差が 1e-9 より小さければ読まない（基準の解・輸送の流れの精度 1e-12 の 1000 倍）",
        "床": 1000,
        "型": [TSm],
        "軸": {"ステップ数": [64, 128, 256, 512]},
        "最小": {TSm: {"組": "この台本の M0：ステップ数 16・32・64 の誤差 2.3246e-02・5.9581e-03・1.6653e-03（比 3.90・3.58）", "値": 3.58, "式": 3.56,
                       "軸の値": {"ステップ数": [16, 32, 64]}}},
    },
    "H2 質量が一定（輸送あり）・輸送なし（質量は時間で変わる）の、どちらか片方だけなら、P1c の分け方は時間 2 次": {
        "線": "一定の質量・輸送あり：ステップ数 64・128・256・512 の比 3 つが [3.7, 4.3]。滑らかな質量・輸送なし：同じく [3.8, 4.2]",
        "見積もり": "M0：一定の質量・輸送あり 7.0507e-03・1.6488e-03・4.0977e-04（比 4.28・4.02）、滑らかな質量・輸送なし 8.2613e-04・2.0755e-04・5.2023e-05（3.98・3.99）",
        "感度": "S1 感度",
        "時刻": "t = T = 1",
        "退化": "誤差が 1e-9 より小さければ読まない",
        "床": 1000,
        "型": [TCT, TS0],
        "軸": {"ステップ数": [64, 128, 256, 512]},
        "最小": {TCT: {"組": "この台本の M0：ステップ数 16・32・64 の誤差 7.0507e-03・1.6488e-03・4.0977e-04（比 4.28・4.02）", "値": 4.02, "式": 4.0, "軸の値": {"ステップ数": [16, 32, 64]}},
                 TS0: {"組": "この台本の M0：ステップ数 16・32・64 の誤差 8.2613e-04・2.0755e-04・5.2023e-05（比 3.98・3.99）", "値": 3.99, "式": 4.0, "軸の値": {"ステップ数": [16, 32, 64]}}},
    },
}


def model(kind, transport=True):
    rng = np.random.default_rng(116)
    D = rng.standard_normal((MC, NN))
    B = rng.standard_normal((NN, NN))
    K = B @ B.T / NN + 0.5 * np.eye(NN)
    Jm = rng.standard_normal((NN, NN))
    Nm = (0.9 * (Jm - Jm.T) + 0.3 * rng.standard_normal((NN, NN))) if transport else np.zeros((NN, NN))
    ph = rng.uniform(0, 2 * math.pi, NN)
    idx = np.arange(NN) % 12
    if kind == "S":
        Mt = lambda t: 1.5 + np.cos(3.0 * t + ph)                         # noqa: E731
        dM = lambda t: -3.0 * np.sin(3.0 * t + ph)                        # noqa: E731
        brk = []
    elif kind == "const":
        Mt = lambda t: 1.5 + np.cos(ph)                                   # noqa: E731
        dM = lambda t: np.zeros(NN)                                       # noqa: E731
        brk = []
    else:
        dl = T_END / 16.0
        t0 = idx * dl if kind == "Ka" else (idx + 0.37) * dl * 0.93
        Mt = lambda t: 1.0 + 2.0 * np.clip((t - t0) / dl, 0.0, 1.0)       # noqa: E731
        dM = lambda t: np.where((t > t0) & (t < t0 + dl), 2.0 / dl, 0.0)  # noqa: E731  折れの上では、右からの値でも左からの値でもよい（測度 0）
        brk = sorted(set([float(v) for v in t0] + [float(v + dl) for v in t0]))
    Z = null_space(D)
    u0 = Z @ (Z.T @ rng.standard_normal(NN))
    return {"D": D, "S": -K, "N": Nm, "M": Mt, "dM": dM, "Z": Z, "u0": u0, "brk": [b for b in brk if 0.0 < b < T_END]}


def reference(P, rtol=1e-12):
    Z, S, Nm, Mt, dM = P["Z"], P["S"], P["N"], P["M"], P["dM"]

    def rhs(t, z):
        u = Z @ z
        return np.linalg.solve(Z.T @ (Mt(t)[:, None] * Z), Z.T @ ((Nm + S) @ u - dM(t) * u))
    z = Z.T @ P["u0"]
    ts = [0.0] + P["brk"] + [T_END]
    for a, b in zip(ts[:-1], ts[1:]):
        mid = lambda t, zz, a=a, b=b: rhs(min(max(t, a + 1e-14), b - 1e-14), zz)   # noqa: E731  区間の中の質量の傾きで
        z = solve_ivp(mid, (a, b), z, method="DOP853", rtol=rtol, atol=rtol * 1e-2).y[:, -1]
    return Z @ z


def stage(P, rhs_u, Mdiag, th):
    D, S = P["D"], P["S"]
    Kk = np.zeros((NN + MC, NN + MC))
    Kk[:NN, :NN] = np.diag(Mdiag / th) - S
    Kk[:NN, NN:] = D.T
    Kk[NN:, :NN] = D
    sol = np.linalg.solve(Kk, np.concatenate([Mdiag / th * rhs_u, np.zeros(MC)]))
    return sol[:NN], sol[NN:]


def transport(P, u, t, tau, nfine=NFINE):
    """輸送だけの式 `d(M u)/dt = N u` を、[t, t + τ] で、固定の小さい刻み（T/nfine）の RK4 で（w = M u について）。"""
    Nm, Mt = P["N"], P["M"]
    ns = max(1, int(round(tau * nfine / T_END)))
    nodes = sorted(set([t + i * tau / ns for i in range(ns + 1)] + [bk for bk in P["brk"] if t < bk < t + tau]))   # 折れの時刻でも区切る（区間の中は滑らか）
    w = Mt(t) * u
    f = lambda tt, ww: Nm @ (ww / Mt(tt))                                 # noqa: E731
    for tt, t2 in zip(nodes[:-1], nodes[1:]):
        dt = t2 - tt
        if dt <= 1e-15:
            continue
        k1 = f(tt, w)
        k2 = f(tt + dt / 2, w + dt / 2 * k1)
        k3 = f(tt + dt / 2, w + dt / 2 * k2)
        k4 = f(tt + dt, w + dt * k3)
        w = w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return w / Mt(t + tau)


def p1c(P, steps, cmass="end"):
    """P1c の分け方。cmass：修正の段の質量（"end"＝基準、"start"＝感度の行）。"""
    Nm, Mt, dM, D = P["N"], P["M"], P["dM"], P["D"]
    tau = T_END / steps
    x = P["u0"].copy()
    t = 0.0
    for _ in range(steps):
        M0, M1 = Mt(t), Mt(t + tau)
        ac = (Nm @ x - dM(t + 1e-13) * x) / M0
        _, pP = stage(P, x + 0.5 * tau * ac, M0, 0.5 * tau)
        ub, pb = stage(P, x, M0, 0.5 * tau)
        ud = ub - 0.5 * tau * (D.T @ (pP - pb)) / M0
        Tu = transport(P, ud, t, tau)
        us = Tu + (M0 / M1) * (x - ud)
        a = (us - x) / tau
        Mc = M1 if cmass == "end" else M0
        U1, _ = stage(P, x + GAM * tau * a, Mc, GAM * tau)
        k1 = (U1 - x) / (GAM * tau)
        x, _ = stage(P, x + (1.0 - GAM) * tau * k1 + GAM * tau * a, Mc, GAM * tau)
        t += tau
    return x


def errs(P, steps_list, ref, cmass="end"):
    return [float(np.abs(p1c(P, s, cmass) - ref).max()) for s in steps_list]


def rat(e):
    return [e[i] / e[i + 1] for i in range(len(e) - 1)]


def tools():
    ok = {}
    d1 = 0.0
    for kind in ("S", "Ka", "Kg"):
        P = model(kind)
        d1 = max(d1, float(np.abs(reference(P, 1e-11) - reference(P, 1e-12)).max()))
    ok["T1"] = d1 <= 1e-8
    print("(T1) 基準の解：許容 1e-11 と 1e-12 の差の最大（3 つの型）%.1e  %s" % (d1, "当たり" if ok["T1"] else "外れ"))
    spec = importlib.util.spec_from_file_location("p118", os.path.join(_here, "482_118_update_constraint.py"))
    P118 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P118)
    Pc = model("const", transport=False)
    Q = {"D": Pc["D"], "S": Pc["S"], "M": Pc["M"], "f": lambda t: np.zeros(NN), "Z": Pc["Z"], "u0": Pc["u0"]}
    d2 = float(np.abs(p1c(Pc, 16) - P118.march(Q, "S-a", 16, "stage")).max())
    ok["T2"] = d2 <= 1e-12
    print("(T2) 質量が一定・輸送なし：P1c と、順 118 の台本の SDIRK2 の差 %.1e  %s" % (d2, "当たり" if ok["T2"] else "外れ"))
    Ps = model("S")
    d3 = 0.0
    for kind in ("S", "Ka", "Kg"):
        Pk = model(kind)
        d3 = max(d3, float(np.abs(transport(Pk, Pk["u0"], 0.25, 1.0 / 16) - transport(Pk, Pk["u0"], 0.25, 1.0 / 16, nfine=2 * NFINE)).max()))
    ok["T3"] = d3 <= 1e-9
    print("(T3) 輸送の流れ：小さい刻みを半分にした時の差 %.1e  %s" % (d3, "当たり" if ok["T3"] else "外れ"))
    refS = reference(Ps)
    r1 = rat(errs(Ps, (64, 128, 256), refS, cmass="start"))
    ok["S1 感度"] = all(1.8 <= v <= 2.3 for v in r1)
    print("(S1 感度) 修正の段の質量を「始め」に替えた形・型 (S)：比 %.2f・%.2f  %s" % (r1[0], r1[1], "当たり" if ok["S1 感度"] else "外れ"))
    for ty in TYPES:
        P = model(KIND[ty])
        e = errs(P, (16, 32, 64), reference(P))
        print("(M0) %s：誤差 %.4e・%.4e・%.4e（比 %.2f・%.2f）" % (ty, e[0], e[1], e[2], e[0] / e[1], e[1] / e[2]))
    for nm, kind, tr in (("一定の質量・輸送あり", "const", True), ("滑らかな質量・輸送なし", "S", False)):
        P = model(kind, transport=tr)
        e = errs(P, (16, 32, 64), reference(P))
        print("(M0) （切り分け）%s：誤差 %.4e・%.4e・%.4e（比 %.2f・%.2f）" % (nm, e[0], e[1], e[2], e[0] / e[1], e[1] / e[2]))
    ok["M0"] = True
    return ok


def main():
    res = {}
    spec = importlib.util.spec_from_file_location("p118", os.path.join(_here, "482_118_update_constraint.py"))
    P118 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P118)
    Pc = model("const", transport=False)
    Q = {"D": Pc["D"], "S": Pc["S"], "M": Pc["M"], "f": lambda t: np.zeros(NN), "Z": Pc["Z"], "u0": Pc["u0"]}
    d = max(float(np.abs(p1c(Pc, s) - P118.march(Q, "S-a", s, "stage")).max()) for s in (16, 64))
    hit = d <= 1e-11
    print("H0：質量が一定・輸送なし：P1c と SDIRK2 の差の最大 %.1e  %s" % (d, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("H0")][0]] = hit
    st = (64, 128, 256, 512)
    Ps = model("S")
    e = errs(Ps, st, reference(Ps))
    r = rat(e)
    hit = min(e) >= 1e-9 and all(2.3 <= v <= 3.6 for v in r) and r[0] > r[1] > r[2] and 5.2e-5 <= e[3] <= 7.7e-5
    print("H1：滑らかな質量・輸送あり：誤差 %s、比 %s  %s" % ("・".join("%.4e" % v for v in e), "・".join("%.3f" % v for v in r), "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("H1")][0]] = hit
    hit = True
    for nm, kind, tr, lo, hi in ((TCT, "const", True, 3.7, 4.3), (TS0, "S", False, 3.8, 4.2)):
        P = model(kind, transport=tr)
        e = errs(P, st, reference(P))
        r = rat(e)
        hit = hit and min(e) >= 1e-9 and all(lo <= v <= hi for v in r)
        print("H2：%s：誤差 %s、比 %s" % (nm, "・".join("%.4e" % v for v in e), "・".join("%.3f" % v for v in r)))
    print("H2  %s" % ("当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("H2")][0]] = hit
    return res


# ----------------------------------------------------------- 測るだけの行（見込みは無い） -----------------------------------------------------------
def measure_more():
    """(a) 折れの在る質量（境に乗る・一般の位置）の、ステップ数 64〜1024 の誤差と比。(b) 滑らかな質量・輸送あり、ステップ数 1024・2048 まで。
    (c) 1 次の項の大きさの、輸送の強さ・質量の変わる速さへの依り方（輸送の行列を 2 倍、質量の角速度を 2 倍）：ステップ数 256・512 の誤差から
        `c₁ = (4 e₅₁₂ − e₂₅₆) × 512 ÷ … ` の形の当てはめ（`e = c₁τ + c₂τ²` の 2 点）。"""
    st = (64, 128, 256, 512, 1024)
    for ty in (TKa, TKg):
        P = model(KIND[ty])
        e = errs(P, st, reference(P))
        print("(a) %s：誤差 %s、比 %s" % (ty, "・".join("%.4e" % v for v in e), "・".join("%.2f" % v for v in rat(e))))
    Ps = model("S")
    ref = reference(Ps)
    e = errs(Ps, (512, 1024, 2048), ref)
    print("(b) 滑らかな質量・輸送あり：誤差 %s（ステップ数 512・1024・2048）、比 %s" % ("・".join("%.4e" % v for v in e), "・".join("%.2f" % v for v in rat(e))))

    def c1c2(P):
        rf = reference(P)
        e1, e2 = errs(P, (256, 512), rf)
        t1, t2 = 1.0 / 256, 1.0 / 512
        c2 = (e1 / t1 - e2 / t2) / (t1 - t2)
        return e2 / t2 - c2 * t2, c2
    base = c1c2(Ps)
    Pn = model("S")
    Pn["N"] = 2.0 * Pn["N"]
    rng = np.random.default_rng(116)
    print("(c) c₁・c₂（ステップ数 256・512 の 2 点から）：基準 %.4e・%.3f、輸送の行列を 2 倍 %.4e・%.3f" % (base + c1c2(Pn)))


if __name__ == "__main__":
    entry9(tools, main, {"more": measure_more}, PRED, TOOLS, __file__)


