"""#482 G7 の順 160（7527306695。F の名指し。行：G7）：形 Pπ(q) の「外の結び」（入る値 `c = R⟨u⟩` を反復で閉じる写像）は、縮小写像か。#518 の 126 節。門つき（`_template.entry12`）。
**方式（同一性）**：89〜94・112・116 節と同じ、拘束つきの帯の並進の模型の時間の形 P（q = 1）・Pπ(q)（格子・質量・発散は試作の MAC・VOF の物：CCD ではなく、
  CCD から導いた作用素でもない）。模型の行列は、台本 `482_147` の測るだけの行 `outer` と同じ作り（`482_128` の `Sub`）。新しい時間の形・解き方は無い。
定理 160-1（126.1 節：証明）：`u₀ = 0` の時の写像 `𝒜：c ↦ R⟨u⟩(c)` は、入る流束の重みのノルム `‖c‖²_F = Σ F_in c²` で `‖𝒜c‖_F ≤ ‖c‖_F`、c ≠ 0 なら不等号は厳密（＝ `‖𝒜‖_F < 1`）。
道具の行（`--tools`）
  (K1) 行列の作りの既知の答え：密度比 1e2・q = 4・C = 1/4 の `I − A_c R` の最小の特異値（全ての段の最小）が、112.2 節の記録 6.158e-01 と ±0.1 %。
  (K2) ノルムの物差し：`𝒜` を恒等写像に替えると 1.000（線の端）、2 倍の写像で 2.000。入る流束が 0 の制御体積は、c を持たない（数を印字）。
  (K3) 拘束を外した鎖（圧力の無い時）の `‖𝒜‖_F` が、式 `max √(F_out/F_in)(1 − W)` に一致（128.1 節）。
  (S1 感度) 重みを外した（ふつうの 2 ノルムの）`‖𝒜‖` は、重みつきの値と違う（重みが効いている事）：密度比 1e3・q = 4 で、相対の差 > 1e-3。
見込み：下の PRED（定理からの堅い行 1 本）。ノルムの値そのもの（1 にどれだけ近いか）の見込みは、置かない（測るだけの行）。
〔足し：#482 の順 163（B の 7529394245 の 3 節の 1：薄い・小さい制御体積。#518 の 131 節）。見込みは足していない：道具の行 4 つと、測るだけの行 `thin`〕
  記号：制御体積ごとに `ω = 1 − W = F_in X`、`η = F_out X = (F_out/F_in)(1 − W)`（η ≤ 1：入った運動量のうち、ステップの間に出る割合）、`ν = max(F_in, F_out)/m₀`。
  定理 163-1（131.1 節。形 P〔q = 1〕・拘束つき）：`‖𝒜‖_F ≤ ‖H^{1/2} P Ω^{1/2}‖₂ ≤ √(η̄ ω̄) ≤ √(1 − 1/(2(1 + ν̄)))`（H・Ω：η・ω の対角。P：`X⁻¹` の内積で直交の射影を、`X^{−1/2}` の座標で書いた物）。
  内の連立：`K₀^{−1/2} K K₀^{−1/2} = I − 𝒯`、`‖𝒯‖₂ ≤ √(η̄ ω̄)`：強制性 ≥ `max(min μ_i, 1 − √(η̄ ω̄))`、有界性 ≤ `1 + √(η̄ ω̄)`。
  系（b ≤ 1 の時）：`μ ≥ ½`、鎖の率 `√(b/a)(1 − W) ≤ ½`。
  (K4) 模型（密度比 1e3・C = 1/4・q = 1・全ての段）：`‖𝒜‖_F` と `‖H^{1/2} P Ω^{1/2}‖₂` の差 ≤ 1e-9（線ごとの輪では、上流が 1 つなので等号）。
  (K5) 乱数の拘束つきの系（流束の網・制御体積 8・拘束 1 か 3。薄い制御体積を含む：質量は 1e-3 から）6000 組：定理の 3 つの不等式と、内の連立の 2 つの不等式の、破れの最大 ≤ 1e-9。
       一様に通り抜ける系（全ての制御体積で a = b = ν）：`‖𝒜‖_F` と `1 − (1 − e^{−ν})/ν` の差 ≤ 1e-9。
  (K6) 系：b ≤ 1 の乱数の (a, b) 20 万組で、μ の最小 ≥ ½、鎖の率の最大 ≤ ½。
  (K7)〔足し：#482 の順 169（B の 7535694493 の 2：内の連立〔圧力〕。#518 の 137 節）〕圧力の連立 `S = D X Dᵀ` の条件数の物差しの、既知の答え：密度比 1（一様）では、
       `S` は波数 m の 1 つの波の上の離散の Laplace の作用素で、条件数はちょうど `(4 + s_m)/s_m`、`s_m = 2 − 2cos(2πm/N)`：(N, m) = (32, 4)・(16, 4)・(32, 2) で、相対の差 ≤ 1e-9。
  (S2 感度) 成り立たない上界を、物差しが見る：拘束を外した鎖の式 `max √(η_k ω_k)` を、拘束つきの `‖𝒜‖_F` が超える組が在る（比の最大 > 1.05）。平方根を落とした `η̄ ω̄` も、超える組が在る。
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

_spec = importlib.util.spec_from_file_location("p147", os.path.join(_here, "482_147_p_step_solvable.py"))
P147 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P147)
P125, P127, P128 = P147.P125, P147.P127, P147.P128
TY = P147.TY
FIX = dict(P147.FIX, 写像="u₀ = 0 の時の c ↦ R⟨u⟩(c)（形 Pπ(q)。q = 1 は形 P）", ノルム="入る流束の重み Σ F_in c²（入る流束が 0 の制御体積は除く）")


def outer_map(B, k, q):
    """段 k の、(A_c, R, F_in)。`⟨u⟩ = A_u u₀ + A_c c`、`c = R⟨u⟩`（台本 `482_147` の `measure_outer` と同じ作り）。"""
    sb = P128.Sub(B, k, q)
    Z, nz = sb.Z, 4 * sb.n
    Uu, Uc = np.eye(nz), np.zeros((nz, nz))
    Ac = np.zeros((nz, nz))
    for j in range(q):
        W, _W2, X = P127.coef(sb.m[j], sb.m[j + 1], sb.Fin, sb.F)
        Kk = (Z.T / X[None, :]) @ Z
        Yu = np.linalg.solve(Kk, Z.T * (W / X)[None, :])
        Yc = np.linalg.solve(Kk, Z.T * ((1.0 - W) / X)[None, :])
        Vu, Vc = Z @ Yu @ Uu, Z @ (Yu @ Uc + Yc)
        Ac += Vc / q
        Pj = sb._proj(sb.m[j + 1])
        Uu, Uc = (Pj @ (sb.m[j][:, None] * Uu - sb.F[:, None] * Vu), Pj @ (sb.m[j][:, None] * Uc + np.diag(sb.Fin) - sb.F[:, None] * Vc))
    return Ac, sb.R, sb.Fin


def norms(Ac, R, Fin, weighted=True):
    """(`‖𝒜‖`、スペクトル半径、c を持つ制御体積の数)。𝒜 = R A_c を、入る流束が正の制御体積に限る。"""
    idx = np.flatnonzero(Fin > 0)
    A = (R @ Ac)[np.ix_(idx, idx)]
    if weighted:
        w = np.sqrt(Fin[idx])
        A = (w[:, None] * A) / w[None, :]
    return float(np.linalg.norm(A, 2)), float(np.abs(np.linalg.eigvals(A)).max()), len(idx)


def free_rate(B, k):
    """拘束を外した鎖（圧力の無い時）の `‖𝒜‖_F`：`⟨u_i⟩ = (1 − W_i) c_i` なので、ちょうど `max_i √(F_out,i/F_in,i) (1 − W_i)`（128.1 節）。返す：(式の値, 行列から出した値)。"""
    sb = P128.Sub(B, k, 1)
    W, _W2, _X = P127.coef(sb.m[0], sb.m[1], sb.Fin, sb.F)
    idx = sb.Fin > 0
    form = float((np.sqrt(sb.F[idx] / sb.Fin[idx]) * (1.0 - W[idx])).max())
    mat = norms(np.diag(1.0 - W), sb.R, sb.Fin)[0]
    return form, mat


def scan(ratio, q, C, n=32, m=4):
    """全ての段の最大：(重みつきのノルム, スペクトル半径, 拘束を外した鎖の式の値)。"""
    B = P125.get(n, ratio, m, C)
    nm, sr, fr = 0.0, 0.0, 0.0
    for k in range(B.nc):
        a, b, _n = norms(*outer_map(B, k, q))
        nm, sr, fr = max(nm, a), max(sr, b), max(fr, free_rate(B, k)[0])
    return nm, sr, fr


def w_fun(a, b):
    """`W(a, b) = [1 − (1 + s)^{−b/s}]/b`（s = a − b。極限を含む）。89 節。"""
    import math
    s = a - b
    if abs(s) < 1e-12:
        return -math.expm1(-b) / b if b > 1e-300 else 1.0
    if b < 1e-300:
        return math.log1p(s) / s
    return -math.expm1(-(b / s) * math.log1p(s)) / b


def rand_sys(seed, lo=-3.0, n=8, nc=3, ring=False, uniform=None, ones=False):
    """乱数の拘束つきの系：流束の網 `Fm[k, i]`（k → i。輪 1 本 + 乱数の枝。ring = True：輪だけ＝上流が 1 つ）、質量 `m₀ = max(F_out − F_in, 0) + 10^{U(lo, 1)}`（終わりの質量が正）。
    uniform = ν：全ての制御体積で a = b = ν（輪・流束 1）。ones = True：拘束の空間に、一様な場を入れる。返す：辞書。"""
    rng = np.random.default_rng(seed)
    Fm = np.zeros((n, n))
    perm = rng.permutation(n)
    for k in range(n):
        Fm[perm[k], perm[(k + 1) % n]] = 1.0 if uniform else 10.0 ** rng.uniform(-1, 1)
    if not ring and not uniform:
        for _ in range(n):
            k, i = rng.integers(0, n, 2)
            if k != i:
                Fm[k, i] += 10.0 ** rng.uniform(-1, 1)
    Fout, Fin = Fm.sum(1), Fm.sum(0)
    m0 = np.full(n, 1.0 / uniform) if uniform else np.maximum(Fout - Fin, 0.0) + 10.0 ** rng.uniform(lo, 1, n)
    a, b = Fin / m0, Fout / m0
    W = np.array([w_fun(a[i], b[i]) for i in range(n)])
    D = rng.standard_normal((nc, n))
    if ones:
        D = D - D.mean(axis=1, keepdims=True)
    Z = np.linalg.svd(D)[2][nc:].T
    return {"Fin": Fin, "Fout": Fout, "m0": m0, "a": a, "b": b, "W": W, "X": (1.0 - W) / Fin, "Z": Z, "R": (Fm / Fin[None, :]).T, "n": n}


def thin_q(sy):
    """定理 163-1 の量。返す：辞書（nA：`‖𝒜‖_F`、b1：`‖H^{1/2} P Ω^{1/2}‖₂`、b2：`√(η̄ ω̄)`、b3：`√(1 − 1/(2(1 + ν̄)))`、chain：`max √(η_k ω_k)`、
    coer・bnd：`K₀^{−1/2} K K₀^{−1/2}` の対称な部分の最小の固有値・2 ノルム、mu：`min μ_i`、nu：ν̄）。"""
    import math
    Z, X, W, Fin, Fout, R, n = sy["Z"], sy["X"], sy["W"], sy["Fin"], sy["Fout"], sy["R"], sy["n"]
    K0 = (Z.T / X[None, :]) @ Z
    Ac = Z @ np.linalg.solve(K0, Z.T * Fin[None, :])                              # u₀ = 0 の形 P：v = Π_X (1 − W) c
    om, eta = 1.0 - W, Fout * X
    Zs = Z / np.sqrt(X)[:, None]
    P = Zs @ np.linalg.solve(K0, Zs.T)
    K = Z.T @ ((np.eye(n) - om[:, None] * R) / X[:, None]) @ Z
    Li = np.linalg.inv(np.linalg.cholesky(K0))
    S = Li @ K @ Li.T
    nu = float(max(sy["a"].max(), sy["b"].max()))
    return {"nA": norms(Ac, R, Fin)[0], "b1": float(np.linalg.norm(np.sqrt(eta)[:, None] * P * np.sqrt(om)[None, :], 2)), "b2": math.sqrt(float(eta.max() * om.max())),
            "b3": math.sqrt(1.0 - 1.0 / (2.0 * (1.0 + nu))), "chain": float(np.sqrt(eta * om).max()), "coer": float(np.linalg.eigvalsh((S + S.T) / 2.0).min()),
            "bnd": float(np.linalg.norm(S, 2)), "mu": float((1.0 - 0.5 * (Fin + Fout) * X).min()), "nu": nu, "eta": float(eta.max()), "om": float(om.max())}


def model_sys(B, k):
    """模型の段 k（q = 1）を、`thin_q` の辞書の形に。"""
    sb = P128.Sub(B, k, 1)
    W, _W2, X = P127.coef(sb.m[0], sb.m[1], sb.Fin, sb.F)
    idx = np.flatnonzero(sb.Fin > 0)
    return sb, W, X, idx


def press(B, k, q, j, which="P"):
    """段 k・小区間 j（q 個のうち）の、圧力の連立 `S = D w Dᵀ`。which："P"＝形 P・Pπ の重み `X = (1 − W)/F_in`、"proj"＝終わりの射影の重み `1/m₁`。
    返す：(条件数, 対角で尺度を取った `S` の条件数, 共役勾配の回数, 対角を前処理にした共役勾配の回数)。回数は、残りを 1e-8 倍にするまで（右辺は、種を決めた乱数）。"""
    sb = P128.Sub(B, k, q)
    if which == "P":
        w = P127.coef(sb.m[j], sb.m[j + 1], sb.Fin, sb.F)[2]
    else:
        w = 1.0 / sb.m[j + 1]
    S = (B.D * w[None, :]) @ B.D.T
    dg = np.diag(S)
    ev = np.linalg.eigvalsh(S)
    evh = np.linalg.eigvalsh(S / np.sqrt(np.outer(dg, dg)))
    rhs = S @ np.random.default_rng(5).standard_normal(S.shape[0])

    def cg(M):
        x, r = np.zeros_like(rhs), rhs.copy()
        z = r / M if M is not None else r
        pv, rz, n0 = z.copy(), float(r @ z), float(np.linalg.norm(rhs))
        for it in range(1, 2001):
            Sp = S @ pv
            al = rz / float(pv @ Sp)
            x, r = x + al * pv, r - al * Sp
            if float(np.linalg.norm(r)) <= 1e-8 * n0:
                return it
            z = r / M if M is not None else r
            rz2 = float(r @ z)
            pv, rz = z + (rz2 / rz) * pv, rz2
        return 2001
    return float(ev[-1] / ev[0]), float(evh[-1] / evh[0]), cg(None), cg(dg)


def rand_all(nsd=3000):
    out = []
    for sd in range(nsd):
        for ring in (False, True):
            out.append((ring, thin_q(rand_sys(sd, ring=ring, nc=3 if sd % 3 else 1))))
    return out


TOOLS = {
    "K4": {"長さ": "N = 32、密度比 1e3、q = 1、C = 1/4、全ての段"},
    "K5": {"長さ": "該当しない：乱数の系（制御体積 8）6000 組と、一様に通り抜ける系 4 組"},
    "K6": {"長さ": "該当しない：乱数の (a, b) 20 万組"},
    "S2 感度": {"長さ": "該当しない：乱数の系 6000 組"},
    "K7": {"長さ": "N = 16・32、m = 2・4、密度比 1、C = 1/4、1 つの段"},
    "K1": {"長さ": "N = 32、密度比 1e2、q = 4、C = 1/4、全ての段"},
    "K2": {"長さ": "該当しない：物差し"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、q = 4、C = 1/4、1 つの段"},
    "K3": {"長さ": "N = 32、密度比 1e3、C = 1/4、全ての段"},
}

PRED = {
    "T0（定理 160-1：証明）外の結びの写像は、入る流束の重みのノルムで広がらない：`‖𝒜‖_F ≤ 1`": {
        "線": "N = 32・a = 0・密度比 1e2・1e3・1e6 × q = 1・4・16 × C = 1/4（と、q = 1 では C = 0.9）の 12 組の、全ての段：`‖𝒜‖_F` ≤ 1 + 1e-9",
        "見積もり": "126.1 節の証明（エネルギーの等式で `u₀ = 0`：`Σ F_out⟨u²⟩ ≤ Σ F_in c²`、Jensen、R は入る流束で重みを付けた平均）。厳密な不等号（< 1）は、等号の場合の読みから：値は測るだけ",
        "感度": "S1 感度",
        "時刻": "全ての段",
        "退化": "無い",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"密度比": [1e2, 1e3, 1e6], "小区間": [1, 4, 16], "刻み": [0.25, 0.9]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：行列のノルムを読む（参照の解を使わない）",
        "切り方": "無い：入る流束が正の全ての制御体積・全ての段で読む（入る流束が 0 の制御体積は、c を持たない：定理の前提そのもの）",
    },
}


def tools():
    ok = {}
    B = P125.get(32, 1e2, 4, 0.25)
    smin = np.inf
    for k in range(B.nc):
        Ac, R, _F = outer_map(B, k, 4)
        smin = min(smin, float(np.linalg.svd(np.eye(Ac.shape[0]) - Ac @ R, compute_uv=False).min()))
    ok["K1"] = abs(smin / 6.158e-01 - 1.0) <= 1e-3
    print("(K1) 密度比 1e2・q = 4・C = 1/4：`I − A_c R` の最小の特異値（全ての段の最小）%.4e（112.2 節の記録 6.158e-01）  %s" % (smin, "当たり" if ok["K1"] else "外れ"))
    Ac, R, Fin = outer_map(B, 0, 4)
    n = Ac.shape[0]
    Rinv_like = np.eye(n)
    i1 = norms(np.eye(n), Rinv_like, Fin)[0]
    i2 = norms(2.0 * np.eye(n), Rinv_like, Fin)[0]
    nc = norms(Ac, R, Fin)[2]
    ok["K2"] = abs(i1 - 1.0) <= 1e-12 and abs(i2 - 2.0) <= 1e-12 and 0 < nc <= n
    print("(K2) ノルムの物差し：恒等写像 %.3f、2 倍の写像 %.3f。c を持つ制御体積 %d 個（全体 %d 個）  %s" % (i1, i2, nc, n, "当たり" if ok["K2"] else "外れ"))
    B3 = P125.get(32, 1e3, 4, 0.25)
    Ac, R, Fin = outer_map(B3, B3.nc // 2, 4)
    w_, u_ = norms(Ac, R, Fin)[0], norms(Ac, R, Fin, weighted=False)[0]
    ok["S1 感度"] = abs(u_ / w_ - 1.0) > 1e-3
    print("(S1 感度) 密度比 1e3・q = 4 の 1 つの段：重みつきのノルム %.4f、重みを外したノルム %.4f（違う：重みが効いている）  %s" % (w_, u_, "当たり" if ok["S1 感度"] else "外れ"))
    d3 = max(abs(f_ - m_) for f_, m_ in (free_rate(B3, k) for k in range(B3.nc)))
    ok["K3"] = d3 <= 1e-12
    print("(K3) 拘束を外した鎖：式 `max √(F_out/F_in)(1 − W)` と、行列から出した `‖𝒜‖_F` の差（密度比 1e3・全ての段の最大）%.1e  %s" % (d3, "当たり" if ok["K3"] else "外れ"))
    import math
    d4 = 0.0
    for k in range(B3.nc):
        sb, W, X, idx = model_sys(B3, k)
        Z = sb.Z
        K0 = (Z.T / X[None, :]) @ Z
        Zs = Z / np.sqrt(X)[:, None]
        P = Zs @ np.linalg.solve(K0, Zs.T)
        b1 = float(np.linalg.norm(np.sqrt(sb.F * X)[:, None] * P * np.sqrt(np.maximum(1.0 - W, 0.0))[None, :], 2))
        d4 = max(d4, abs(norms(*outer_map(B3, k, 1))[0] - b1))
    ok["K4"] = d4 <= 1e-9
    print("(K4) 模型（密度比 1e3・C = 1/4・q = 1）：`‖𝒜‖_F` と `‖H^{1/2} P Ω^{1/2}‖₂` の差（全ての段の最大）%.1e  %s" % (d4, "当たり" if ok["K4"] else "外れ"))
    rs = rand_all()
    v1 = max(r["nA"] - r["b1"] for _g, r in rs)
    v2 = max(r["b1"] - r["b2"] for _g, r in rs)
    v3 = max(r["b2"] - r["b3"] for _g, r in rs)
    v4 = max(max(r["mu"], 1.0 - r["b2"]) - r["coer"] for _g, r in rs)
    v5 = max(r["bnd"] - (1.0 + r["b2"]) for _g, r in rs)
    du = 0.0
    for nu in (0.25, 1.0, 10.0, 250.0):
        du = max(du, abs(thin_q(rand_sys(1, uniform=nu))["nA"] - (1.0 - (-math.expm1(-nu)) / nu)))
    ok["K5"] = max(v1, v2, v3, v4, v5) <= 1e-9 and du <= 1e-9
    print("(K5) 乱数の系 %d 組（ν̄ は %.2g〜%.2g）：不等式の破れの最大：`‖𝒜‖_F − ‖H^{1/2}PΩ^{1/2}‖` %+.1e、`− √(η̄ω̄)` %+.1e、`√(η̄ω̄) − √(1 − 1/(2(1 + ν̄)))` %+.1e、"
          "強制性 %+.1e、有界性 %+.1e。一様に通り抜ける系：式との差 %.1e  %s"
          % (len(rs), min(r["nu"] for _g, r in rs), max(r["nu"] for _g, r in rs), v1, v2, v3, v4, v5, du, "当たり" if ok["K5"] else "外れ"))
    rng = np.random.default_rng(7)
    mmin, cmax = np.inf, 0.0
    for _ in range(200000):
        b_ = float(rng.uniform(0.0, 1.0)) if rng.uniform() < 0.9 else 1.0 - 10.0 ** rng.uniform(-9, -1)
        a_ = 10.0 ** rng.uniform(-4, 6)
        if 1.0 + a_ - b_ <= 1e-12:
            continue
        W_ = w_fun(a_, b_)
        mmin = min(mmin, 1.0 - 0.5 * (1.0 + b_ / a_) * (1.0 - W_))
        cmax = max(cmax, math.sqrt(b_ / a_) * (1.0 - W_))
    ok["K6"] = mmin >= 0.5 - 1e-9 and cmax <= 0.5 + 1e-9
    print("(K6) 系（b ≤ 1）：乱数の (a, b) 20 万組（a は 1e-4〜1e6）：μ の最小 %.6f、鎖の率 `√(b/a)(1 − W)` の最大 %.6f  %s" % (mmin, cmax, "当たり" if ok["K6"] else "外れ"))
    d7 = 0.0
    for (n_, m_) in ((32, 4), (16, 4), (32, 2)):
        sm = 2.0 - 2.0 * math.cos(2.0 * math.pi * m_ / n_)
        d7 = max(d7, abs(press(P125.get(n_, 1.0, m_, 0.25), 0, 1, 0, "proj")[0] / ((4.0 + sm) / sm) - 1.0))
    ok["K7"] = d7 <= 1e-9
    print("(K7) 圧力の連立の条件数（密度比 1）と、式 `(4 + s_m)/s_m` の相対の差の最大（(N, m) = (32, 4)・(16, 4)・(32, 2)）%.1e  %s" % (d7, "当たり" if ok["K7"] else "外れ"))
    rc = max(r["nA"] / r["chain"] for _g, r in rs)
    nsq = sum(1 for _g, r in rs if r["nA"] > r["eta"] * r["om"] + 1e-9)
    ok["S2 感度"] = rc > 1.05 and nsq > 0
    print("(S2 感度) 成り立たない上界：`‖𝒜‖_F ÷ max √(η_k ω_k)`（鎖の式）の最大 %.3f（1 を超える）。`‖𝒜‖_F > η̄ ω̄`（平方根なし）の組 %d 個  %s" % (rc, nsq, "当たり" if ok["S2 感度"] else "外れ"))
    return ok


COMBOS = [(r, q, 0.25) for r in (1e2, 1e3, 1e6) for q in (1, 4, 16)] + [(r, 1, 0.9) for r in (1e2, 1e3, 1e6)]


def main():
    keys = list(PRED)
    worst = 0.0
    for (ratio, q, C) in COMBOS:
        nm, sr, _fr = scan(ratio, q, C)
        worst = max(worst, nm)
        print("    密度比 %.0e・q = %-2d・C = %-4g：`‖𝒜‖_F` の最大（全ての段）%.6f｜スペクトル半径の最大 %.6f" % (ratio, q, C, nm, sr), flush=True)
    res = {keys[0]: worst <= 1.0 + 1e-9}
    print("T0：外の結びの写像は、流束の重みのノルムで広がらない  %s" % ("当たり" if res[keys[0]] else "外れ"))
    return res


def measure_steps():
    """測るだけ：密度比 1e3・q = 4・C = 1/4 の、段ごとの `‖𝒜‖_F` とスペクトル半径（帯が 1 セル進む間）。"""
    B = P125.get(32, 1e3, 4, 0.25)
    for k in range(B.nc):
        a, b, n = norms(*outer_map(B, k, 4))
        print("    段 %d：`‖𝒜‖_F` %.6f、スペクトル半径 %.6f、c を持つ制御体積 %d 個" % (k, a, b, n), flush=True)


def measure_rate():
    """測るだけ（128 節）：`‖𝒜‖_F` の最大（全ての段）の、刻み C・格子 N・擾乱の波数 m への依り方。密度比 1e3・q = 1。並べる物：拘束を外した鎖の式の値と、
    内部の制御体積（a = b = C）の式 `1 − (1 − e^{−C})/C`。"""
    import math
    for C in (1.0 / 32, 1.0 / 16, 0.125, 0.25, 0.5, 0.9):
        nm, sr, fr = scan(1e3, 1, C)
        print("    C = %-7.5g（N = 32・m = 4）：`‖𝒜‖_F` %.6f｜スペクトル半径 %.6f｜拘束を外した鎖の式 %.6f｜`1 − (1 − e^{−C})/C` %.6f" % (C, nm, sr, fr, 1.0 - (-math.expm1(-C)) / C), flush=True)
    for n in (16, 32, 64):
        nm, sr, fr = scan(1e3, 1, 0.25, n=n)
        print("    N = %-3d（C = 1/4・m = 4）：`‖𝒜‖_F` %.6f｜スペクトル半径 %.6f｜拘束を外した鎖の式 %.6f" % (n, nm, sr, fr), flush=True)
    for m in (2, 4, 8):
        nm, sr, fr = scan(1e3, 1, 0.25, m=m)
        print("    m = %d（C = 1/4・N = 32）：`‖𝒜‖_F` %.6f｜スペクトル半径 %.6f｜拘束を外した鎖の式 %.6f" % (m, nm, sr, fr), flush=True)


def measure_thin():
    """測るだけ（見込みは置いていない。#482 の順 163：131 節）。
    (1) 乱数の拘束つきの系（道具の行 K5 と同じ 6000 組）を、ν̄ の幅ごとに：`‖𝒜‖_F`・鎖の式・`√(η̄ω̄)` の最大、内の連立の強制性（測り）の最小・`min μ_i` の最小・有界性の最大。
    (2) 一様に通り抜ける系（全ての制御体積で a = b = ν）：`‖𝒜‖_F`、式 `1 − (1 − e^{−ν})/ν`、内の連立の強制性（拘束の空間に一様な場が在る時・無い時）、`μ = (1 − e^{−ν})/ν`、
        許容 1e-6・1e-10 までの回数の上の見積り `⌈ln ε/ln ‖𝒜‖_F⌉`、重み `1/(X m₀) = G(ν, ν)` と、小区間 q = 16・256 の時の `G(ν/q, ν/q)`。
    (3) 模型（N = 32・m = 4・a = 0）：b の最大・a の最大・η̄・ω̄・`√(η̄ω̄)` と `‖𝒜‖_F`（全ての段の最大）。"""
    import math
    rs = rand_all()
    print("(1) 乱数の系（制御体積 8・拘束 1 か 3・質量 1e-3 から）：ν̄ の幅ごと")
    for lo_, hi_ in ((0.0, 1.0), (1.0, 10.0), (10.0, 100.0), (100.0, 1e3), (1e3, 1e12)):
        sel = [r for _g, r in rs if lo_ <= r["nu"] < hi_]
        if sel:
            print("    ν̄ ∈ [%g, %g)：%d 組｜`‖𝒜‖_F` の最大 %.4f｜鎖の式の最大 %.4f｜`√(η̄ω̄)` の最大 %.4f｜強制性（測り）の最小 %.4f｜`min μ_i` の最小 %.2e｜有界性の最大 %.3f"
                  % (lo_, hi_, len(sel), max(r["nA"] for r in sel), max(r["chain"] for r in sel), max(r["b2"] for r in sel), min(r["coer"] for r in sel),
                     min(r["mu"] for r in sel), max(r["bnd"] for r in sel)), flush=True)
    print("(2) 一様に通り抜ける系（全ての制御体積で a = b = ν。輪・制御体積 8・拘束 3）")
    for nu in (0.25, 1.0, 1.59, 4.0, 10.0, 25.0, 100.0, 250.0, 2500.0):
        t0, t1 = thin_q(rand_sys(1, uniform=nu)), thin_q(rand_sys(1, uniform=nu, ones=True))
        r_ = 1.0 - (-math.expm1(-nu)) / nu
        g = lambda x: x / (1.0 - (-math.expm1(-x)) / x)                           # noqa: E731
        print("    ν = %-6g：`‖𝒜‖_F` %.6f（式 %.6f）｜強制性：一様な場が在る %.4e・無い %.4e（`μ` %.4e）｜回数の上の見積り：1e-6 で %d・1e-10 で %d｜重み G：q = 1・16・256 で %.3f・%.3f・%.3f"
              % (nu, t0["nA"], r_, t1["coer"], t0["coer"], (-math.expm1(-nu)) / nu, math.ceil(math.log(1e-6) / math.log(t0["nA"])), math.ceil(math.log(1e-10) / math.log(t0["nA"])),
                 g(nu), g(nu / 16.0), g(nu / 256.0)), flush=True)
    print("(3) 模型（N = 32・m = 4・a = 0・q = 1。全ての段の最大）")
    for ratio in (1e2, 1e3, 1e6):
        for C in (0.25, 0.9):
            B = P125.get(32, ratio, 4, C)
            bm, am, em, om_, nm, gap = 0.0, 0.0, 0.0, 0.0, 0.0, np.inf
            for k in range(B.nc):
                sb, W, X, idx = model_sys(B, k)
                bm, am = max(bm, float((sb.F / sb.m[0]).max())), max(am, float((sb.Fin / sb.m[0]).max()))
                gap = min(gap, float(((sb.m[0] - sb.F) / sb.m[0]).min()))                # 1 − b の最小（始めの質量 − 出る流束を、先に引く：桁落ちを避ける）
                em, om_ = max(em, float((sb.F * X).max())), max(om_, float((1.0 - W).max()))
                nm = max(nm, norms(*outer_map(B, k, 1))[0])
            print("    密度比 %.0e・C = %-4g：b の最大 %.6f（`1 − b` の最小 %.3e）｜a の最大 %.4g｜η̄ %.4f｜ω̄ %.4f｜`√(η̄ω̄)` %.4f｜`‖𝒜‖_F` %.4f" % (ratio, C, bm, gap, am, em, om_, math.sqrt(em * om_), nm), flush=True)


def measure_inner():
    """測るだけ（見込みは置いていない。#482 の順 169：137 節）：内の連立（圧力）`S = D X Dᵀ` の条件数と、反復の回数の、密度比・刻み・小区間の数・格子への依り方。
    模型：N = 32・m = 4・a = 0・提供側。全ての段（と、小区間 q 個の全て）の最大。並べる物：一様な密度の値 `(4 + s_m)/s_m`。回数は、残りを 1e-8 倍にするまで（連立の大きさは 2N）。"""
    import math
    sm = 2.0 - 2.0 * math.cos(2.0 * math.pi * 4 / 32)
    print("一様な密度の条件数 `(4 + s_m)/s_m`（N = 32・m = 4）= %.6f。連立の大きさ 64" % ((4.0 + sm) / sm))
    for ratio in (1e2, 1e3, 1e4, 1e6):
        for C in (0.25, 0.9):
            B = P125.get(32, ratio, 4, C)
            for which, q in (("P", 1), ("P", 16), ("proj", 1)):
                rows = [press(B, k, q, j, which) for k in range(B.nc) for j in range(q)]
                print("    密度比 %.0e・C = %-4g・%s：条件数の最大 %.3e｜対角で尺度を取った後 %.4f｜共役勾配の回数の最大 %d｜対角を前処理にした回数の最大 %d"
                      % (ratio, C, {"P": "形 P の重み（q = %d）" % q, "proj": "終わりの射影の重み"}[which], max(r[0] for r in rows), max(r[1] for r in rows),
                         max(r[2] for r in rows), max(r[3] for r in rows)), flush=True)
    for n_ in (16, 32, 64):
        B = P125.get(n_, 1e3, 4, 0.25)
        rows = [press(B, k, 1, 0, "P") for k in range(B.nc)]
        s_ = 2.0 - 2.0 * math.cos(2.0 * math.pi * 4 / n_)
        print("    N = %-3d（密度比 1e3・C = 1/4・形 P・q = 1）：条件数の最大 %.3e｜対角で尺度を取った後 %.4f（一様な密度の式 %.4f）｜対角を前処理にした回数の最大 %d"
              % (n_, max(r[0] for r in rows), max(r[1] for r in rows), (4.0 + s_) / s_, max(r[3] for r in rows)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"steps": measure_steps, "rate": measure_rate, "thin": measure_thin, "inner": measure_inner}, PRED, TOOLS, __file__)
