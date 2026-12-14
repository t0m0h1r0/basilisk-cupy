"""#482 順 173（B の 7664826249。ユーザーの指示その 109 の条件つきの承認。行：G6・G2・G7 の前提）：界面の跳びの条件を入れた閉じ方が、定理 172-1 の前提（正の質量・保存・随伴）のまま、際 2 次以上・内部 3.8 以上を、切られたセルの大きさに依らない定数で持てるか。`design/482_173_jump_closure.md`。門つき（`_template.entry12`）。
**方式（同一性）**：ここで流すのは、1 次元・周期・定常の、係数が跳ぶ楕円型の模型（`p′ = ρU`、`U′ = s`。界面 2 つ）の、**小さい行列の代数だけ**。
  純相の中の作用素は、**6 次の対称な差分 `𝒜_h = I + δ²/24 − (17/5760)δ⁴`（面の点の値 → 制御体積の平均）と、その逆 `T = 𝒜_h⁻¹`**：**CCD ではない・CCD から導いた作用素でもない（`T₆` の代わり）**。
  主張するのは、`T` の中身に依らない部分（界面の制御体積の行だけを替える、階数 1 の直し・前提の成立・定数の一様さ）。流れの解き手・試作・帯の模型・時間発展は、流さない。
置き方（173.1 節）：セル N 個（幅 h = 1/N）、面 `x_f = f h`、中心 `y_c = (c + ½)h`。速度の制御体積 f ＝ `[x_f − h/2, x_f + h/2]`、質量 `m_f = ∫ρ`（物理の質量：算術）。密度 ρ ＝ r（`x_I ≤ x < x_J`）・1（ほか）。
  速度の自由度 `u_f` ＝ 制御体積の運動量 ÷ 質量（質量の重みの平均）。`U = T̃u`（面の点の流束）、発散 `D = D₀T̃`、勾配 `M⁻¹T̃ᵀD₀ᵀ`（随伴）。
  **構成**：`W = T̃⁻¹` ＝ `𝒜_h` の、界面を含む制御体積の行だけを、「質量の重みの平均」の汎関数 `a_θ`（面 7 点の多項式の補間を、相ごとに重みを掛けて積分）に替えた物。`θ` ＝ 制御体積の中の、界面の左の割合。
  模型の解：`U_f = F*(x_f) + c`（`F*′ = s`）、`u = WU`、c は `Σ m_f u_f = 0`。厳密：`ū_f`（質量の重みの平均）、`c*`、`p(y_c)`（点の値）＝ 運動量の累積。
道具の行（`--tools`）
  (K1) `𝒜_h` の次数：`sin` の点の値 → 平均の誤差が、N = 16 → 32 で 50〜80 分の 1。
  (K2) 一様な密度（r = 1）の既知の答え：直した行と `𝒜_h` の行の差の最大 ≤ 1e-2（7 点の補間と 5 点の式：どちらも 6 次以上の、別の式）、速度の誤差の比（N = 32 → 64）が 50〜80。
  (K3) 厳密な積分（閉じた式）と、求積の差 ≤ 1e-10（`m_f`・`ū_f`・`c*`）。
  (K4) 前提の確かめ：`T̃1 = 1`（≤ 1e-10）、`S = D₀T̃M⁻¹T̃ᵀD₀ᵀ` が対称（≤ 1e-9 × 最大の成分）、0 の固有値は 1 つだけ（2 番目 ÷ 最大 > 1e-9）。連立を解いた速度と、閉じた式の解の差 ≤ 1e-7（N = 32、r = 10）。
  (K5) 接線の向きの既知の答え（補題 173-4）：切られたセルで `(∫ρ)(∫β)/h² = 1 + θ(1 − θ)(r − 1)²/r`（乱数 200 組。差 ≤ 1e-12 × 値）。
  (S1 感度) 物差しが、直さない形を見る：r = 1e3・N = 64 で、直さない形の `|c − c*|` が、直した形の 100 倍を超える。
見込み：下の PRED。測るだけの行：`cond`（連立の条件数：2 点の形との比）、`read`（乗数 p̂ を、点の値・セルの平均として読んだ時の差）。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

TWO_PI = 2.0 * math.pi
XI0, XJ0 = 0.3137, 0.7071


def Fs(x):
    x = np.asarray(x, float)
    return np.sin(TWO_PI * x) / TWO_PI - 0.5 * np.cos(2 * TWO_PI * x + 0.3) / (2 * TWO_PI)


def dFs(x):
    x = np.asarray(x, float)
    return np.cos(TWO_PI * x) + 0.5 * np.sin(2 * TWO_PI * x + 0.3)


def PhiF(x):
    """`F*` の原始関数。"""
    x = np.asarray(x, float)
    return -np.cos(TWO_PI * x) / TWO_PI ** 2 - 0.5 * np.sin(2 * TWO_PI * x + 0.3) / (2 * TWO_PI) ** 2


def pieces(a, b, xI, xJ):
    """区間 [a, b]（a < b、長さ ≤ 1）を、周期の界面で切った区分 `(左, 右, 重いか)` の並び。"""
    cuts = sorted(t for n in (-1, 0, 1, 2) for t in (xI + n, xJ + n) if a < t < b)
    pts = [a] + cuts + [b]
    out = []
    for i in range(len(pts) - 1):
        mid = (0.5 * (pts[i] + pts[i + 1])) % 1.0
        out.append((pts[i], pts[i + 1], xI <= mid < xJ))
    return out


def int_rho(a, b, xI, xJ, r, prim=None):
    """`∫_a^b ρ g dx`（g の原始関数 prim。None：g = 1）。"""
    tot = 0.0
    for lo, hi, heavy in pieces(a, b, xI, xJ):
        v = (hi - lo) if prim is None else float(prim(hi) - prim(lo))
        tot += (r if heavy else 1.0) * v
    return tot


def a_h(N):
    """`𝒜_h`（周期・N 点）：面の点の値 → 制御体積の平均。6 次。"""
    I = np.eye(N)
    d2 = np.roll(I, 1, 1) - 2.0 * I + np.roll(I, -1, 1)
    return I + d2 / 24.0 - (17.0 / 5760.0) * (d2 @ d2)


def a_theta(tau, rl, rr):
    """界面を含む制御体積（中心の面からの位置 t ∈ [−½, ½]、界面 t = tau、左の密度 rl・右 rr）の、質量の重みの平均の汎関数：面 7 点（t = −3〜3）の値への重み。"""
    nodes = np.arange(-3, 4, dtype=float)
    V = np.vander(nodes, 7, increasing=True)
    k = np.arange(7)
    mom = lambda lo, hi: (hi ** (k + 1) - lo ** (k + 1)) / (k + 1)     # noqa: E731
    rhs = rl * mom(-0.5, tau) + rr * mom(tau, 0.5)
    m = rl * (tau + 0.5) + rr * (0.5 - tau)
    return np.linalg.solve(V.T, rhs) / m


def build(N, xI, xJ, r, mode="fix"):
    """返す：dict（h, xf, m, W, cuts）。mode：'fix'（界面の制御体積の行を `a_θ` に）・'raw'（直さない：全ての行が `𝒜_h`）・'two'（2 点の形：W = I）。"""
    h = 1.0 / N
    xf = np.arange(N) * h
    m = np.array([int_rho(x - 0.5 * h, x + 0.5 * h, xI, xJ, r) for x in xf])
    W = np.eye(N) if mode == "two" else a_h(N)
    cuts = []
    for xc, rl, rr in ((xI, 1.0, r), (xJ, r, 1.0)):
        f = int(math.floor(xc / h + 0.5)) % N
        tau = (xc - xf[f]) / h
        if tau > 0.5:
            tau -= N
        cuts.append((f, tau + 0.5, rl, rr))
        if mode == "fix":
            row = np.zeros(N)
            row[(f + np.arange(-3, 4)) % N] = a_theta(tau, rl, rr)
            W[f] = row
    return {"h": h, "xf": xf, "m": m, "W": W, "cuts": cuts, "N": N}


def exact(N, xI, xJ, r):
    h = 1.0 / N
    xf = np.arange(N) * h
    tot = int_rho(0.0, 1.0, xI, xJ, r)
    cs = -int_rho(0.0, 1.0, xI, xJ, r, PhiF) / tot
    m = np.array([int_rho(x - 0.5 * h, x + 0.5 * h, xI, xJ, r) for x in xf])
    q = np.array([int_rho(x - 0.5 * h, x + 0.5 * h, xI, xJ, r, PhiF) for x in xf]) + cs * m
    return cs, q / m, m


def solve_closed(B):
    """模型の離散の解（閉じた式）：`U = F* + c`、`u = WU`、`Σ m u = 0`。"""
    F = Fs(B["xf"])
    WF = B["W"] @ F
    c = -float(B["m"] @ WF) / float(B["m"].sum())
    return c, WF + c


def errors(N, xI, xJ, r, mode="fix"):
    """(速度の自由度の誤差の最大, |c − c*|, 点の圧力〔運動量の累積〕の誤差の最大)。"""
    B = build(N, xI, xJ, r, mode)
    cs, ubar, m = exact(N, xI, xJ, r)
    c, u = solve_closed(B)
    ep = np.cumsum(m * (u - ubar))
    return float(np.abs(u - ubar).max()), abs(c - cs), float(np.abs(ep).max()) / max(1.0, r), B


def operators(B):
    N, W, m = B["N"], B["W"], B["m"]
    Tt = np.linalg.inv(W)
    I = np.eye(N)
    D0 = np.roll(I, -1, 1) - I                      # (D0 U)_c = U_{c+1} − U_c
    S = D0 @ Tt @ np.diag(1.0 / m) @ Tt.T @ D0.T
    return Tt, D0, S


def pred_raw(N, xI, xJ, r):
    """導出（173.3 節）：直さない形の `c − c*` ＝ `Σ_界面 s(x_f) ∫_cv ρ (x − x_f) dx ÷ ∫ρ`。"""
    h = 1.0 / N
    tot = int_rho(0.0, 1.0, xI, xJ, r)
    val = 0.0
    for xc, rl, rr in ((xI, 1.0, r), (xJ, r, 1.0)):
        f = int(math.floor(xc / h + 0.5))
        th = (xc - (f * h - 0.5 * h)) / h
        val += float(dFs(f * h)) * h * h * (rr - rl) * th * (1.0 - th) / 2.0
    return val / tot


def theta_scan(N, r, thetas):
    """界面 I を、速度の制御体積の中の割合 θ に置く（J は固定）。返す：θ ごとの (速度の誤差, α, ‖T̃‖_∞)。"""
    h = 1.0 / N
    f0 = int(round(XI0 / h))
    out = []
    for th in thetas:
        xI = f0 * h - 0.5 * h + th * h
        eu, ec, ep, B = errors(N, xI, XJ0, r)
        Tt = np.linalg.inv(B["W"])
        T0 = np.linalg.inv(a_h(N))
        al = min(float(B["W"][f] @ T0[:, f]) for f, _t, _a, _b in B["cuts"])
        out.append((eu, al, float(np.abs(Tt).sum(1).max()), ec, ep))
    return out


TOOLS = {
    "K1": {"長さ": "該当しない：周期の線 N = 16・32"},
    "K2": {"長さ": "該当しない：N = 32・64"},
    "K3": {"長さ": "該当しない：求積（相対の許し 1e-13）"},
    "K4": {"長さ": "該当しない：N = 32 の密な行列"},
    "K5": {"長さ": "該当しない：乱数 200 組の閉じた式"},
    "S1 感度": {"長さ": "該当しない：N = 64"},
}

TY = "1 次元・周期・定常の、係数が跳ぶ楕円型の模型（界面 2 つ。速度の自由度 ＝ 制御体積の運動量 ÷ 質量）"
THS = [1e-6, 1e-3, 0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.0 - 1e-3, 1.0 - 1e-6]

PRED = {
    "P1（173.2 節：構成と証明）界面の制御体積の行だけを `a_θ` に替えた形は、速度の自由度（界面の制御体積を含む全て）・流束の定数 c・点の圧力（全ての中心）が、6 次の型で収束する": {
        "線": "r = 10・1e3・1e-3 × N = 32・64・128（界面は 0.3137・0.7071：位相は N ごとに変わる）：3 つの誤差の、隣どうしの傾き（2 つずつ）が、全て 5.0 以上",
        "見積もり": "173.2 節：`u − ū = W(F* + c) − ū` は、行ごとの求積の誤差（内部 6 次・界面の行は 7 点の補間で 7 次）。c・圧力は、その質量の重みの和",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "誤差が 1e-12 以下になった組は、読めない（丸め）：その組は、傾きを読まずに「読めない」と記す",
        "床": 1e3,
        "型": [TY],
        "固定": {"界面": "x_I = 0.3137、x_J = 0.7071", "流束": "F* = sin(2πx)/(2π) − cos(4πx + 0.3)/(8π)", "純相の中": "6 次の対称な差分（CCD ではない）"},
        "軸": {"比": [10, 1e3, 1e-3], "格子": [32, 64, 128]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、構成（行ごとの求積の次数：証明）"},
        "参照": "無い：比べる相手は、閉じた式の厳密解（区分ごとの積分）。収束させた助変数・細かい格子の解は、使わない",
        "切り方": "無い：全ての制御体積・全ての中心で読む（切らない）",
    },
    "P2（173.3 節：導出）直さない形（全ての行が `𝒜_h`：界面をまたいで、同じ式）は、流束の定数の誤差が h の 2 次で、大きさは `Σ_界面 s(x_f) h²(ρ_右 − ρ_左)θ(1 − θ)/2 ÷ ∫ρ`": {
        "線": "r = 10・1e3・1e-3 × N = 128・256：`(c − c*) ÷ 式` ∈ [0.9, 1.1]",
        "見積もり": "173.3 節：運動量の和の食い違い ＝ 界面の制御体積の、質量の 1 次のモーメント × 流束の勾配。最小の組（N = 32・64、r = 1e3・10・1e-3）の比は 1.002〜1.004",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "式の値の絶対値が 1e-9 以下（2 つの界面の寄与が打ち消す・θ が 0 か 1 に近い）なら、その組は読めない",
        "床": 1e4,
        "型": [TY],
        "固定": {"界面": "x_I = 0.3137、x_J = 0.7071", "流束": "P1 と同じ"},
        "軸": {"比": [10, 1e3, 1e-3], "格子": [128, 256]},
        "最小": {TY: {"組": "この台本の `errors(…, 'raw')`・`pred_raw` を、N = 32 と 64・r = 1e3 と 10 と 1e-3 で、見込みの固定の前に流した（値・式は N = 64・r = 1e3 の物）", "値": -5.407660847304291e-05, "式": -5.3850853012569645e-05,
                      "軸の値": {"比": [10, 1e3, 1e-3], "格子": [32, 64]}}},
        "参照": "無い：比べる相手は、閉じた式の厳密解",
        "切り方": "無い：定数 1 つを読む",
    },
    "P3（173.2 節：証明 + 見積もり）定数は、界面の制御体積の中の割合 θ に依らずに有界：`α = a_θᵀ T e_f`（階数 1 の直しの分母）が 0 から離れ、`‖T̃‖_∞` と誤差が、θ → 0・1 でも大きくならない": {
        "線": "N = 64、r = 1e3・1e-3、θ = 1e-6・1e-3・0.05・0.2・0.35・0.5・0.65・0.8・0.95・1 − 1e-3・1 − 1e-6：`α ≥ 0.4`、`‖T̃‖_∞ ≤ 5.0`、速度の誤差の最大 ÷ θ = 0.5 の値 ≤ 5",
        "見積もり": "173.2 節：α ＝ `T` の列（面 f の基本の関数）の、界面の制御体積の上の、質量の重みの平均。最小の組（θ = 0.05・0.5・0.95、r = 1e3・1e-3）の α は 0.78〜1.00、`‖T̃‖_∞` は 1.37〜2.74",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "無い（α は 0 でない数として読む。0 以下なら外れ）",
        "床": 1e3,
        "型": [TY],
        "固定": {"格子": "N = 64", "界面 J": "0.7071（固定）", "界面 I": "速度の制御体積の中の割合 θ に置く"},
        "軸": {"比": [1e3, 1e-3], "割合 θ": [1e-6, 0.5, 1.0 - 1e-6]},
        "最小": {TY: {"組": "この台本の `theta_scan(64, r, [0.05, 0.5, 0.95])` を、r = 1e3 と 1e-3 で、見込みの固定の前に流した（値は r = 1e3・θ = 0.95 の α、式は見積もりの下限）", "値": 0.781, "式": 0.4,
                      "軸の値": {"比": [1e3, 1e-3], "割合 θ": [0.05, 0.5, 0.95]}}},
        "参照": "無い：比べる相手は、閉じた式の厳密解",
        "切り方": "無い：全ての制御体積で読む",
    },
}


def tools():
    ok = {}
    e = []
    for N in (16, 32):
        x = np.arange(N) / N
        h = 1.0 / N
        ex = (PhiF(x + 0.5 * h) - PhiF(x - 0.5 * h)) / h
        e.append(float(np.abs(a_h(N) @ Fs(x) - ex).max()))
    ok["K1"] = 50.0 <= e[0] / e[1] <= 80.0
    print("(K1) `𝒜_h`：`F*` の点の値 → 平均の誤差 %.3e・%.3e、比 %.1f（6 次なら 64）  %s" % (e[0], e[1], e[0] / e[1], "当たり" if ok["K1"] else "外れ"))
    Bf, Br = build(64, XI0, XJ0, 1.0, "fix"), build(64, XI0, XJ0, 1.0, "raw")
    dW = float(np.abs(Bf["W"] - Br["W"]).max())
    e32, e64 = errors(32, XI0, XJ0, 1.0)[0], errors(64, XI0, XJ0, 1.0)[0]
    ok["K2"] = dW <= 1e-2 and 50.0 <= e32 / e64 <= 80.0
    print("(K2) 一様な密度：直した行と `𝒜_h` の行の差の最大 %.2e（7 点の補間と 5 点の式の差）。速度の誤差 %.3e・%.3e、比 %.1f  %s" % (dW, e32, e64, e32 / e64, "当たり" if ok["K2"] else "外れ"))
    N, r = 32, 1e3
    cs, ubar, m = exact(N, XI0, XJ0, r)
    rho = lambda x: r if XI0 <= (x % 1.0) < XJ0 else 1.0                                                 # noqa: E731
    w = 0.0
    for f in (0, 9, 10, 11, 22, 23):
        a, b = f / N - 0.5 / N, f / N + 0.5 / N
        pts = [t for t in (XI0, XJ0) if a < t < b]
        mq = quad(rho, a, b, points=pts, epsabs=1e-15, epsrel=1e-13)[0]
        qq = quad(lambda x: rho(x) * (float(Fs(x)) + cs), a, b, points=pts, epsabs=1e-15, epsrel=1e-13)[0]
        w = max(w, abs(mq - m[f]) / m[f], abs(qq / mq - ubar[f]))
    tq = quad(lambda x: rho(x) * (float(Fs(x)) + cs), 0.0, 1.0, points=[XI0, XJ0], epsabs=1e-11, epsrel=1e-11, limit=400)[0]
    w = max(w, abs(tq) / r)
    ok["K3"] = w <= 1e-10
    print("(K3) 厳密な積分（閉じた式）と求積の差の最大（`m_f`・`ū_f`・`∫ρ(F* + c*)`）%.1e  %s" % (w, "当たり" if ok["K3"] else "外れ"))
    B = build(32, XI0, XJ0, 10.0)
    Tt, D0, S = operators(B)
    ev = np.linalg.eigvalsh(0.5 * (S + S.T))
    c, u = solve_closed(B)
    b = D0 @ (Fs(B["xf"]))
    ph = np.linalg.lstsq(S, b, rcond=None)[0]
    uS = (Tt.T @ D0.T @ ph) / B["m"]
    uS = uS - (B["m"] @ uS) / B["m"].sum()
    v1 = float(np.abs(Tt.sum(1) - 1.0).max())
    v2 = float(np.abs(S - S.T).max() / np.abs(S).max())
    v3 = float(ev[1] / ev[-1])
    v4 = float(np.abs(uS - (u - (B["m"] @ u) / B["m"].sum())).max())
    ok["K4"] = v1 <= 1e-10 and v2 <= 1e-9 and abs(ev[0]) / ev[-1] <= 1e-10 and v3 > 1e-9 and v4 <= 1e-7
    print("(K4) 前提：`T̃1 − 1` %.1e、S の非対称 %.1e、固有値 最小 ÷ 最大 %.1e・2 番目 ÷ 最大 %.2e。連立を解いた速度と閉じた式の差 %.1e  %s" % (v1, v2, abs(ev[0]) / ev[-1], v3, v4, "当たり" if ok["K4"] else "外れ"))
    rng = np.random.default_rng(4)
    w = 0.0
    for _ in range(200):
        th, rr = rng.uniform(0.0, 1.0), 10.0 ** rng.uniform(-3.0, 3.0)
        J = (th + (1.0 - th) * rr) * (th + (1.0 - th) / rr)
        w = max(w, abs(J - (1.0 + th * (1.0 - th) * (rr - 1.0) ** 2 / rr)) / J)
    ok["K5"] = w <= 1e-12
    print("(K5) 切られたセル：`(∫ρ)(∫β)/h² − [1 + θ(1 − θ)(r − 1)²/r]` の相対の最大（乱数 200 組）%.1e  %s" % (w, "当たり" if ok["K5"] else "外れ"))
    ef, er = errors(64, XI0, XJ0, 1e3, "fix")[1], errors(64, XI0, XJ0, 1e3, "raw")[1]
    ok["S1 感度"] = er > 100.0 * ef
    print("(S1 感度) r = 1e3・N = 64：`|c − c*|` 直さない形 %.3e、直した形 %.3e（比 %.1e）  %s" % (er, ef, er / ef, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    res = {}
    okk = True
    for r in (10.0, 1e3, 1e-3):
        E = [errors(N, XI0, XJ0, r)[:3] for N in (32, 64, 128)]
        for j, name in enumerate(("速度の自由度", "流束の定数 c", "点の圧力")):
            v = [E[i][j] for i in range(3)]
            if min(v) <= 1e-12:
                print("    r = %-6g %s：誤差 %s：読めない（丸め）" % (r, name, "・".join("%.3e" % x for x in v)))
                okk = False
                continue
            sl = [math.log(v[i] / v[i + 1]) / math.log(2.0) for i in range(2)]
            okk = okk and all(s >= 5.0 for s in sl)
            print("    r = %-6g %s：誤差（N = 32・64・128）%s、傾き %s" % (r, name, "・".join("%.3e" % x for x in v), "・".join("%.2f" % s for s in sl)), flush=True)
    res[keys[0]] = bool(okk)
    print("P1：直した形の 3 つの誤差の傾きが、全て 5.0 以上  %s" % ("当たり" if okk else "外れ"))
    rat, readable = [], True
    for r in (10.0, 1e3, 1e-3):
        for N in (128, 256):
            B = build(N, XI0, XJ0, r, "raw")
            cs = exact(N, XI0, XJ0, r)[0]
            c = solve_closed(B)[0]
            pr = pred_raw(N, XI0, XJ0, r)
            if abs(pr) <= 1e-9:
                readable = False
                print("    r = %-6g N = %d：式の値 %.2e：読めない" % (r, N, pr))
                continue
            rat.append((c - cs) / pr)
            print("    r = %-6g N = %d：直さない形の `c − c*` = %+.6e、式 %+.6e、比 %.4f（界面の割合 θ = %s）" % (r, N, c - cs, pr, rat[-1], "・".join("%.3f" % t for _f, t, _a, _b in B["cuts"])), flush=True)
    res[keys[1]] = bool(readable and all(0.9 <= x <= 1.1 for x in rat))
    print("P2：直さない形の `(c − c*) ÷ 式` %.4f〜%.4f%s  %s" % (min(rat), max(rat), "" if readable else "（読めない組が在る）", "当たり" if res[keys[1]] else "外れ"))
    okk = True
    for r in (1e3, 1e-3):
        sc = theta_scan(64, r, THS)
        ref = sc[THS.index(0.5)][0]
        amin, tmax, emax = min(s[1] for s in sc), max(s[2] for s in sc), max(s[0] for s in sc)
        okk = okk and amin >= ALO and tmax <= THI and emax <= 5.0 * ref
        print("    r = %-6g：α %s" % (r, "・".join("%.3f" % s[1] for s in sc)))
        print("              ‖T̃‖_∞ %s" % "・".join("%.3f" % s[2] for s in sc))
        print("              速度の誤差 %s（θ = 0.5 の値 %.3e、最大 ÷ それ %.2f）" % ("・".join("%.2e" % s[0] for s in sc), ref, emax / ref), flush=True)
    res[keys[2]] = bool(okk)
    print("P3：α ≥ %.2f・‖T̃‖_∞ ≤ %.1f・誤差の最大 ÷ θ = 0.5 の値 ≤ 5  %s" % (ALO, THI, "当たり" if okk else "外れ"))
    return res


ALO, THI = 0.4, 5.0


def measure_cond():
    """測るだけ（173.2 節）：連立 `S = D₀T̃M⁻¹T̃ᵀD₀ᵀ` の条件数（0 の固有値を除く：最大 ÷ 2 番目）と、2 点の形（T̃ = I）・直さない形との比。N = 32・64、r = 10・1e3・1e-3、θ = 0.05・0.5・0.95。"""
    for N in (32, 64):
        h = 1.0 / N
        f0 = int(round(XI0 / h))
        for r in (10.0, 1e3, 1e-3):
            row = []
            for th in (0.05, 0.5, 0.95):
                xI = f0 * h - 0.5 * h + th * h
                cd = []
                for mode in ("fix", "raw", "two"):
                    S = operators(build(N, xI, XJ0, r, mode))[2]
                    ev = np.linalg.eigvalsh(0.5 * (S + S.T))
                    cd.append(ev[-1] / ev[1])
                row.append("θ = %.2f：%.3e（÷ 2 点 %.2f、÷ 直さない %.2f）" % (th, cd[0], cd[0] / cd[2], cd[0] / cd[1]))
            print("N = %-3d r = %-6g｜%s" % (N, r, "｜".join(row)), flush=True)


def measure_read():
    """測るだけ（173.3 節）：直した形の乗数 p̂（`D₀ᵀp̂ = T̃⁻ᵀ M u` の累積）を、(a) 中心の点の値 (b) セルの平均、と読んだ時の、厳密解との差の最大（界面から 3 セル以内と、それより外）。
    並べる物：運動量の累積（点の値への戻し）の誤差。N = 32・64・128、r = 1e3。基準は、界面から遠い 1 点で合わせる。"""
    r = 1e3
    for N in (32, 64, 128):
        B = build(N, XI0, XJ0, r)
        cs, ubar, m = exact(N, XI0, XJ0, r)
        c, u = solve_closed(B)
        h = B["h"]
        dp = B["W"].T @ (m * u)                       # (D₀ᵀp̂)_f = p̂_f − p̂_{f−1}：セル f と f − 1 の差（セル c ＝ [x_c, x_{c+1}]、中心 y_c）
        ph = np.cumsum(dp)
        yc = (np.arange(N) + 0.5) * h
        ppt = np.array([int_rho(0.0, y, XI0, XJ0, r, PhiF) + cs * int_rho(0.0, y, XI0, XJ0, r) for y in yc])
        # セルの平均：p の原始関数を、区分ごとの求積で
        pav = np.array([quad(lambda x: int_rho(0.0, x, XI0, XJ0, r, PhiF) + cs * int_rho(0.0, x, XI0, XJ0, r), y - 0.5 * h, y + 0.5 * h,
                             points=[t for t in (XI0, XJ0) if y - 0.5 * h < t < y + 0.5 * h] or None, epsabs=1e-14, epsrel=1e-12)[0] / h for y in yc])
        near = np.zeros(N, bool)
        for xc in (XI0, XJ0):
            near |= np.abs(yc - xc) <= 3.0 * h
        out = []
        for ex in (ppt, pav):
            d = ph - ex
            d = d - d[0]
            out.append((float(np.abs(d[near]).max()), float(np.abs(d[~near]).max())))
        ep = np.cumsum(m * (u - ubar))
        print("N = %-3d｜乗数を点の値と読む：界面の近く %.3e・外 %.3e｜セルの平均と読む：%.3e・%.3e｜運動量の累積（点の値）の誤差 %.3e" % (N, out[0][0], out[0][1], out[1][0], out[1][1], float(np.abs(ep).max())), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"cond": measure_cond, "read": measure_read}, PRED, TOOLS, __file__)
