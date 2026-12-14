"""#482 順 192 の段 4（B の #482 7690872529：ユーザーの承認その 137 の 2 の (4)）：段 1 の構成 1 つの、数の確かめ 1 本。これで、G6 の理論は終わり。
`design/482_192_sixth_order_moments.md` の 192.8 節。門つき（`_template.entry12`）。1 回だけ（当たっても外れても、流し直さない・候補を替えない）。
**方式（同一性）**：順 190〜191 と同じ最小の模型（1 次元の環・密度の帯の並進・拘束なし・時間は厳密〔Radau〕）・対角の質量（配った B₂）・行は 1 次式に厳密・`sym(K) = 0` の閉じ方。
  純相の基は、**局所の陽な 6 次の中心の差分（面の値 6 点）：CCD ではない・CCD から導いた作用素でもない。** 試作の結果ではない。採用の候補の設計ではない。
比べる 3 つ（B の文のとおり）：
  (S6) 6 点の基・窓 ±3・補題 190-2 の閉じ方 ＋ **補題 192-1 の S（打ち切りの 3〜6 次のモーメントを、各時刻に 0）**：確かめる構成。
  (N6) 6 点の基・窓 ±3・補題 190-2 の閉じ方だけ（S を足さない：4 次のモーメントの時間平均が残る）。
  (R4) 順 190c の 4 点の構成（記録：L∞ 1.53〜1.76 次・質量のノルム 2.11〜2.16 次。時刻の指数は、順 191b：L∞ の中央値 0.42・質量のノルム 0.51）。流し直さない（道具の行で、1 点だけ再現を見る）。
固定（流す前）：界面の位相 φ = 0.2・0.5・0.8／密度比 1e3／格子 N = 128・256・512／時刻 1/8・1/4・1/2・1（同じ流しの途中）／比べる相手 ＝ 厳密解 `sin 2π(x − t)` の、セルの中心の値／
  L∞ ＝ 全てのセルの `|u_i − 厳密|` の最大（重みなし）、質量のノルム ＝ `‖√μ(u − 厳密)‖ ÷ ‖√μ 厳密‖`：順 190c・191b と同じ定義。
**見分けられるかの見積もり（B の求めの 1 行。式に入れただけ：道具の行 S1 が印字する）**：
  法則（形式の導出）の漸近の値は、L∞ の格子の次数で S6 2.0／N6 1.71／R4 1.6。**N ≤ 512・時刻 ≤ 1 は、漸近の前**：一様な媒質・点の源の模型の式では、この範囲の見かけの次数は、
  **S6（m = 7）1.85〜1.92／N6（m = 4）1.53〜1.69／R4（m = 2）1.50〜1.63**。⇒ **S6 と N6 は、見分けられる見込み（差 0.2〜0.3。対ごとの振れ ±0.13・24 個の中央値の振れ ±0.05 と見る）。N6 と R4 は、見分けられない（差 0.05 の程度）。S6 が「ちょうど 2.0」に見える事は、この範囲では、見込まない（1.85〜1.92）。**
  足し（固定の中に入れる）：**時刻を 1 まで延ばして、溜まり方の差も読む**。模型の式の、時刻の指数（対（1/4 → 1/2）（1/2 → 1）、N = 256・512）：S6 で L∞ 0.08〜0.10・質量のノルム 0.05〜0.07（ほぼ溜まらない）、N6 で 0.31〜0.37・0.36〜0.37。
  振れの幅の出どころ：順 190c・191b の記録（L∞ の格子の次数 1.52〜1.79、L∞ の時刻の指数は N = 256 で 0.37〜0.48、質量のノルムは ±0.03 の内）。
**見込み・線・読み方（流す前に固定。S6・N6 の誤差は、試しで計算していない：流してよいのは道具の行だけ）**
  P1：S6 の L∞ の格子の次数（位相 3 × 時刻 4 × 対 2 ＝ 24 個）の**中央値が 1.80 以上**（模型 1.85〜1.92 から、中央値の振れ 0.05 を引いた線）。
  P2：その中央値が、N6 の同じ 24 個の中央値より **0.15 以上 高い**（模型の差 0.2〜0.3）。
  P3：S6 の時刻の指数（N = 256・512、位相 3、対（1/4 → 1/2）（1/2 → 1）＝ 12 個）の中央値が、**L∞ で 0.25 以下・質量のノルムで 0.20 以下**（模型 0.08〜0.10・0.05〜0.07。N6 の模型は 0.31〜0.37・0.36〜0.37）。
  P4：S6 の質量のノルムの格子の次数（24 個）の中央値が 2.25 以上（模型 2.40〜2.45。N6 の模型 2.13）。
  読み方（3 つの語。**D の実装だけの語**：B の決めのとおり、全体の語は、C の自前の実装も当たりの時だけ「成立」）：
    **成立** ＝ P1・P2・P3 が全て当たり（L∞ が 2 次の近くで・S を足さない物より高く・溜まらない）。
    **不成立** ＝ S6 の L∞ の格子の次数の中央値が 1.70 以下（N6・R4 と見分けられない）、または、S6 の質量のノルムの時刻の指数の中央値が 0.30 以上（溜まっている）。
    **判断できない** ＝ ほか。
  心配（見積もりに入れていない）：模型は一様な媒質。実際は、軽いセルの溜まらない誤差（`h² ×` 密度比の程度の係数）が、L∞ の床になり得る（その時、次数は 2 に見える側）。閉じ方 S の、軽い行への効き。
  測るだけ（読む行の印字に並べる）：S6・N6 の全ての時刻・格子の L∞・質量のノルム、N6 の時刻の指数、エネルギーの変化、最大の誤差のセルの位置。
  打ち切り：1 回。道具の行が外れたら、流さない。
道具の行（`--tools`）
  (U0) 構成（N = 64・密度比 1e3・位相 0.2・界面の位置 100 個）：S6 で、`‖K + Kᵀ‖`・一様な場と運動量・1 次式の行の残り ≤ 1e-12、**3〜6 次のモーメントが、各時刻に ≤ 1e-10**、0〜2 次の時間平均 ≤ 1e-6。
       N6 で、4 次のモーメントの時間平均 ÷ (1 − ε) が、前の縁 +0.245・後ろの縁 −0.245（±0.002：順 192 の手元の確かめの値）。疎な形の行列 ＝ 密な形（1e-12）。
  (U1) 答えの分かっている行（密度比 1 で 6 次）：6 点の基・N = 16・32・位相 0.5・時刻 1/8：L∞ が、位相の速さの誤差の式 `2 sin(δ/2)`、`δ = N t [θ − (3/2) sin θ + (3/10) sin 2θ − (1/30) sin 3θ]` の [0.97, 1.001] 倍、格子の次数 5.5 以上。
  (U2 参照) 時間の積分：S6・N6、N = 128・256・512、位相 0.5、時刻 1 まで：Radau の許容 1e-10 と 1e-12 の、各時刻の値の差の最大 ≤ 1e-9。質量の総和は、どの時刻も始めと同じ（1e-10）。
  (U3) 順 190c の記録の再現（4 点の構成・N = 128・位相 0.5・時刻 1/8）：質量のノルム 2.670e-04・L∞ 1.942e-02（相対 1e-3）。
  (S1 感度) 読みが、3 つを見分けるかの、模型の式の値（上の見積もりの印字）：S6（m = 7）の L∞ の格子の次数の中央値 − N6（m = 4）の中央値 ≥ 0.15、S6 の時刻の指数 ≤ 0.2・N6 ≥ 0.3。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M190C = _load("m190c_192b", "482_190c_linf_fine.py")
Sch, PHIS = M190C.Sch, M190C.PHIS
NF = (128, 256, 512)
TS = (0.125, 0.25, 0.5, 1.0)
HW6 = 3
W6 = ((0, 37.0 / 60.0), (1, -8.0 / 60.0), (2, 1.0 / 60.0))
KILL = (3, 4, 5, 6)


def a6(S, t, kill, info=False):
    """6 点の基・窓 ±3・補題 190-2 の閉じ方（＋ kill が空でなければ、補題 192-1 の S）の `A(t) = M⁻¹(K − ½ diag μ′)`（疎）。"""
    n = S.n
    S._t = t
    mu, mud, d, dd, F = S.geom(t)
    f = np.arange(n); L, Rr = f, (f + 1) % n
    rows, cols, vals = [], [], []
    for k, w in W6:
        for c in ((L - k) % n, (Rr + k) % n):
            rows += [Rr, L]; cols += [c, c]; vals += [F * w, -F * w]
    rows.append(f); cols.append(f); vals.append(-0.5 * mud)
    K0 = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    lo, hi = S.R.lohi(t)
    br, bc, bv, out = [], [], [], []
    for edge in (hi, lo):
        e0 = math.floor(edge if S.tm is None else edge + (S.tm - t))
        off = np.arange(-HW6, HW6 + 1); W = (e0 + off) % n; y = e0 + off + 0.5 - edge
        offx = np.arange(-HW6 - 4, HW6 + 5); E = (e0 + offx) % n; ye = e0 + offx + 0.5 - edge
        K0W = K0[W]
        ulin = np.zeros(n); ulin[E] = ye
        rho2 = 0.5 * mud[W] * y - mu[W] - K0W @ ulin
        KWW = K0W[:, W].toarray()
        NW = 0.5 * (KWW + KWW.T)
        q = NW @ y + rho2
        gam = float(y @ q)
        yc = y - y.mean(); z = yc / (yc @ yc); r = q - gam * z
        X = gam * np.outer(z, z) + np.outer(r, z) - np.outer(z, r) - NW
        v2 = np.zeros(n); v2[E] = ye * ye
        tau0 = K0W @ v2 + 0.5 * mud[W] * y * y + X @ (y * y) - mud[W] * y * y + 2.0 * mu[W] * y   # τ(y²) = T y² − (M y²)′、T = K + ½M′
        mk0 = np.array([float((y ** k) @ tau0) for k in range(7)])
        Sf = np.zeros_like(X)
        if kill:
            B = np.column_stack([np.ones(W.size), y]); P = np.eye(W.size) - B @ np.linalg.solve(B.T @ B, B.T)
            V = {k: P @ (y ** k) for k in (2,) + tuple(kill)}
            A = np.vstack([V[k] for k in (2,) + tuple(kill)])
            rhs = np.array([0.0] + [-mk0[k] / (V[2] @ V[2]) for k in kill])
            a = P @ np.linalg.lstsq(A, rhs, rcond=None)[0]
            Sf = np.outer(a, V[2]) - np.outer(V[2], a)
        Xt = X + Sf
        br.append(np.repeat(W, W.size)); bc.append(np.tile(W, W.size)); bv.append(Xt.ravel())
        if info:
            tau = tau0 + Sf @ (y * y)
            out.append({"W": W, "y": y, "E": E, "ye": ye, "mk": np.array([float((y ** k) @ tau) for k in range(7)]), "gam": gam})
    K = K0 + sp.csr_matrix((np.concatenate(bv), (np.concatenate(br), np.concatenate(bc))), shape=(n, n))
    A = (sp.diags(1.0 / mu) @ (K - sp.diags(0.5 * mud))).tocsc()
    return (A, K, (mu, mud), out) if info else A


def run6(n, phi, kill, tmax=1.0, rtol=1e-10, ratio=1e3):
    S = Sch(n, ratio, phi, "b2", 4)                                          # 質量・流束・読みは、順 190b の Sch（base の引数は使わない）
    R = S.R
    targets = [t * n for t in TS if t <= tmax + 1e-12]
    T = targets[-1]
    u = S.read(0.0)
    mu0 = S.geom(0.0)[0]
    E0, m0 = 0.5 * float(mu0 @ (u * u)), float(mu0.sum())
    ks = sorted(set([0.0] + R.events(0.0, T) + targets + [float(n * j) for j in range(1, int(T // n) + 1)]))
    lo0, wb = R.lo0, R.wb
    xc = np.arange(n) + 0.5
    cache = {}

    def Aof(t):
        if cache.get("t") != t:
            cache["t"], cache["A"] = t, a6(S, t, kill)
        return cache["A"]

    out = []
    for ta, tb in zip(ks[:-1], ks[1:]):
        S.tm = 0.5 * (ta + tb)
        base = n * math.floor(S.tm / n)
        R.lohi = (lambda b: (lambda t: (lo0 + t - b, lo0 + t - b + wb)))(base)
        cache.clear()
        u = solve_ivp(lambda t, yv: Aof(t) @ yv, (ta, tb), u, method="Radau", rtol=rtol, atol=1e-3 * rtol, jac=lambda t, yv: Aof(t)).y[:, -1]
        if not np.isfinite(u).all() or float(np.abs(u).max()) > 1e6:
            raise RuntimeError("解が発散した（N = %d・位相 %.1f・時刻 %.4f）" % (n, phi, tb / n))
        if any(abs(tb - tg) < 1e-9 for tg in targets):
            keep = S.tm
            S.tm = None
            mu = S.geom(tb)[0]
            ue = S.read(tb)
            S.tm = keep
            e = u - ue
            i = int(np.argmax(np.abs(e)))
            lo = R.lohi(tb)[0]
            out.append({"t": tb / n, "linf": float(np.abs(e).max()), "mass": float(np.linalg.norm(np.sqrt(mu) * e) / np.linalg.norm(np.sqrt(mu) * ue)),
                        "dE": (0.5 * float(mu @ (u * u)) - E0) / E0, "msum": float(mu.sum()) / m0 - 1.0, "pos": float((xc[i] - lo + n / 2) % n - n / 2), "u": u.copy()})
    return out


def _job(arg):
    return arg, [{k: v for k, v in s.items() if k != "u"} for s in run6(*arg)]


def _job_u(arg):
    return run6(*arg)


def _sl(a, b):
    return math.log(a / b) / math.log(2.0)


def model(N, m, base, t):
    """式に入れただけ：一様な媒質・縁と一緒に動く m 階の差分の形の点の源（大きさ ∝ h）への応答の (L∞, L2)。"""
    th = 2 * np.pi * np.fft.fftfreq(16 * N)
    om = (8 * np.sin(th) - np.sin(2 * th)) / 6 if base == 4 else 1.5 * np.sin(th) - 0.3 * np.sin(2 * th) + np.sin(3 * th) / 30
    dw = N * (om - th)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where(np.abs(dw) > 1e-13, (1 - np.exp(-1j * dw * t)) / (1j * dw), t)
    e = np.fft.ifft((2j * np.sin(th / 2)) ** m * g) / N
    return float(np.abs(e).max()), float(np.sqrt((np.abs(e) ** 2).sum() / N))


def horders(get):
    """get(N, t) → 値。位相ごとでなく、1 つの系列の、時刻 4 × 対 2 の次数。"""
    return [_sl(get(a, t), get(b, t)) for t in TS for a, b in ((128, 256), (256, 512))]


def texps(get):
    return [_sl(get(N, TS[i + 1]), get(N, TS[i])) for N in (256, 512) for i in (1, 2)]


TOOLS = {
    "U0": {"長さ": "該当しない：行列の確かめ（N = 64、密度比 1e3、位相 0.2、界面の位置 100 個）"},
    "U1": {"長さ": "N = 16・32、密度比 1、位相 0.5、時刻 1/8（6 点の基）"},
    "U2 参照": {"長さ": "N = 128・256・512、密度比 1e3、位相 0.5、時刻 1 まで（S6・N6）"},
    "U3": {"長さ": "N = 128、密度比 1e3、位相 0.5、時刻 1/8（順 190c の 4 点の構成）"},
    "S1 感度": {"長さ": "該当しない：式に入れただけ（一様な媒質の模型。N = 128・256・512、時刻 1/8〜1）"},
}

TY = "1 次元の環・密度の帯の並進・拘束なし・時間は厳密。配った質量（B₂）＋ 局所の陽な 6 次の基（面の値 6 点）＋ 補題 190-2 の閉じ方（窓 ±3）＋ 補題 192-1 の S（3〜6 次のモーメントを各時刻に 0）"
_FIX = {"領域": "長さ 1・周期（セルの幅 1/N）", "帯": "後ろの縁 1/8 + φ/N・幅 5/16 + 1/(2N)", "運ばれる量": "sin 2π(x − t)", "時間": "厳密（Radau・許容 1e-10）", "窓": "縁の在るセル ±3", "z": "y − ȳ を、長さの 2 乗で割った物", "S": "a v₂ᵀ − v₂ aᵀ（a·v₂ = 0、a·v_k = −m_k⁰/‖v₂‖²、k = 3…6）"}


def _pred(line, est):
    return {"線": line, "見積もり": est, "感度": "S1 感度", "時刻": "1/8・1/4・1/2・1（同じ流しの途中。縁の位相は、どの時刻も始めと同じ）",
            "退化": "誤差が 1e-7 より小さい時は、次数・指数を読まない（外れと数える）：時間の積分の限り 1e-9 の 100 倍", "床": 100.0,   # 読む量の最小 ÷ 時間の積分の限り
            "型": [TY], "固定": _FIX, "軸": {"密度比": [1e3], "格子": [128, 256, 512], "時刻": [0.125, 1.0]},
            "最小": {TY: "該当しない：B の条件（#482 7690872529）で、1 回・流す前に固定。S6・N6 の誤差は、固定の前に試しで計算しない。見積もりは、順 191・192 の式と、一様な媒質の模型の式だけ"},
            "参照": {"道具": "U2 参照", "範囲": {"密度比": [1e3], "格子": [128, 256, 512], "時刻": [0.125, 1.0]}},
            "切り方": "無い：全てのセル"}


PRED = {
    "P1（見積もり：模型の式で 1.85〜1.92）S6 の L∞ の格子の次数の中央値は 1.80 以上": _pred(
        "密度比 1e3・位相 3 × 時刻 4 × 対（128, 256）（256, 512）の 24 個：S6 の L∞ の格子の次数の中央値 ≥ 1.80",
        "時間平均のモーメントが 0〜6 次まで 0：法則（形式）で漸近は 2.0。この範囲は漸近の前：模型の式で 1.85〜1.92。中央値の振れ 0.05"),
    "P2（見積もり：模型の式の差 0.2〜0.3）S6 の L∞ の格子の次数は、S を足さない N6 より高い": _pred(
        "同じ 24 個ずつ：S6 の中央値 − N6 の中央値 ≥ 0.15",
        "N6 は 4 次のモーメントの時間平均が残る（m = 4）：模型の式で 1.53〜1.69。S6 は 1.85〜1.92"),
    "P3（見積もり：模型の式で 0.08〜0.10・0.05〜0.07）S6 の誤差は、時刻とともに溜まらない": _pred(
        "N = 256・512、位相 3、時刻の対（1/4 → 1/2）（1/2 → 1）の 12 個：S6 の時刻の指数の中央値が、L∞ で 0.25 以下・質量のノルムで 0.20 以下",
        "溜まる成分が `m ≥ 7` まで消える：時刻の指数は 0 の近く。模型の式で L∞ 0.08〜0.10・質量のノルム 0.05〜0.07（N6：0.31〜0.37・0.36〜0.37。4 点の記録：0.42・0.51）"),
    "P4（見積もり：模型の式で 2.40〜2.45）S6 の質量のノルムの格子の次数の中央値は 2.25 以上": _pred(
        "P1 と同じ 24 個：S6 の質量のノルムの格子の次数の中央値 ≥ 2.25",
        "溜まらない誤差は、少数のセルの `h²`：質量のノルムでは `h^{2.5}` の近く。模型の式で 2.40〜2.45（N6：2.13）"),
}


def _model_summary():
    def series(m, base, k):
        return (lambda N, t: model(N, m, base, t)[k])
    out = {}
    for nm, (m, base) in (("S6", (7, 6)), ("N6", (4, 6)), ("R4", (2, 4))):
        out[nm] = {"h∞": horders(series(m, base, 0)), "h2": horders(series(m, base, 1)), "t∞": texps(series(m, base, 0)), "t2": texps(series(m, base, 1))}
    return out


def tools():
    import multiprocessing as mp
    ok = {}
    # (U0) 構成
    n = 64
    w = {"sym": 0.0, "cons": 0.0, "row": 0.0, "mk": 0.0, "dense": 0.0}
    acc = {"S6": [np.zeros(7), np.zeros(7)], "N6": [np.zeros(7), np.zeros(7)]}
    S = Sch(n, 1e3, 0.2, "b2", 4)
    evs = np.array(S.R.events(0.0, 5.0)); ns = 100
    for t in evs[0] + (np.arange(ns) + 0.5) / ns:
        k = int(np.searchsorted(evs, t)); S.tm = 0.5 * ((evs[k - 1] if k > 0 else 0.0) + evs[k])
        for nm, kill in (("S6", KILL), ("N6", ())):
            A, K, (mu, mud), out = a6(S, t, kill, info=True)
            Kd = K.toarray()
            for j, o in enumerate(out):
                acc[nm][j] += o["mk"] / ns
            if nm == "S6":
                w["sym"] = max(w["sym"], float(np.abs(Kd + Kd.T).max()))
                w["cons"] = max(w["cons"], float(np.abs(Kd.sum(0) + 0.5 * mud).max()), float(np.abs(Kd.sum(1) - 0.5 * mud).max()))
                for o in out:
                    u = np.zeros(n); u[o["E"]] = 0.7 + 1.3 * o["ye"]
                    w["row"] = max(w["row"], float(np.abs((Kd @ u - (0.5 * mud * u - 1.3 * mu))[o["W"]]).max()))
                    w["mk"] = max(w["mk"], float(np.abs(o["mk"][3:7]).max()))
                w["dense"] = max(w["dense"], float(np.abs(A.toarray() - (Kd - 0.5 * np.diag(mud)) / mu[:, None]).max()))
    S.tm = None
    low = max(float(np.abs(acc["S6"][j][:3]).max()) for j in (0, 1))
    m4 = [acc["N6"][j][4] / (1.0 - 1e-3) for j in (0, 1)]
    ok["U0"] = w["sym"] <= 1e-12 and w["cons"] <= 1e-12 and w["row"] <= 1e-12 and w["mk"] <= 1e-10 and low <= 1e-6 and abs(m4[0] - 0.245) <= 0.002 and abs(m4[1] + 0.245) <= 0.002 and w["dense"] <= 1e-12
    print("(U0) S6：‖K + Kᵀ‖ %.1e・一様な場と運動量 %.1e・1 次式の行 %.1e（線 1e-12）、3〜6 次のモーメントの各時刻の最大 %.1e（線 1e-10）、0〜2 次の時間平均 %.1e（線 1e-6）。N6 の 4 次の時間平均 %+.4f・%+.4f（線 ±0.245 ± 0.002）。疎 − 密 %.1e  %s" % (
        w["sym"], w["cons"], w["row"], w["mk"], low, m4[0], m4[1], w["dense"], "当たり" if ok["U0"] else "外れ"), flush=True)
    # 流し
    jobs = [(16, 0.5, (), 0.125, 1e-10, 1.0), (32, 0.5, (), 0.125, 1e-10, 1.0)] + [(nn, 0.5, kill, 1.0, tol) for nn in NF for kill in (KILL, ()) for tol in (1e-10, 1e-12)]
    order = sorted(jobs, key=lambda x: -x[0])
    with mp.get_context("fork").Pool(8) as pool:
        rs = dict(zip(order, pool.map(_job_u, order)))
    # (U1) 密度比 1 で 6 次
    rat, e1 = [], []
    for nn in (16, 32):
        s = rs[(nn, 0.5, (), 0.125, 1e-10, 1.0)][0]
        th = 2 * math.pi / nn
        dl = nn * 0.125 * (th - 1.5 * math.sin(th) + 0.3 * math.sin(2 * th) - math.sin(3 * th) / 30)
        rat.append(s["linf"] / (2 * math.sin(0.5 * dl))); e1.append(s["linf"])
    o1 = _sl(e1[0], e1[1])
    ok["U1"] = all(0.97 <= x <= 1.001 for x in rat) and o1 >= 5.5
    print("(U1) 密度比 1・6 点の基：L∞ ÷ 2 sin(δ/2)（N = 16・32）%s（線 [0.97, 1.001]）、格子の次数 %.2f（線 5.5 以上）  %s" % ("・".join("%.4f" % x for x in rat), o1, "当たり" if ok["U1"] else "外れ"), flush=True)
    # (U2 参照)
    d2, ms = 0.0, 0.0
    for nn in NF:
        for kill in (KILL, ()):
            a, b = rs[(nn, 0.5, kill, 1.0, 1e-10)], rs[(nn, 0.5, kill, 1.0, 1e-12)]
            d2 = max(d2, max(float(np.abs(x["u"] - y["u"]).max()) for x, y in zip(a, b)))
            ms = max(ms, max(abs(x["msum"]) for x in a))
    ok["U2 参照"] = d2 <= 1e-9 and ms <= 1e-10
    print("(U2 参照) S6・N6・N = 128・256・512・時刻 1 まで：Radau の許容 1e-10 と 1e-12 の、各時刻の値の差の最大 %.1e（線 1e-9）。質量の総和の差 %.1e（線 1e-10）  %s" % (d2, ms, "当たり" if ok["U2 参照"] else "外れ"), flush=True)
    # (U3) 順 190c の記録
    r4 = M190C.run_s(128, 0.5)
    d3 = max(abs(r4["mass"] / 2.670e-04 - 1.0), abs(r4["linf"] / 1.942e-02 - 1.0))
    ok["U3"] = d3 <= 1e-3
    print("(U3) 順 190c の記録の再現（4 点・N = 128・位相 0.5・時刻 1/8）：相対の差の最大 %.1e（線 1e-3）  %s" % (d3, "当たり" if ok["U3"] else "外れ"), flush=True)
    # (S1 感度) 模型の式
    md = _model_summary()
    for nm in ("S6", "N6", "R4"):
        print("(S1 感度) 模型の式・%s：L∞ の格子の次数 %.2f〜%.2f（中央値 %.2f）・質量のノルム（L2）%.2f〜%.2f｜時刻の指数：L∞ %.2f〜%.2f・L2 %.2f〜%.2f" % (
            nm, min(md[nm]["h∞"]), max(md[nm]["h∞"]), float(np.median(md[nm]["h∞"])), min(md[nm]["h2"]), max(md[nm]["h2"]),
            min(md[nm]["t∞"]), max(md[nm]["t∞"]), min(md[nm]["t2"]), max(md[nm]["t2"])), flush=True)
    gap = float(np.median(md["S6"]["h∞"]) - np.median(md["N6"]["h∞"]))
    ok["S1 感度"] = gap >= 0.15 and max(md["S6"]["t∞"] + md["S6"]["t2"]) <= 0.2 and min(md["N6"]["t∞"] + md["N6"]["t2"]) >= 0.3
    print("     S6 と N6 の、L∞ の格子の次数の中央値の差 %.2f（線 0.15 以上）、S6 の時刻の指数は 0.2 以下・N6 は 0.3 以上：%s" % (gap, "当たり" if ok["S1 感度"] else "外れ"), flush=True)
    return ok


def main():
    import multiprocessing as mp
    keys = list(PRED)
    jobs = [(nn, p, kill, 1.0) for nn in (512, 256, 128) for p in PHIS for kill in (KILL, ())]
    with mp.get_context("fork").Pool(9) as pool:
        res = dict(pool.imap_unordered(_job, jobs, chunksize=1))
    val, deg = {}, False
    for nm, kill in (("S6", KILL), ("N6", ())):
        H, HM, TI, TM = [], [], [], []
        for p in PHIS:
            r = {nn: res[(nn, p, kill, 1.0)] for nn in NF}
            for nn in NF:
                print("%s・N = %d・位相 %.1f｜時刻 %s｜質量のノルム %s｜L∞ %s｜エネルギーの変化 %s｜最大のセル（後ろの縁から）%s" % (
                    nm, nn, p, "・".join("%g" % s["t"] for s in r[nn]), "・".join("%.3e" % s["mass"] for s in r[nn]), "・".join("%.3e" % s["linf"] for s in r[nn]),
                    "・".join("%+.0e" % s["dE"] for s in r[nn]), "・".join("%+.1f" % s["pos"] for s in r[nn])), flush=True)
                deg = deg or (nm == "S6" and min(min(s["mass"], s["linf"]) for s in r[nn]) < 1e-7)
            for it in range(len(TS)):
                for a, b in ((128, 256), (256, 512)):
                    H.append(_sl(r[a][it]["linf"], r[b][it]["linf"])); HM.append(_sl(r[a][it]["mass"], r[b][it]["mass"]))
            for nn in (256, 512):
                for i in (1, 2):
                    TI.append(_sl(r[nn][i + 1]["linf"], r[nn][i]["linf"])); TM.append(_sl(r[nn][i + 1]["mass"], r[nn][i]["mass"]))
        val[nm] = {"H": H, "HM": HM, "TI": TI, "TM": TM}
        print("  %s のまとめ｜L∞ の格子の次数（24 個）最小 %.2f・中央値 %.2f・最大 %.2f｜質量のノルム 最小 %.2f・中央値 %.2f・最大 %.2f｜時刻の指数（12 個）：L∞ 最小 %.2f・中央値 %.2f・最大 %.2f、質量のノルム 最小 %.2f・中央値 %.2f・最大 %.2f" % (
            nm, min(H), float(np.median(H)), max(H), min(HM), float(np.median(HM)), max(HM), min(TI), float(np.median(TI)), max(TI), min(TM), float(np.median(TM)), max(TM)), flush=True)
    md = lambda nm, k: float(np.median(val[nm][k]))
    h1 = (not deg) and md("S6", "H") >= 1.80
    h2 = (not deg) and md("S6", "H") - md("N6", "H") >= 0.15
    h3 = (not deg) and md("S6", "TI") <= 0.25 and md("S6", "TM") <= 0.20
    h4 = (not deg) and md("S6", "HM") >= 2.25
    print("P1：S6 の L∞ の格子の次数の中央値 %.2f（線 1.80 以上）%s  %s" % (md("S6", "H"), "（退化）" if deg else "", "当たり" if h1 else "外れ"))
    print("P2：S6 − N6 の中央値の差 %.2f（線 0.15 以上。N6 の中央値 %.2f）  %s" % (md("S6", "H") - md("N6", "H"), md("N6", "H"), "当たり" if h2 else "外れ"))
    print("P3：S6 の時刻の指数の中央値：L∞ %.2f（線 0.25 以下）・質量のノルム %.2f（線 0.20 以下）  %s" % (md("S6", "TI"), md("S6", "TM"), "当たり" if h3 else "外れ"))
    print("P4：S6 の質量のノルムの格子の次数の中央値 %.2f（線 2.25 以上）  %s" % (md("S6", "HM"), "当たり" if h4 else "外れ"))
    word = "成立" if (h1 and h2 and h3) else ("不成立" if (md("S6", "H") <= 1.70 or md("S6", "TM") >= 0.30) else "判断できない")
    print("できあがりの語（D の実装だけ）：%s" % word)
    return {keys[0]: bool(h1), keys[1]: bool(h2), keys[2]: bool(h3), keys[3]: bool(h4)}


def measure_model():
    """測るだけ（式に入れただけ）：模型の式の、3 つの構成の次数と時刻の指数。"""
    md = _model_summary()
    for nm in ("S6", "N6", "R4"):
        print("%s｜L∞ の格子の次数 %s｜L2 %s｜時刻の指数 L∞ %s｜L2 %s" % (nm, "・".join("%.2f" % x for x in md[nm]["h∞"]), "・".join("%.2f" % x for x in md[nm]["h2"]),
                                                             "・".join("%.2f" % x for x in md[nm]["t∞"]), "・".join("%.2f" % x for x in md[nm]["t2"])))


if __name__ == "__main__":
    entry12(tools, main, {"model": measure_model}, PRED, TOOLS, __file__)
