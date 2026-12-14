"""#482 順 187 の足し（B の #482 7682970566 の「D」：形 P2 の模型の確かめに 1 点 足す）：空間の次数（密度比 1・1e3、β = ½）を、**写しを 2 通り**で読む。
`design/482_187_p2_ring.md` の 187.5 節。門つき（`_template.entry12`）。1 回だけ。
**方式（同一性）**：`482_187_p2_ring.py` の空間の模型（1 次元の環・密度の帯の並進・2 点の平均〔歪対称〕・拘束なし・時間は厳密〔Radau〕）を、そのまま使う。**CCD ではない・CCD から導いた作用素でもない。試作の結果ではない。**
写し（厳密な解 `u(x, t)` を、制御体積の値へ写す規則。始めの値と、比べる値の両方に、同じ写しを使う）：
  質量の重みつき（運動量を保つ写し）：`ū_i = ∫_セル ρ u dx ÷ ∫_セル ρ dx`（`482_187_p2_ring.py` の `space` が使う物。制御体積の運動量が厳密）。
  単純な平均：`ũ_i = ∫_セル u dx ÷ Δ`（密度を見ない。切られていないセルでは、上と同じ値）。
  違うのは、切られたセルだけ（差は `Δ u_x` の程度：質量の重心と、セルの中心のずれ）。数値の解は、同じ半離散の系（速度の自由度 ＝ 制御体積の運動量 ÷ 質量）で、始めの値と、比べる相手だけが替わる。
**この台本は、`482_187_p2_ring.py` の読む行・測るだけの行の結果を見る前に、書いて push した**（B の足しを受けたのは、読む行を後ろで流している間。その出力は、まだ開いていない）。
**見込み・読み方・打ち切り（流す前に固定。見込みの量は、試しで計算していない）**
  見積もり：数値の解の、切られたセルの値は、運動量 ÷ 質量（重い部分の値が効く）。単純な平均と比べると、切られたセルに、写しの違い `Δ u_x` の程度（重心のずれ × 勾配）が、そのまま誤差として乗る：
       **縁の近くの L∞ は、1 次**（質量の重みつきの読みの次数が何であっても）。誤差の大きさは、質量の重みつきの読みと同じか、大きい。
  P1：密度比 1e3・位相 0.5・N = 64 → 128：単純な平均の読みの、縁から 1/16 の内の L∞ の次数が 1.5 以下、かつ、N = 128 の誤差が、質量の重みつきの読みの 0.8 倍以上。
  読み方（測るだけの行 `space2`。B の求め）：密度比 1e3 で、3 つのノルム × 3 つの位相について、細かい対（64 → 128）の次数の、2 つの読みの差と、N = 128 の誤差の比（単純 ÷ 重みつき）を並べる。
       **「違いが出る」**＝ どれかのノルム・位相で、次数の差が 0.3 以上、または、誤差の比が [0.5, 2] の外。その時は、大きさ（次数と、誤差の比）を書く。
       **「違いが出ない」**＝ そうでない時。その時は、密度の跳びで 2 次を割る出所の見込みを 1 行（調べは足さない）。
       密度比 1 では、2 つの読みは同じ値（道具の行 X3）。
  打ち切り：1 回。道具の行が外れたら、流さない。
道具の行（`--tools`）
  (X1) 単純な平均の式：数値の積分（1 セルを 4000 点）との差 ≤ 1e-6（N = 16・時刻 3 つ）。
  (X2 参照) 単純な平均で始めた流しの、Radau の許容 1e-10 と 1e-12 の差 ≤ 1e-8（N = 64・128、密度比 1e3、位相 0.5）。
  (X3) 答えの分かっている行：密度比 1 では、2 つの写しは同じ値（差 ≤ 1e-13）で、流しの結果も同じ（≤ 1e-12）。N = 64 → 128 の全体の L∞ の次数は 1.8 以上（位相の速さの誤差：2 次）。
  (S1 感度) 写しの違いが、読む量に入る大きさである事：密度比 1e3・N = 16・位相 0.5 の、切られたセルでの 2 つの写しの差の最大が 1e-3 以上（見積もり：`Δ u_x / 2` の程度 ＝ 2π/32 × ½ ≈ 0.1）。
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


M187 = _load("m187_187b", "482_187_p2_ring.py")
RingX, NS, PHIS = M187.RingX, M187.NS, M187.PHIS


def plain_avg(R, t):
    """単純な平均 `∫_セル u dx`（セルの長さ 1）。"""
    i = np.arange(R.n, dtype=float)
    return R._isin(i, i + 1.0, t)


def space_run2(Nc, ratio, phi, kind, rtol=1e-10):
    """kind："mass"（質量の重みつき）・"plain"（単純な平均）。始めの値と、比べる値に、同じ写し。"""
    R = RingX(Nc, ratio, phi)
    rest = (lambda t: R.uavg(t)) if kind == "mass" else (lambda t: plain_avg(R, t))
    T = Nc / 8.0
    g = np.sqrt(R.mass(0.0)) * rest(0.0)
    k = [0.0] + R.events(0.0, T) + [T]
    for ta, tb in zip(k[:-1], k[1:]):
        F = R.flux(0.5 * (ta + tb))
        g = solve_ivp(lambda t, y: R.A(t, F) @ y, (ta, tb), g, method="Radau", rtol=rtol, atol=1e-3 * rtol, jac=lambda t, y: R.A(t, F)).y[:, -1]
    m = R.mass(T)
    u, ue = g / np.sqrt(m), rest(T)
    nr = R.near(T)
    return {"linf": float(np.abs(u - ue).max()), "near": float(np.abs(u - ue)[nr].max()), "mass": float(np.linalg.norm(np.sqrt(m) * (u - ue)) / np.linalg.norm(np.sqrt(m) * ue)), "g": g}


def _job(arg):
    r = space_run2(*arg)
    return arg, {k: r[k] for k in ("linf", "near", "mass")}


def _slope(a, b):
    return math.log(a / b) / math.log(2.0)


TOOLS = {
    "X1": {"長さ": "該当しない：式と数値の積分（N = 16、時刻 3 つ）"},
    "X2 参照": {"長さ": "N = 64・128、密度比 1e3、位相 0.5、長さ 1/8、単純な平均で始めた流し"},
    "X3": {"長さ": "N = 64・128、密度比 1、位相 0.5、長さ 1/8"},
    "S1 感度": {"長さ": "該当しない：写しの値の比べ（N = 16、密度比 1e3、位相 0.5、時刻 0）"},
}

TY = "1 次元の環・密度の帯の並進・2 点の平均（歪対称）の輸送・拘束なし・時間は厳密。厳密な解の写しを、単純な平均に替えた読み"

PRED = {
    "P1（見積もり：切られたセルで、写しの違い Δ u_x の程度が、そのまま誤差に乗る）単純な平均の読みでは、縁の近くの L∞ は 1.5 次以下・誤差は質量の重みつきの読みの 0.8 倍以上": {
        "線": "密度比 1e3・位相 0.5・N = 64 → 128：単純な平均の読みの、縁から 1/16 の内の L∞ の次数 ≤ 1.5、かつ、N = 128 の誤差 ÷（質量の重みつきの読みの誤差）≥ 0.8",
        "見積もり": "数値の解の切られたセルの値は、運動量 ÷ 質量（質量の重心の値）。単純な平均（セルの中心の値）との差 `Δ u_x ×`（重心のずれ ÷ Δ：最大 ½）は、格子の 1 次",
        "感度": "S1 感度",
        "時刻": "長さ 1/8 だけ進んだ時刻（縁の位相は、始めと同じ。位相 0.2・0.8 は `space2` で並べる）",
        "退化": "質量の重みつきの読みの誤差が 0 なら、比は読まない（次数だけで読む）",
        "床": 1000.0,                                                       # 読む量（1 次なら N = 128 で 1e-2 の程度）÷ 時間の積分の限り 1e-8 の、ごく一部
        "型": [TY],
        "固定": {"領域": "長さ 1・周期", "帯": "後ろの縁 1/8 + φ/N・幅 5/16 + 1/(2N)", "運ばれる量": "sin 2π(x − t)", "時間": "厳密（Radau・許容 1e-10）", "面の値": "2 点の平均（β = ½）"},
        "軸": {"密度比": [1e3], "格子": [64, 128]},
        "最小": {TY: "該当しない：B の条件で、見込みの量を、固定の前に試しで計算しない。見積もりは、写しの定義の違い（重心のずれ）だけ"},
        "参照": {"道具": "X2 参照", "範囲": {"密度比": [1e3], "格子": [64, 128]}},
        "切り方": "無い：全てのセル（縁の近くの L∞ は、読む範囲の定義）",
    },
}


def tools():
    import multiprocessing as mp
    ok = {}
    Rq = RingX(16, 1e3, 0.2)
    w1 = 0.0
    for t in (0.0, 0.37, 1.9):
        xs = (np.arange(16 * 4000) + 0.5) / 4000.0
        num = np.sin(Rq.k * (xs - t)).reshape(16, 4000).mean(axis=1)
        w1 = max(w1, float(np.abs(num - plain_avg(Rq, t)).max()))
    ok["X1"] = w1 <= 1e-6
    print("(X1) 単純な平均の式 − 数値の積分：%.1e（線 1e-6）  %s" % (w1, "当たり" if ok["X1"] else "外れ"), flush=True)
    jobs = [(n, 1e3, 0.5, "plain", tol) for n in (64, 128) for tol in (1e-10, 1e-12)] + [(n, 1.0, 0.5, kd, 1e-10) for n in (64, 128) for kd in ("mass", "plain")]
    with mp.get_context("fork").Pool(8) as pool:
        rs = pool.starmap(space_run2, jobs)
    d2 = max(float(np.linalg.norm(rs[2 * j]["g"] - rs[2 * j + 1]["g"]) / np.linalg.norm(rs[2 * j + 1]["g"])) for j in range(2))
    ok["X2 参照"] = d2 <= 1e-8
    print("(X2 参照) 単純な平均で始めた流し（N = 64・128、密度比 1e3）：Radau の許容 1e-10 と 1e-12 の差の最大 %.1e（線 1e-8）  %s" % (d2, "当たり" if ok["X2 参照"] else "外れ"), flush=True)
    R1 = RingX(64, 1.0, 0.5)
    d3a = float(np.abs(R1.uavg(0.3) - plain_avg(R1, 0.3)).max())
    d3b = max(float(np.abs(rs[4 + 2 * j]["g"] - rs[5 + 2 * j]["g"]).max()) for j in range(2))
    s3 = _slope(rs[5]["linf"], rs[7]["linf"])
    ok["X3"] = d3a <= 1e-13 and d3b <= 1e-12 and s3 >= 1.8
    print("(X3) 密度比 1：2 つの写しの差 %.1e、流しの結果の差 %.1e、全体の L∞ の次数（N = 64 → 128）%.2f（線 1.8 以上）  %s" % (d3a, d3b, s3, "当たり" if ok["X3"] else "外れ"), flush=True)
    Rs = RingX(16, 1e3, 0.5)
    ds = float(np.abs(Rs.uavg(0.0) - plain_avg(Rs, 0.0)).max())
    ok["S1 感度"] = ds >= 1e-3
    print("(S1 感度) 密度比 1e3・N = 16：2 つの写しの差の最大 %.3e（1e-3 以上）  %s" % (ds, "当たり" if ok["S1 感度"] else "外れ"), flush=True)
    return ok


def main():
    import multiprocessing as mp
    keys = list(PRED)
    jobs = [(n, 1e3, 0.5, kd) for n in (64, 128) for kd in ("mass", "plain")]
    with mp.get_context("fork").Pool(4) as pool:
        sp = dict(pool.imap_unordered(_job, jobs, chunksize=1))
    s = _slope(sp[(64, 1e3, 0.5, "plain")]["near"], sp[(128, 1e3, 0.5, "plain")]["near"])
    em = sp[(128, 1e3, 0.5, "mass")]["near"]
    rat = sp[(128, 1e3, 0.5, "plain")]["near"] / em if em > 0.0 else float("inf")
    h = s <= 1.5 and rat >= 0.8
    print("P1：密度比 1e3・位相 0.5：単純な平均の読みの、縁の近くの L∞ %.3e → %.3e（次数 %.2f：線 1.5 以下）。N = 128 の誤差 ÷ 質量の重みつきの読み（%.3e）＝ %.2f（線 0.8 以上）  %s" % (
        sp[(64, 1e3, 0.5, "plain")]["near"], sp[(128, 1e3, 0.5, "plain")]["near"], s, em, rat, "当たり" if h else "外れ"))
    return {keys[0]: bool(h)}


def measure_space2():
    """測るだけ（187.5 節）：密度比 1e3 の、2 つの写しでの誤差・次数（3 つのノルム × 3 つの位相 × N = 16〜128）と、違いが出るかの語。"""
    import multiprocessing as mp
    jobs = [(n, 1e3, p, kd) for p in PHIS for n in NS for kd in ("mass", "plain")]
    with mp.get_context("fork").Pool(8) as pool:
        sp = dict(pool.imap_unordered(_job, sorted(jobs, key=lambda x: -x[0]), chunksize=1))
    differs = []
    for key, lab in (("linf", "全体の L∞"), ("near", "縁から 1/16 の内の L∞"), ("mass", "質量のノルム")):
        for p in PHIS:
            row = {}
            for kd in ("mass", "plain"):
                e = [sp[(n, 1e3, p, kd)][key] for n in NS]
                row[kd] = (e, [_slope(a, b) for a, b in zip(e[:-1], e[1:])])
            ds = row["plain"][1][-1] - row["mass"][1][-1]
            rat = row["plain"][0][-1] / row["mass"][0][-1]
            if abs(ds) >= 0.3 or not (0.5 <= rat <= 2.0):
                differs.append("%s・位相 %.1f（次数 %.2f と %.2f、誤差の比 %.2f）" % (lab, p, row["mass"][1][-1], row["plain"][1][-1], rat))
            print("%s・位相 %.1f｜質量の重みつき：誤差 %s｜次数 %s｜単純な平均：誤差 %s｜次数 %s｜N = 128 の誤差の比（単純 ÷ 重みつき）%.2f" % (
                lab, p, "・".join("%.3e" % x for x in row["mass"][0]), "・".join("%.2f" % x for x in row["mass"][1]),
                "・".join("%.3e" % x for x in row["plain"][0]), "・".join("%.2f" % x for x in row["plain"][1]), rat), flush=True)
    print("できあがりの語：%s" % ("違いが出る：%s" % "｜".join(differs) if differs else "違いが出ない（どのノルム・位相でも、細かい対の次数の差 < 0.3・誤差の比が [0.5, 2] の内）"))


if __name__ == "__main__":
    entry12(tools, main, {"space2": measure_space2}, PRED, TOOLS, __file__)
