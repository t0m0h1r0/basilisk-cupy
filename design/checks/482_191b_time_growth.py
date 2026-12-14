"""#482 順 191 の数の確かめ 1 項目（B の #482 7686456760 の「起こす物」の 2：ユーザーの承認その 135 の 7）：溜まり方の法則の、**時刻への依り方**。
`design/482_191_linf_condition.md` の 191.10 節。門つき（`_template.entry12`）。1 回だけ（当たっても外れても、これで終わり：閉じ方・条件を替えて流し直さない）。
**方式（同一性）**：`482_190b_interface_order.py` の升目 (a)（配った質量〔2 次の B スプライン〕＋ 4 点の基 ＋ 補題 190-2 の閉じ方〔窓 ±2・`z = (y − ȳ)/‖y − ȳ‖²`〕）を、**そのまま**（行列は `482_190c_linf_fine.py` の `a_sparse`）。
  1 次元の環・密度の帯の並進・拘束なし・時間は厳密（Radau）。**CCD ではない・CCD から導いた作用素でもない。試作の結果ではない。採用の候補の設計ではない。**
  替えるのは、進める長さだけ：同じ流しの途中の時刻（1/8・1/4・1/2・1・2・4：環の長さ 1・速さ 1）で、誤差を読む。
確かめる法則（順 191 の 191.4 節：形式の導出）：解と縁が同じ速さで動くので、打ち切りの源は解から見て止まり、低い波数の成分が、基の分散でしか縁から離れない。
  最初に消えないモーメントの次数 m・基の次数 p で、L∞ ∼ `t^{1 − (m+1)/(p+1)}`、質量のノルム ∼ `t^{1 − (m+½)/(p+1)}`。**いまの族（定理 191-2：m = 2。4 点の基：p = 4）：L∞ は `t^{0.4}`、質量のノルムは `t^{0.5}`。**
  見分ける相手：溜まらない誤差（`t⁰`）／運び去られない誤差（`t¹`）／別のモーメントの次数（m = 1：0.6・0.7、m = 3：0.2・0.3）。
固定（流す前。B の 7686456760 の項目）：
  界面の位相 φ = 0.2・0.5・0.8／密度比 1e3／格子 N = 128・256（線）と 512（測るだけ：時刻 1 まで）／時刻 1/8・1/4・1/2・1・2・4／比べる相手 ＝ 厳密解 `sin 2π(x − t)` の、セルの中心の値／
  L∞ ＝ 全てのセルの `|u_i − 厳密|` の最大（重みなし）、質量のノルム ＝ `‖√μ(u − 厳密)‖ ÷ ‖√μ 厳密‖`（その時刻の配った質量 μ で）：順 190c と同じ定義。
**見込み・線・読み方（流す前に固定。この時刻の列の誤差は、試しで計算していない：流してよいのは道具の行だけ）**
  線の置き方の見積もり（式に入れただけ：道具の行 S1 が印字する）：一様な媒質・4 点の基・縁と一緒に動く m 次の多重極の点の源、の模型で、時刻の対（1/2 → 1）（1 → 2）（2 → 4）の局所の指数は、
       質量のノルム（L2）：m = 1 で 0.68〜0.69、**m = 2 で 0.47〜0.49**、m = 3 で 0.26〜0.27。L∞：m = 1 で 0.55〜0.70、**m = 2 で 0.34〜0.38**、m = 3 で 0.19〜0.21。
       線は、質量のノルムについて、m = 2 と隣（m = 1・3）の真ん中：**[0.37, 0.57]**。L∞ は、[0.25, 0.55]（模型は 0.34〜0.38。重い側と軽い側の結び・溜まらない成分の床が入るので、広めに）。
  P1：N = 128・256、位相 3 つ、時刻の対（1/2 → 1）（1 → 2）（2 → 4）の、質量のノルムの時刻の指数が、18 個とも [0.37, 0.57]。
  P2：同じ 18 個の、L∞ の時刻の指数が、18 個とも [0.25, 0.55]。
  読み方（B の文の 3 つの語）：
    **成立** ＝ P1・P2 とも当たり。
    **不成立** ＝ 質量のノルムの 18 個の指数の中央値が、0.30 以下（溜まらない・m = 3 の側）か、0.62 以上（m = 1・運び去られない側）。
    **判断できない** ＝ ほか（中央値は m = 2 の側だが、線の外の物が在る時）。
  心配（見積もりに入れていない）：(1) 模型は一様な媒質：実際は、重い側と軽い側が縁で結ばれ、誤差の最大は軽い側に在る（191.1 節）。(2) 環を回って来る、溜まらない成分（`O(h²)`）。(3) 早い時刻（1/8・1/4）は、床と立ち上がりで、指数が別になり得る（線に入れていない：測るだけ）。
  測るだけ（読む行の印字に並べる）：全ての時刻の L∞・質量のノルム・最大の誤差のセルの位置（後ろの縁からの距離）、N = 512（時刻 1 まで）、同じ時刻での格子の次数（128 → 256、256 → 512）。
  打ち切り：1 回。道具の行が外れたら、流さない。外れ・判断できないでも、取り直さない。
〔記録：最初の版（commit 4ffbd20）は、道具の行が終わらなかった（85 分で、PID を名指して止めた）：帯の位置を、環の長さで折り返していなかった（順 190b・190c は長さ 1/8 だけで、出なかった）。
  時刻が進むと、帯が、質量を数える範囲（周期のずらし 3 つ）から外れ、解が桁あふれした。**台本の側の誤り**。読み・線・見込みは、変えていない。直し：区間ごとに、帯の位置を環の長さで折り返す・発散したら止める・道具の行 T0 を足す。
  その版で、読む行・測るだけの行は、流していない（道具の行の出力も、警告だけで、数は出ていない）。〕
道具の行（`--tools`）
  (T0) 帯の折り返し：升目 (a) の質量の総和が、時刻 1/8〜4 の全ての時刻で、始めと同じ（相対 1e-10）。時刻 t と、t ＋ 1 周期の行列が一致（N = 64、時刻 3 つ：最大の成分に対して 1e-10）。
  (T1) 答えの分かっている行（B の文：密度比 1 で、基の分散だけの時刻への依り方）：密度比 1・N = 128・位相 0.5 の L∞ は、位相の速さの誤差だけ：
       `δ(t) = N t [θ − (8 sin θ − sin 2θ)/6]`（θ = 2π/N）に対して、`L∞ ÷ 2 sin(δ/2)` が [0.99, 1.001]（時刻 1/8〜4 の 6 つ）、時刻の指数は 1.00 ± 0.01。
  (T2 参照) 時間の積分：N = 128・256、密度比 1e3、位相 0.5、時刻 4 まで：Radau の許容 1e-10 と 1e-12 の、各時刻の値の差の最大 ≤ 1e-7（読む量 1e-4 以上の、1e-3 倍）。
  (T3) 順 190c の記録の再現：時刻 1/8 の値（位相 0.5）：N = 128 で質量のノルム 2.670e-04・L∞ 1.942e-02、N = 256 で 6.002e-05・6.527e-03（相対 1e-3）。
  (S1 感度) 読みが、別の次数を見分ける事（式に入れただけ）：上の模型の、質量のノルムの指数が、m = 2 では 3 つの対とも線の内、m = 1・3 では 3 つの対とも線の外（N = 128・256）。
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


M190C = _load("m190c_191b", "482_190c_linf_fine.py")
Sch, PHIS, a_sparse = M190C.Sch, M190C.PHIS, M190C.a_sparse
TS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)                                      # 環の長さ 1・速さ 1 の時刻
PAIRS = ((2, 3), (3, 4), (4, 5))                                            # （1/2 → 1）（1 → 2）（2 → 4）
LM, LI = (0.37, 0.57), (0.25, 0.55)


def run_t(n, phi, tmax=4.0, rtol=1e-10, ratio=1e3):
    """升目 (a) を、時刻 tmax まで。TS の各時刻での、L∞・質量のノルム・最大のセルの位置（後ろの縁からの距離：セル）。"""
    S = Sch(n, ratio, phi, "b2", 4)
    R = S.R
    targets = [t * n for t in TS if t <= tmax + 1e-12]                       # セルの幅 1 の時刻
    T = targets[-1]
    u = S.read(0.0)
    ks = sorted(set([0.0] + R.events(0.0, T) + targets + [float(n * j) for j in range(1, int(T // n) + 1)]))
    cache = {}

    def Aof(t):
        if cache.get("t") != t:
            cache["t"], cache["A"] = t, a_sparse(S, t)[0]
        return cache["A"]

    out = []
    xc = np.arange(n) + 0.5
    lo0, wb = R.lo0, R.wb
    for ta, tb in zip(ks[:-1], ks[1:]):
        S.tm = 0.5 * (ta + tb)
        base = n * math.floor(S.tm / n)                                      # 帯の位置を、環の長さで折り返す（区間の中では同じずらし）
        R.lohi = (lambda b: (lambda t: (lo0 + t - b, lo0 + t - b + wb)))(base)
        u = solve_ivp(lambda t, yv: Aof(t) @ yv, (ta, tb), u, method="Radau", rtol=rtol, atol=1e-3 * rtol, jac=lambda t, yv: Aof(t)).y[:, -1]
        if not np.isfinite(u).all() or float(np.abs(u).max()) > 1e6:
            raise RuntimeError("解が発散した（N = %d・位相 %.1f・時刻 %.4f）" % (n, phi, tb / n))
        if any(abs(tb - tg) < 1e-9 for tg in targets):
            tm_keep = S.tm
            S.tm = None
            mu = S.geom(tb)[0]
            ue = S.read(tb)
            S.tm = tm_keep
            e = u - ue
            i = int(np.argmax(np.abs(e)))
            lo = R.lohi(tb)[0]
            out.append({"t": tb / n, "msum": float(mu.sum()), "linf": float(np.abs(e).max()), "mass": float(np.linalg.norm(np.sqrt(mu) * e) / np.linalg.norm(np.sqrt(mu) * ue)),
                        "pos": float((xc[i] - lo + n / 2) % n - n / 2), "u": u.copy()})
    return out


def _job(arg):
    r = run_t(*arg)
    return arg, [{k: v for k, v in s.items() if k != "u"} for s in r]


def _job_u(arg):
    return run_t(*arg)


def _sl(a, b):
    return math.log(b / a) / math.log(2.0)


def model(N, m):
    """式に入れただけ：一様な媒質・4 点の基・縁と一緒に動く m 次の多重極の点の源。TS の各時刻の (L∞, L2)。"""
    th = 2 * np.pi * np.fft.fftfreq(8 * N)
    dw = N * ((8 * np.sin(th) - np.sin(2 * th)) / 6 - th)
    out = []
    for t in TS:
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.where(np.abs(dw) > 1e-14, (1 - np.exp(-1j * dw * t)) / (1j * dw), t)
        e = np.fft.ifft((1j * th) ** m * g)
        out.append((float(np.abs(e).max()), float(np.sqrt((np.abs(e) ** 2).sum()))))
    return out


TOOLS = {
    "T0": {"長さ": "N = 128・256、密度比 1e3、位相 0.5、時刻 4 まで（質量の総和）。行列の比べ：N = 64、時刻 3 つ"},
    "T1": {"長さ": "N = 128、密度比 1、位相 0.5、時刻 4 まで"},
    "T2 参照": {"長さ": "N = 128・256、密度比 1e3、位相 0.5、時刻 4 まで"},
    "T3": {"長さ": "N = 128・256、密度比 1e3、位相 0.5、時刻 1/8（T2 の流しの最初の時刻）"},
    "S1 感度": {"長さ": "該当しない：式に入れただけ（一様な媒質の模型。N = 128・256、時刻 4 まで）"},
}

TY = "1 次元の環・密度の帯の並進・拘束なし・時間は厳密。配った質量（B₂）＋ 4 点の基 ＋ 補題 190-2 の閉じ方（窓 ±2）：順 190b の升目 (a)。同じ流しの途中の時刻で読む"
_FIX = {"領域": "長さ 1・周期（セルの幅 1/N）", "帯": "後ろの縁 1/8 + φ/N・幅 5/16 + 1/(2N)", "運ばれる量": "sin 2π(x − t)", "時間": "厳密（Radau・許容 1e-10）", "窓": "縁の在るセル ±2", "z": "y − ȳ を、長さの 2 乗で割った物"}


def _pred(line, est):
    return {"線": line, "見積もり": est, "感度": "S1 感度", "時刻": "1/2・1・2・4（同じ流しの途中。縁の位相は、どの時刻も始めと同じ）",
            "退化": "誤差が 1e-6 より小さい時は、指数を読まない（外れと数える）：時間の積分の限り 1e-7 の 10 倍", "床": 1000.0,   # 読む量（1e-4 以上）÷ 時間の積分の限り 1e-7
            "型": [TY], "固定": _FIX, "軸": {"密度比": [1e3], "格子": [128, 256], "時刻": [0.5, 4.0]},
            "最小": {TY: "該当しない：B の条件（#482 7686456760）で、1 回・流す前に固定。この時刻の列の誤差は、固定の前に試しで計算しない。見積もりは、順 191 の式と、一様な媒質の模型の式だけ"},
            "参照": {"道具": "T2 参照", "範囲": {"密度比": [1e3], "格子": [128, 256], "時刻": [0.5, 4.0]}},
            "切り方": "無い：全てのセル"}


PRED = {
    "P1（見積もり：溜まり方の法則・m = 2・p = 4：模型の式で 0.47〜0.49）質量のノルムの、時刻の指数は 0.5 の近く": _pred(
        "密度比 1e3・N = 128・256・位相 3 つ・時刻の対（1/2 → 1）（1 → 2）（2 → 4）：質量のノルムの時刻の指数が、18 個とも [0.37, 0.57]",
        "`t^{1 − (m+½)/(p+1)}`：m = 2・p = 4 で 0.5。一様な媒質の模型の式で、この時刻・格子では 0.47〜0.49（m = 1：0.68、m = 3：0.26）。線は、隣との真ん中"),
    "P2（見積もり：同じ法則：模型の式で 0.34〜0.38）重みなしの L∞ の、時刻の指数は 0.4 の近く": _pred(
        "同じ 18 個：L∞ の時刻の指数が、18 個とも [0.25, 0.55]",
        "`t^{1 − (m+1)/(p+1)}`：m = 2・p = 4 で 0.4。模型の式で 0.34〜0.38（m = 1：0.55〜0.70、m = 3：0.19〜0.21）。重い側と軽い側の結び・床の分、線は広め"),
}


def tools():
    import multiprocessing as mp
    ok = {}
    jobs = [(128, 0.5, 4.0, 1e-10, 1.0)] + [(n, 0.5, 4.0, tol) for n in (128, 256) for tol in (1e-10, 1e-12)]
    with mp.get_context("fork").Pool(5) as pool:
        rs = dict(zip(jobs, pool.map(_job_u, jobs)))
    # (T0) 帯の折り返し
    w0 = 0.0
    for n in (128, 256):
        r = rs[(n, 0.5, 4.0, 1e-10)]
        w0 = max(w0, max(abs(s["msum"] / r[0]["msum"] - 1.0) for s in r))
    w0b = 0.0
    for t in (5.3, 20.7, 41.1):
        mats = []
        for tt in (t, t + 64.0):
            Sx = Sch(64, 1e3, 0.5, "b2", 4)
            b = 64 * math.floor(tt / 64)
            Sx.R.lohi = (lambda bb, lo0=Sx.R.lo0, wb=Sx.R.wb: (lambda q: (lo0 + q - bb, lo0 + q - bb + wb)))(b)
            mats.append(a_sparse(Sx, tt)[0].toarray())
        w0b = max(w0b, float(np.abs(mats[0] - mats[1]).max() / np.abs(mats[0]).max()))
    ok["T0"] = w0 <= 1e-10 and w0b <= 1e-10
    print("(T0) 帯の折り返し：質量の総和の、始めとの相対の差の最大（N = 128・256、時刻 1/8〜4）%.1e（線 1e-10）。時刻 t と t ＋ 1 周期の行列の差 %.1e（線 1e-10）  %s" % (w0, w0b, "当たり" if ok["T0"] else "外れ"), flush=True)
    # (T1) 密度比 1：位相の速さの誤差だけ
    N = 128; th = 2 * math.pi / N
    r1 = rs[jobs[0]]
    rat = [s["linf"] / (2 * math.sin(0.5 * N * s["t"] * (th - (8 * math.sin(th) - math.sin(2 * th)) / 6))) for s in r1]
    sl = [_sl(a["linf"], b["linf"]) for a, b in zip(r1[:-1], r1[1:])]
    ok["T1"] = all(0.99 <= x <= 1.001 for x in rat) and all(abs(x - 1.0) <= 0.01 for x in sl)
    print("(T1) 密度比 1・N = 128：L∞ ÷ 2 sin(δ/2)（時刻 6 つ）%s（線 [0.99, 1.001]）、時刻の指数 %s（線 1.00 ± 0.01）  %s" % (
        "・".join("%.4f" % x for x in rat), "・".join("%.3f" % x for x in sl), "当たり" if ok["T1"] else "外れ"), flush=True)
    # (T2 参照)
    d2 = 0.0
    for n in (128, 256):
        a, b = rs[(n, 0.5, 4.0, 1e-10)], rs[(n, 0.5, 4.0, 1e-12)]
        d2 = max(d2, max(float(np.abs(x["u"] - y["u"]).max()) for x, y in zip(a, b)))
    ok["T2 参照"] = d2 <= 1e-7
    print("(T2 参照) N = 128・256・時刻 4 まで：Radau の許容 1e-10 と 1e-12 の、各時刻の値の差の最大 %.1e（線 1e-7）  %s" % (d2, "当たり" if ok["T2 参照"] else "外れ"), flush=True)
    # (T3) 記録の再現（時刻 1/8）
    rec = {128: (2.670e-04, 1.942e-02), 256: (6.002e-05, 6.527e-03)}
    d3 = max(max(abs(rs[(n, 0.5, 4.0, 1e-10)][0]["mass"] / rec[n][0] - 1.0), abs(rs[(n, 0.5, 4.0, 1e-10)][0]["linf"] / rec[n][1] - 1.0)) for n in (128, 256))
    ok["T3"] = d3 <= 1e-3
    print("(T3) 順 190c の記録の再現（時刻 1/8・位相 0.5・N = 128・256）：相対の差の最大 %.1e（線 1e-3）  %s" % (d3, "当たり" if ok["T3"] else "外れ"), flush=True)
    # (S1 感度) 模型の式
    good = True
    for N in (128, 256):
        row = []
        for m in (1, 2, 3):
            md = model(N, m)
            e2 = [_sl(md[a][1], md[b][1]) for a, b in PAIRS]
            ei = [_sl(md[a][0], md[b][0]) for a, b in PAIRS]
            inside = [LM[0] <= x <= LM[1] for x in e2]
            good = good and (all(inside) if m == 2 else not any(inside))
            row.append("m = %d：質量のノルム %s・L∞ %s" % (m, "・".join("%.2f" % x for x in e2), "・".join("%.2f" % x for x in ei)))
        print("(S1 感度) 模型の式・N = %d・対（1/2 → 1）（1 → 2）（2 → 4）｜%s" % (N, "｜".join(row)), flush=True)
    ok["S1 感度"] = good
    print("     m = 2 は 3 つの対とも線 [%.2f, %.2f] の内、m = 1・3 は 3 つの対とも外：%s" % (LM[0], LM[1], "当たり" if good else "外れ"), flush=True)
    return ok


def main():
    import multiprocessing as mp
    keys = list(PRED)
    jobs = [(n, p, 4.0) for p in PHIS for n in (256, 128)] + [(512, p, 1.0) for p in PHIS]
    with mp.get_context("fork").Pool(9) as pool:
        res = dict(pool.imap_unordered(_job, jobs, chunksize=1))
    em, ei, deg = [], [], False
    for n in (128, 256, 512):
        for p in PHIS:
            r = res[(n, p, 4.0 if n < 512 else 1.0)]
            print("N = %d・位相 %.1f｜時刻 %s｜質量のノルム %s｜L∞ %s｜最大のセル（後ろの縁から）%s" % (
                n, p, "・".join("%g" % s["t"] for s in r), "・".join("%.3e" % s["mass"] for s in r), "・".join("%.3e" % s["linf"] for s in r), "・".join("%+.1f" % s["pos"] for s in r)), flush=True)
            print("    時刻の指数：質量のノルム %s｜L∞ %s" % ("・".join("%.2f" % _sl(a["mass"], b["mass"]) for a, b in zip(r[:-1], r[1:])), "・".join("%.2f" % _sl(a["linf"], b["linf"]) for a, b in zip(r[:-1], r[1:]))), flush=True)
            if n < 512:
                for a, b in PAIRS:
                    em.append(_sl(r[a]["mass"], r[b]["mass"])); ei.append(_sl(r[a]["linf"], r[b]["linf"]))
                    deg = deg or min(r[a]["linf"], r[b]["linf"], r[a]["mass"], r[b]["mass"]) < 1e-6
    for p in PHIS:                                                           # 同じ時刻での、格子の次数（測るだけ）
        a, b, c = res[(128, p, 4.0)], res[(256, p, 4.0)], res[(512, p, 1.0)]
        print("位相 %.1f・格子の次数（128 → 256、時刻 1/8〜4）：質量のノルム %s｜L∞ %s。（256 → 512、時刻 1/8〜1）：質量のノルム %s｜L∞ %s" % (
            p, "・".join("%.2f" % _sl(y["mass"], x["mass"]) for x, y in zip(a, b)), "・".join("%.2f" % _sl(y["linf"], x["linf"]) for x, y in zip(a, b)),
            "・".join("%.2f" % _sl(y["mass"], x["mass"]) for x, y in zip(b, c)), "・".join("%.2f" % _sl(y["linf"], x["linf"]) for x, y in zip(b, c))), flush=True)
    h1 = (not deg) and all(LM[0] <= x <= LM[1] for x in em)
    h2 = (not deg) and all(LI[0] <= x <= LI[1] for x in ei)
    med = float(np.median(em))
    print("P1：質量のノルムの時刻の指数（18 個）最小 %.2f・中央値 %.2f・最大 %.2f（線 [%.2f, %.2f]）%s  %s" % (min(em), med, max(em), LM[0], LM[1], "（退化）" if deg else "", "当たり" if h1 else "外れ"))
    print("P2：L∞ の時刻の指数（18 個）最小 %.2f・中央値 %.2f・最大 %.2f（線 [%.2f, %.2f]）  %s" % (min(ei), float(np.median(ei)), max(ei), LI[0], LI[1], "当たり" if h2 else "外れ"))
    word = "成立" if (h1 and h2) else ("不成立" if (med <= 0.30 or med >= 0.62) else "判断できない")
    print("できあがりの語：%s" % word)
    return {keys[0]: bool(h1), keys[1]: bool(h2)}


def measure_model():
    """測るだけ（式に入れただけ）：一様な媒質の模型の、時刻の指数（全ての対）。"""
    for N in (128, 256, 512):
        for m in (1, 2, 3):
            md = model(N, m)
            print("N = %d・m = %d｜L∞ の時刻の指数 %s｜質量のノルム（L2）%s" % (N, m, "・".join("%.2f" % _sl(a[0], b[0]) for a, b in zip(md[:-1], md[1:])), "・".join("%.2f" % _sl(a[1], b[1]) for a, b in zip(md[:-1], md[1:]))))


if __name__ == "__main__":
    entry12(tools, main, {"model": measure_model}, PRED, TOOLS, __file__)
