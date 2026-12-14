"""#482 順 190b の足し（B の #482 7685489304：(a) の重みなしの L∞ の、漸近の次数を読む 1 本。これで終わり）。
`design/482_190_interface_order_vs_norm.md` の 190.10 節。門つき（`_template.entry12`）。1 回だけ。
**方式（同一性）**：`482_190b_interface_order.py` の升目 (a)（配った質量〔2 次の B スプライン〕＋ 4 点の基 ＋ 補題 190-2 の閉じ方〔窓 ±2・`z = (y − ȳ)/‖y − ȳ‖²`〕）を、**そのまま**、格子を N = 256・512 へ延ばす。
  1 次元の環・密度の帯の並進・拘束なし・時間は厳密（Radau）。**CCD ではない・CCD から導いた作用素でもない。試作の結果ではない。採用の候補の設計ではない。**
  違うのは、計算の形だけ：同じ行列 `A(t) = M⁻¹(K − ½ diag μ′)` を、疎な行列で作って Radau に渡す（N = 512 の密な行列の分解を避ける）。同じ行列である事は、道具の行 Z1・Z2 で見る。
読む量（B の文のとおり。流す前に固定）：密度比 1e3・位相 0.2・0.5・0.8・進める長さ 1/8。自由度の読みは、セルの中心の値。
  全体の L∞（全てのセルの `|u_i(T) − sin 2π(x_i − T)|` の最大）と、縁から 1/16 の内の L∞ の、対（128, 256）（256, 512）の次数：2 つの量 × 2 対 × 位相 3 つ ＝ 12 個。
**見込み・読み方・打ち切り（流す前に固定。N = 256・512 の誤差は、試しで計算していない：流してよいのは道具の行だけ）**
  P1：12 個とも 1.8 以上（「この閉じ方は、L∞ でも 2 次」）。
       見積もり：窓の行は 1 次の場に厳密で、行の打ち切りは 2 次の項から。重みなしの誤差の最大は、窓の中の軽いセルに出る（閉じ方 X の、軽い行の大きい成分 × `Δ² u_xx` ÷ 軽い質量）：係数は密度比の程度だが、`Δ²` に比例。
       記録（順 190b：N ≤ 128）：全体の L∞ の次数は、（32, 64）（64, 128）で 2.08〜2.61。
       心配（見積もりに入れていない）：C の別の閉じ方（#482 7685457997）は、同じ範囲で 1.28〜1.75：N ≤ 128 は漸近でない。育つ成分（窓に居る 5 セル分の時間の、軽い行の硬い結び）が、細かい側で別の次数を出すかも知れない。
  読み方（B の 7685489304 の文）：12 個とも 1.8 以上 →「この閉じ方は、L∞ でも 2 次」／1.5 以下が過半（7 個以上）→「L∞ は 2 次に届かない（この閉じ方）」／ほか →「決まらない」。
  測るだけ（`table`）：N = 128・256・512 の、全体の L∞・縁の近くの L∞・質量のノルムの誤差と次数、エネルギーの変化、重みなしの速度の最大。
  打ち切り：1 回。道具の行が外れたら、流さない。見込みが外れても、取り直さない。
道具の行（`--tools`）
  (Z1) 疎な形の行列 ＝ 順 190b の密な行列：N = 32・64、位相 3 つ、時刻 4 つ（事象の時刻を避ける）で、成分の差の最大 ≤ 1e-12 ×（行列の最大の成分）。
  (Z2) 答えの分かっている行（順 190b の記録の再現）：疎な形で流した N = 64・128・位相 0.5 の、質量のノルムの誤差と全体の L∞ が、記録（1.414e-03・2.670e-04、1.189e-01・1.942e-02）と 4 桁で合う（相対 1e-3）。
       N = 64 の終わりの値は、順 190b の台本の `run`（密な形）との差 ≤ 1e-7。
  (Z3 参照) 時間の積分：N = 128・256・512、位相 0.5 で、Radau の許容 1e-10 と 1e-12 の、終わりの値の差の最大 ≤ 1e-7（読む量の見積もり 1e-3 以上の、1e-4 倍）。
  (S1 感度) 読みが、2 次でない形を見分ける事：順 187 の形（厳密な重なりの質量・2 点・閉じ方なし）の、N = 64 → 128・位相 0.5 の、縁の近くの L∞ の次数が 1.5 以下（記録：0.49）。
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


M190 = _load("m190b_190c", "482_190b_interface_order.py")
Sch, PHIS, HW = M190.Sch, M190.PHIS, M190.HW
NF = (128, 256, 512)


def a_sparse(S, t):
    """順 190b の `Sch.A(t)` と同じ行列（升目 (a)：b2・4 点・閉じ方つき・z = "e"）を、疎な形で。"""
    n = S.n
    S._t = t
    mu, mud, d, dd, F = g = S.geom(t)
    f = np.arange(n); L, Rr = f, (f + 1) % n
    rows, cols, vals = [], [], []
    for c, w in zip((L, Rr, (L - 1) % n, (Rr + 1) % n), (7.0 / 12.0, 7.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0)):
        rows += [Rr, L]; cols += [c, c]; vals += [F * w, -F * w]
    rows.append(f); cols.append(f); vals.append(-0.5 * mud)
    K0 = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    lo, hi = S.R.lohi(t)
    br, bc, bv = [], [], []
    for edge in (hi, lo):
        W, xw, E, xe = S.window(edge)
        y = xw + d[W] - edge
        ulin = np.zeros(n); ulin[E] = xe + d[E] - edge
        K0W = K0[W]
        target = 0.5 * mud[W] * y + mu[W] * (dd[W] - 1.0)
        rho2 = target - K0W @ ulin
        KWW = K0W[:, W].toarray()
        NW = 0.5 * (KWW + KWW.T)
        q = NW @ y + rho2
        gam = float(y @ q)
        yc = y - y.mean(); z = yc / (yc @ yc)
        r = q - gam * z
        X = gam * np.outer(z, z) + np.outer(r, z) - np.outer(z, r) - NW
        br.append(np.repeat(W, W.size)); bc.append(np.tile(W, W.size)); bv.append(X.ravel())
    K = K0 + sp.csr_matrix((np.concatenate(bv), (np.concatenate(br), np.concatenate(bc))), shape=(n, n))
    A = sp.diags(1.0 / mu) @ (K - sp.diags(0.5 * mud))
    return A.tocsc(), g


def run_s(n, phi, rtol=1e-10, ratio=1e3):
    S = Sch(n, ratio, phi, "b2", 4)
    R = S.R
    T = n / 8.0
    u = S.read(0.0)
    mu0 = S.geom(0.0)[0]
    E0, umax0 = 0.5 * float(mu0 @ (u * u)), float(np.abs(u).max())
    ks = [0.0] + R.events(0.0, T) + [T]
    umax = umax0
    cache = {}

    def Aof(t):
        if cache.get("t") != t:
            cache["t"], cache["A"] = t, a_sparse(S, t)[0]
        return cache["A"]

    for ta, tb in zip(ks[:-1], ks[1:]):
        S.tm = 0.5 * (ta + tb)
        u = solve_ivp(lambda t, yv: Aof(t) @ yv, (ta, tb), u, method="Radau", rtol=rtol, atol=1e-3 * rtol, jac=lambda t, yv: Aof(t)).y[:, -1]
        umax = max(umax, float(np.abs(u).max()))
    S.tm = None
    mu = S.geom(T)[0]
    ue = S.read(T)
    nr = R.near(T)
    return {"linf": float(np.abs(u - ue).max()), "near": float(np.abs(u - ue)[nr].max()),
            "mass": float(np.linalg.norm(np.sqrt(mu) * (u - ue)) / np.linalg.norm(np.sqrt(mu) * ue)),
            "dE": (0.5 * float(mu @ (u * u)) - E0) / E0, "umax": umax / umax0, "u": u}


def _job(arg):
    r = run_s(*arg)
    return arg, {k: v for k, v in r.items() if k != "u"}


def _job_u(arg):
    return run_s(*arg)["u"]


def _slope(a, b):
    return math.log(a / b) / math.log(2.0)


def _all():
    import multiprocessing as mp
    jobs = [(n, p) for p in PHIS for n in NF]
    with mp.get_context("fork").Pool(6) as pool:
        return dict(pool.imap_unordered(_job, sorted(jobs, key=lambda x: -x[0]), chunksize=1))


TOOLS = {
    "Z1": {"長さ": "該当しない：行列の比べ（N = 32・64、位相 3 つ、時刻 4 つ）"},
    "Z2": {"長さ": "N = 64・128、密度比 1e3、位相 0.5、長さ 1/8"},
    "Z3 参照": {"長さ": "N = 128・256・512、密度比 1e3、位相 0.5、長さ 1/8"},
    "S1 感度": {"長さ": "N = 64・128、密度比 1e3、位相 0.5、長さ 1/8（順 187 の形）"},
}

TY = "1 次元の環・密度の帯の並進・拘束なし・時間は厳密。配った質量（B₂）＋ 4 点の基 ＋ 補題 190-2 の閉じ方（窓 ±2）：順 190b の升目 (a)"

PRED = {
    "P1（見積もり：行の打ち切りは 2 次の項から。軽いセルの誤差の係数は密度比の程度だが、Δ² に比例）(a) の重みなしの L∞ は、細かい側（N = 128 → 256 → 512）でも 2 次": {
        "線": "密度比 1e3・位相 0.2・0.5・0.8：全体の L∞ と、縁から 1/16 の内の L∞ の、対（128, 256）（256, 512）の次数が、12 個とも 1.8 以上",
        "見積もり": "窓の行は 1 次の場に厳密：行の打ち切りは `Δ² u_xx ×`（X の成分）。軽い行では、重い側の大きさの成分 ÷ 軽い質量：係数は密度比の程度、次数は 2。記録（N ≤ 128）：2.08〜2.61",
        "感度": "S1 感度",
        "時刻": "長さ 1/8 だけ進んだ時刻（縁の位相は、始めと同じ）",
        "退化": "誤差が 1e-5 より小さい時は、次数を読まない（外れと数える）：時間の積分の限り 1e-7 の 100 倍",
        "床": 1000.0,                                                       # 読む量（2 次なら N = 512 で 1e-3 の程度）÷ 時間の積分の限り 1e-7 の、1/10
        "型": [TY],
        "固定": {"領域": "長さ 1・周期（セルの幅 1/N）", "帯": "後ろの縁 1/8 + φ/N・幅 5/16 + 1/(2N)", "運ばれる量": "sin 2π(x − t)", "時間": "厳密（Radau・許容 1e-10）", "窓": "縁の在るセル ±2", "z": "y − ȳ を、長さの 2 乗で割った物"},
        "軸": {"密度比": [1e3], "格子": [128, 256, 512]},
        "最小": {TY: "該当しない：B の条件（#482 7685489304）で、1 回・流す前に固定。N = 256・512 の誤差は、固定の前に試しで計算しない"},
        "参照": {"道具": "Z3 参照", "範囲": {"密度比": [1e3], "格子": [128, 256, 512]}},
        "切り方": "無い：全てのセル（縁の近くの L∞ は、読む範囲の定義）",
    },
}


def tools():
    import multiprocessing as mp
    ok = {}
    d1 = 0.0
    for n in (32, 64):
        for phi in PHIS:
            for t in (0.13, 0.57, 1.37, 2.71):
                S = Sch(n, 1e3, phi, "b2", 4)
                Ad = S.A(t)
                As = a_sparse(Sch(n, 1e3, phi, "b2", 4), t)[0].toarray()
                d1 = max(d1, float(np.abs(Ad - As).max() / np.abs(Ad).max()))
    ok["Z1"] = d1 <= 1e-12
    print("(Z1) 疎な形の行列 − 順 190b の密な行列（N = 32・64、位相 3 つ、時刻 4 つ）：差の最大 ÷ 最大の成分 %.1e（線 1e-12）  %s" % (d1, "当たり" if ok["Z1"] else "外れ"), flush=True)
    jobs = [(64, 0.5), (128, 0.5)] + [(n, 0.5, tol) for n in NF for tol in (1e-10, 1e-12)]
    with mp.get_context("fork").Pool(8) as pool:
        rs = pool.map(_run_full, sorted(jobs, key=lambda x: -x[0]))
    res = {j: r for j, r in zip(sorted(jobs, key=lambda x: -x[0]), rs)}
    rec = {64: (1.414e-03, 1.189e-01), 128: (2.670e-04, 1.942e-02)}
    d2 = max(max(abs(res[(n, 0.5)]["mass"] / rec[n][0] - 1.0), abs(res[(n, 0.5)]["linf"] / rec[n][1] - 1.0)) for n in (64, 128))
    ud = M190.run(64, 1e3, 0.5, "b2", 4)["u"]
    d2b = float(np.abs(res[(64, 0.5)]["u"] - ud).max())
    ok["Z2"] = d2 <= 1e-3 and d2b <= 1e-7
    print("(Z2) 順 190b の記録の再現（N = 64・128、位相 0.5）：質量のノルム %.3e・%.3e、全体の L∞ %.3e・%.3e（記録との相対の差の最大 %.1e：線 1e-3）。N = 64 の終わりの値 − 密な形 %.1e（線 1e-7）  %s" % (
        res[(64, 0.5)]["mass"], res[(128, 0.5)]["mass"], res[(64, 0.5)]["linf"], res[(128, 0.5)]["linf"], d2, d2b, "当たり" if ok["Z2"] else "外れ"), flush=True)
    d3 = max(float(np.abs(res[(n, 0.5, 1e-10)]["u"] - res[(n, 0.5, 1e-12)]["u"]).max()) for n in NF)
    ok["Z3 参照"] = d3 <= 1e-7
    print("(Z3 参照) N = 128・256・512・位相 0.5：Radau の許容 1e-10 と 1e-12 の、終わりの値の差の最大 %.1e（線 1e-7）  %s" % (d3, "当たり" if ok["Z3 参照"] else "外れ"), flush=True)
    e = [M190.run(n, 1e3, 0.5, "exact", 2, clo=False)["near"] for n in (64, 128)]
    s1 = _slope(e[0], e[1])
    ok["S1 感度"] = s1 <= 1.5
    print("(S1 感度) 順 187 の形（厳密な重なり・2 点・閉じ方なし）の、縁の近くの L∞ の次数（N = 64 → 128）%.2f（線 1.5 以下。記録 0.49）  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"), flush=True)
    return ok


def _run_full(arg):
    return run_s(*arg)


def main():
    keys = list(PRED)
    res = _all()
    sl, deg = [], False
    for key, lab in (("linf", "全体の L∞"), ("near", "縁から 1/16 の内の L∞")):
        for p in PHIS:
            e = [res[(n, p)][key] for n in NF]
            deg = deg or min(e) < 1e-5
            s = [_slope(e[0], e[1]), _slope(e[1], e[2])]
            sl += s
            print("  %s・位相 %.1f：%s｜次数 %s" % (lab, p, "・".join("%.3e" % x for x in e), "・".join("%.2f" % x for x in s)))
    h = min(sl) >= 1.8 and not deg
    nlow = sum(1 for x in sl if x <= 1.5)
    word = "この閉じ方は、L∞ でも 2 次" if h else ("L∞ は 2 次に届かない（この閉じ方）" if nlow >= 7 else "決まらない")
    print("P1：12 個の次数の最小 %.2f・最大 %.2f、1.5 以下の個数 %d（線：12 個とも 1.8 以上）%s  %s" % (min(sl), max(sl), nlow, "（退化）" if deg else "", "当たり" if h else "外れ"))
    print("できあがりの語：%s" % word)
    return {keys[0]: bool(h)}


def measure_table():
    """測るだけ：N = 128・256・512 の、3 つのノルムの誤差と次数・エネルギーの変化・重みなしの速度の最大。"""
    res = _all()
    for p in PHIS:
        rr = [res[(n, p)] for n in NF]
        for key, lab in (("mass", "質量のノルム"), ("near", "縁から 1/16 の内の L∞"), ("linf", "全体の L∞")):
            e = [r[key] for r in rr]
            print("位相 %.1f・%s｜%s｜次数 %s" % (p, lab, "・".join("%.3e" % x for x in e), "・".join("%.2f" % _slope(a, b) for a, b in zip(e[:-1], e[1:]))), flush=True)
        print("    エネルギーの変化（相対）%s｜重みなしの速度の最大（始めに対する比）%s" % ("・".join("%+.1e" % r["dE"] for r in rr), "・".join("%.4f" % r["umax"] for r in rr)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"table": measure_table}, PRED, TOOLS, __file__)
