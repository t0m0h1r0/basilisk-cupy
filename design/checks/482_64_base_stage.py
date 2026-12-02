"""#482 順 64：P1c の土台の段（半ステップの後退オイラー）を、2 次の段に替えた形（候補 2 つ、確かめは各 1 回）と、替えた後の段ごとの切り分け（測るだけ）。
門つき（`_template.entry3`）。模型は順 63 の `L63`。**D の小さい模型で、試作ではない。未監修。**

候補（土台 ũ_b だけを替える。予測の圧力 p_P と、圧力の差の相手 p_b は、元と同じ後退オイラーの半ステップの対のまま：P1c の「運ぶ土台に、輸送が要求する圧力を入れる」形は変えない）
  BE ：元（ũ_b = 後退オイラーの半ステップ）。連成の解き 4 回／ステップ（予測 1・土台 1・補正 2）。
  S1 ：ũ_b = 補正と同じ 2 段の形（L 安定）の半ステップ。解き 6 回（+2）。
  S2 ：ũ_b = 陰的な中点の形の半ステップ（ũ_b = 2 U_{1/4} − uⁿ、U_{1/4} = 後退オイラーの 1/4 ステップ）。解き 5 回（+1）。かたい成分を減衰させない（安定関数が −1 に向かう）。
読む量：逐次の差 d_k（領域ごとの 2 乗平均）と比。刻み τ_k = T/(148·2^k)、k = 0〜6、t = T/4、N = 64、密度比 1000。位置 a = 0（面の上）・a*・0.642（面からずれた例）。
  「実用の刻み」= 法線の向きのクーラン数 0.01 以上 = k ≤ 4（N = 64 で 0.193/2^k）。「届く」= R_1・R_2（k = 1〜4 の本だけで作る比）が、位置 3 通りの全てで 3.8 以上。

2 段の実行
  1 段目 `--tools`
    (T1) 符号の一致：土台 BE の `L64` が、順 63 の `L63`（行 0）と丸めまで同じ。
    (T2) 保存・一様な流れ（土台 S1・S2、輸送 F・MA）：1 ステップで、一様な場を変えない（1e-10）、発散 1e-9 以下、運動量の変化が元の形（BE）と同じ大きさ（差 1e-12 以下）。
    (T3) 1 ステップのノルム（質量のノルム、発散 0 の上。N = 32、τ = T/148、輸送 KA1）：密度比 10・1000 で、BE・S1・S2 の値を出し、BE が 1 + 1e-6 以下（順 53 の記録 1.000000 の再現）。S1・S2 の値は記録。
    (S1 感度) 単相の読み：密度比 1 で、輸送を試作の形（KA1）に替えると、逐次の差の比が 3 以下（Δt の 1 次が見える。理想の輸送では 4.00）。
       〔1 回目は「形を P1b に替えると比が 3 以下」と置いて外れた：この模型の単相は、運ぶ流れが一様な並進で、P1b の欠け（運ぶ項の圧力の勾配）が恒等的に 0。P1b も 4.00。
        → **この模型では「P1b の欠けが戻らない事」は読めない**（E3 の線〔比 [3.8, 4.2]〕は変えない。線の括弧の中の「P1b の欠けが戻らない」は、読めない物として取り下げる）。記録だけ、P1b の比を出す。〕
    (S2 感度) 差の大きさの読み：補正の係数を「始め」に替える（順 63 の行 1。差が 2 桁大きくなると分かっている）と、d_0 が 10 倍以上になる（N = 32）。
    (T5) 通し。
  1 段目の実行の記録
    1 回目（コミット 32a654f。読む行は流していない）：T1 0.0e+00・T2 4.3e-13・T3（BE・S1・S2 とも 1.000000）・S2 感度（倍率 54）・T5 は当たり。
      **(S1 感度) 外れ**：単相・理想の輸送で、P1c の比 4.00・4.00、P1b の比 4.00・4.00（P1b が 3 以下にならない）。上の注のとおり、感度の行を、読める物に替えた。
    2 回目：（実行の後に書く）
  2 段目（`--part A|E`）の見込み：下の PRED。E は測るだけ。記録は実行の後に書く。
"""

from __future__ import annotations

import importlib.util
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
_sp = importlib.util.spec_from_file_location("m63", os.path.join(_here, "482_63_stage_split.py"))
M63 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(M63)
from _template import entry3, time_phase_table  # noqa: E402

M60, M = M63.M60, M63.M
W, T_PER, M0, GAMMA, CC = M.W, M.T_PER, M.M0, M.GAMMA, M.CC
A_STAR = M60.A_STAR
POS = ((0.0, "a = 0"), (A_STAR, "a*"), (0.642, "a = 0.642"))
ratios, _f, _r, rms = M60.ratios, M60._f, M60._r, M60.rms

PRED = {
    "E3 単相（順 64 の (b)）": {
        "線": "密度比 1・理想の輸送・N = 32・k = 0〜3・t = T/4：土台 S1・S2 の逐次の差の比が、どちらも [3.8, 4.2]（P1c の単相の 2 次が保たれる。〔訂正：始めに括弧に書いた「P1b の欠けが戻らない」は、この模型では読めないので取り下げた：頭の注〕）",
        "見積もり": "P1c の単相の 2 次は、土台が uⁿ⁺¹ᐟ² を O(τ²) で近似すれば成り立つ（運ぶ項は τ × 土台なので、土台の O(τ²) は局所で O(τ³)）。2 次の段はこれを満たす。元の形の記録：4.00・4.00",
        "感度": "S1 感度",
        "時刻": "該当しない：単相（界面の事象が無い）。読む時刻は T/4",
    },
    "E1 候補 S1（2 段の形の土台）": {
        "線": "密度比 1000・N = 64・理想の輸送・a = 0・重い相の内部：d_0(S1) ÷ d_0(BE) ≤ 0.7、かつ R_1〜R_4 の平均が BE の平均 + 0.15 以上。位置 a*・0.642、輸送 MA は、同じ量を表に出す（線は a = 0・理想の輸送）",
        "見積もり": "順 63 の記録：土台の後退オイラーを 8 回に分けると（土台の誤差が約 1/8）、差が 0.53 倍、平均が 3.62 → 3.97（a = 0）。2 次の段は、土台の局所の誤差を τ² → τ³ にするので、同じ向き・同じ程度を見込む。位置をずらした例は、順 63 でも乱れた（3.50 → 3.61）ので、線に入れない",
        "感度": "S2 感度",
        "時刻": "t = T/4。a = 0：終わりに界面が面の上。a*・0.642：面からずれた例（表に並べる。向きが逆なら書く）",
    },
    "E2 候補 S2（中点の形の土台）": {
        "線": "同じ配置：d_0(S2) ≥ 1.2 × d_0(S1)（重い相の内部、a = 0、理想の輸送）＝ 中点の形は、2 段の形より悪い",
        "見積もり": "陰的な中点の安定関数は、かたい成分で −1 に向かう。軽い相の動粘性 10 に対し、半ステップの ν τ/(2h²) は k = 0 で 80：土台に、減衰しないかたい成分が残る。2 段の形と後退オイラーは 0 に向かう。倍率の見積もりは無い（1 を超える、まで）",
        "感度": "S2 感度",
        "時刻": "E1 と同じ",
    },
}


class L64(M63.L63):
    base = "BE"

    def _corr_p(self, x, a, c, tau):
        U1, _ = self.stage(x + GAMMA * tau * a, c, GAMMA * tau)
        k1 = (U1 - x) / (GAMMA * tau)
        return self.stage(x + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * a, c, GAMMA * tau)

    def step(self, form, x, d, tau, tmode):
        assert form == "P1c"
        v, N = self.variant, self.N
        Mv0 = self.mass(d)
        dh = d + 0.5 * W * tau
        cb = {5: d + 0.25 * W * tau, 6: (d, dh)}.get(v, d)
        ac = np.concatenate(self.rate(x[:N], x[N:], d, tmode))
        if v == 10:                                                    # 圧力の対も 2 段の形で
            _, pP = self._corr_p(x, ac, cb, 0.5 * tau)
            ub, pb = self._corr_p(x, 0.0 * ac, cb, 0.5 * tau)
        else:
            _, pP = self.stage(x + 0.5 * tau * ac, cb, 0.5 * tau)
            ub, pb = self.stage(x, cb, 0.5 * tau)
            if self.base == "S1":
                if v == 7:                                             # 2 段の形の土台を 4 回に分ける
                    ub = x
                    for j in range(4):
                        ub, _ = self._corr_p(ub, 0.0 * ac, d + (j + 1) / 4.0 * 0.5 * W * tau, tau / 8.0)
                else:
                    ub, _ = self._corr_p(x, 0.0 * ac, cb, 0.5 * tau)
            elif self.base == "S2":
                Um, _ = self.stage(x, cb, 0.25 * tau)
                ub = 2.0 * Um - x
        ud = ub - 0.5 * tau * (self.Gm @ (pP - pb)) / Mv0
        u1, v1, d1 = self.transport(ud[:N], ud[N:], d, tau, tmode)
        Tu = np.concatenate([u1, v1])
        Mv1 = self.mass(d1)
        us = Tu + (Mv0 / Mv1) * (x - ud)
        a = (us - x) / tau
        cc = {1: d, 3: (d, d1)}.get(v, d1)
        return self._corr(x, a, cc, cc, tau), d1


def job(args):
    N, ratio, a, k, mode, frac, base, variant, form = args
    if form == "P1b":
        L = M60.L60(N, ratio, a, 6)
    else:
        L = L64(N, ratio, a, 6)
        L.base, L.variant = base, variant
    x, d = L.run(form, k, mode, L.initial(ratio), frac)
    return args, x, L.regions(d)


def runs(specs, nproc=8):
    with Pool(nproc) as pool:
        return {r[0]: (r[1], r[2]) for r in pool.map(job, specs, chunksize=1)}


def succ(R, base, ks, region):
    xs = [R[base[:3] + (k,) + base[4:]] for k in ks]
    mk = xs[0][1][region]
    return [rms(xs[i][0] - xs[i + 1][0], mk) for i in range(len(ks) - 1)]


def one_step_norm(base, ratio, N=32):
    L = L64(N, ratio, A_STAR, 6)
    L.base = base
    d, tau, n2 = A_STAR * L.h, T_PER / M0, 2 * N
    Mv0 = L.mass(d)
    S = np.zeros((n2, n2))
    for j in range(n2):
        e = np.zeros(n2)
        e[j] = 1.0
        pj, _ = L.stage(e, d, 1e-9)
        L.count = 0
        S[:, j], d1 = L.step("P1c", pj, d, tau, "KA1")
    Mv1 = L.mass(d1)
    return float(np.linalg.norm((np.sqrt(Mv1)[:, None] * S) / np.sqrt(Mv0)[None, :], 2))


def tools():
    ok = {}
    La = M63.L63(32, 1000.0, A_STAR)
    xa, _ = La.run("P1c", 1, ("F",), La.initial(1000.0), 0.125)
    Lb = L64(32, 1000.0, A_STAR)
    xb, _ = Lb.run("P1c", 1, ("F",), Lb.initial(1000.0), 0.125)
    w1 = float(np.abs(xa - xb).max())
    ok["T1"] = w1 <= 1e-13
    print("(T1) 土台 BE の L64 と、順 63 の L63 の差の最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    w2 = 0.0
    for mode in (("F",), ("MA",)):
        mom = {}
        for base in ("BE", "S1", "S2"):
            L = L64(32, 1000.0, A_STAR, 6)
            L.base = base
            x0 = L.initial(1000.0)
            d0, tau = A_STAR * L.h, T_PER / (M0 * 2)
            L.count = 0
            x1, d1 = L.step("P1c", x0, d0, tau, mode)
            mom[base] = float((L.mass(d1) * x1).sum() - (L.mass(d0) * x0).sum())
            one = np.concatenate([np.full(32, 0.7), np.full(32, -0.3)])
            L.count = 0
            y1, _ = L.step("P1c", one, d0, tau, mode)
            w2 = max(w2, float(np.abs(L.Dm @ x1).max()) * 0.1, float(np.abs(y1 - one).max()))
        w2 = max(w2, abs(mom["S1"] - mom["BE"]) * 1e2, abs(mom["S2"] - mom["BE"]) * 1e2)
    ok["T2"] = w2 <= 1e-10
    print("(T2) S1・S2：一様な場の変化・発散（× 0.1）・運動量の変化の BE との差（× 100）の最大 %.1e  %s" % (w2, "当たり" if ok["T2"] else "外れ"))
    nrm = {(b, r): one_step_norm(b, r) for b in ("BE", "S1", "S2") for r in (10.0, 1000.0)}
    ok["T3"] = all(nrm[("BE", r)] <= 1.0 + 1e-6 for r in (10.0, 1000.0))
    print("(T3) 1 ステップのノルム（密度比 10・1000）：BE %.6f・%.6f、S1 %.6f・%.6f、S2 %.6f・%.6f  %s" % (
        nrm[("BE", 10.0)], nrm[("BE", 1000.0)], nrm[("S1", 10.0)], nrm[("S1", 1000.0)], nrm[("S2", 10.0)], nrm[("S2", 1000.0)], "当たり" if ok["T3"] else "外れ"))
    R = runs([(32, 1.0, 0.0, k, m, 0.25, "BE", 0, f) for k in range(4) for m, f in ((("F",), "P1c"), (("F",), "P1b"), ("KA1", "P1c"))])
    rc = ratios(succ(R, (32, 1.0, 0.0, None, ("F",), 0.25, "BE", 0, "P1c"), range(4), "全て"))
    rb = ratios(succ(R, (32, 1.0, 0.0, None, ("F",), 0.25, "BE", 0, "P1b"), range(4), "全て"))
    rk = ratios(succ(R, (32, 1.0, 0.0, None, "KA1", 0.25, "BE", 0, "P1c"), range(4), "全て"))
    ok["S1 感度"] = all(x <= 3.0 for x in rk) and all(3.8 <= x <= 4.2 for x in rc)
    print("(S1 感度) 単相：理想の輸送の比 %s、輸送を KA1 に替えた比 %s（記録だけ：P1b・理想の輸送の比 %s）  %s" % (_r(rc), _r(rk), _r(rb), "当たり" if ok["S1 感度"] else "外れ"))
    R = runs([(32, 1000.0, 0.0, k, ("F",), 0.25, "BE", v, "P1c") for k in (0, 1) for v in (0, 1)])
    d0 = [succ(R, (32, 1000.0, 0.0, None, ("F",), 0.25, "BE", v, "P1c"), (0, 1), "重い相の内部")[0] for v in (0, 1)]
    ok["S2 感度"] = d0[1] >= 10.0 * d0[0]
    print("(S2 感度) 補正の係数を「始め」に替えた時の d_0 の倍率 %.0f  %s" % (d0[1] / d0[0], "当たり" if ok["S2 感度"] else "外れ"))
    S = [(32, 1000.0, a, 1, m, 0.125, b, v, "P1c") for a in (0.0, 0.642) for m in (("F",), ("MA",)) for b, v in (("S1", 0), ("S2", 0), ("S1", 3), ("S1", 5), ("S1", 6), ("S1", 7), ("S1", 10))]
    fin = all(bool(np.isfinite(v[0]).all()) for v in runs(S).values())
    ok["T5"] = fin
    print("(T5) 通し：有限 %s  %s" % (fin, "当たり" if fin else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def part_a():
    ks = tuple(range(7))
    time_phase_table(tuple(("N = 64・%s・t = T/4" % nm, a, 64 / 148.0, 37) for a, nm in POS))
    R1 = runs([(32, 1.0, 0.0, k, ("F",), 0.25, b, 0, "P1c") for k in range(4) for b in ("S1", "S2")])
    e3 = {b: ratios(succ(R1, (32, 1.0, 0.0, None, ("F",), 0.25, b, 0, "P1c"), range(4), "全て")) for b in ("S1", "S2")}
    print("(A) 単相・理想の輸送：S1 の比 %s、S2 の比 %s" % (_r(e3["S1"]), _r(e3["S2"])))
    print("    E3 単相：%s" % ("当たり" if all(3.8 <= x <= 4.2 for b in e3 for x in e3[b]) else "外れ"))
    R = runs([(64, 1000.0, a, k, m, 0.25, b, 0, "P1c") for a, _ in POS for m in (("F",), ("MA",)) for b in ("BE", "S1", "S2") for k in ks])
    T = {}
    for m, mn in ((("F",), "理想の輸送"), (("MA",), "合わせた形")):
        for b in ("BE", "S1", "S2"):
            for a, nm in POS:
                d = succ(R, (64, 1000.0, a, None, m, 0.25, b, 0, "P1c"), ks, "重い相の内部")
                db = succ(R, (64, 1000.0, a, None, m, 0.25, b, 0, "P1c"), ks, "帯")
                T[(mn, b, nm)] = (d, ratios(d))
                print("(A) %s・土台 %s・%s：重い相の内部 差 %s（比 %s、R_1〜R_4 の平均 %.2f） ｜ 帯 差 %.2e（比 %s）" % (
                    mn, b, nm, _f(d), _r(ratios(d)), float(np.mean(ratios(d)[1:5])), db[0], _r(ratios(db))))
            rr = [T[(mn, b, nm)][1] for _, nm in POS]
            print("    %s・土台 %s：位置 3 通りの範囲 R_1 %.2f〜%.2f、R_2 %.2f〜%.2f、R_3 %.2f〜%.2f。実用の刻み（k ≤ 4）で 3.8 に届く（R_1・R_2 が全て 3.8 以上）= %s" % (
                mn, b, min(r[1] for r in rr), max(r[1] for r in rr), min(r[2] for r in rr), max(r[2] for r in rr), min(r[3] for r in rr), max(r[3] for r in rr),
                all(r[1] >= 3.8 and r[2] >= 3.8 for r in rr)))
        sys.stdout.flush()
    be, s1, s2 = (T[("理想の輸送", b, "a = 0")] for b in ("BE", "S1", "S2"))
    e1 = s1[0][0] / be[0][0] <= 0.7 and float(np.mean(s1[1][1:5])) >= float(np.mean(be[1][1:5])) + 0.15
    e2 = s2[0][0] >= 1.2 * s1[0][0]
    print("    E1 候補 S1：d_0(S1) ÷ d_0(BE) = %.2f、平均 %.2f（BE %.2f）  %s" % (s1[0][0] / be[0][0], float(np.mean(s1[1][1:5])), float(np.mean(be[1][1:5])), "当たり" if e1 else "外れ"))
    print("    E2 候補 S2：d_0(S2) ÷ d_0(S1) = %.2f  %s" % (s2[0][0] / s1[0][0], "当たり" if e2 else "外れ"))


def part_e():
    """測るだけ：土台を S1 に替えた後の、段ごとの切り分け（順 63 と同じ読み）。"""
    ks = tuple(range(7))
    names = {0: "0 土台 S1（替えた後の元）", 3: "3 補正の係数 = 時間平均〔対照〕", 5: "5 予測・土台の係数 = 半ステップの中点", 6: "6 予測・土台の係数 = 半ステップの時間平均",
             7: "7 土台（2 段の形）を 4 回に分ける", 10: "10 圧力の対も 2 段の形で"}
    R = runs([(64, 1000.0, a, k, ("F",), 0.25, "S1", v, "P1c") for a, _ in POS[:2] for v in names for k in ks])
    for a, nm in POS[:2]:
        for v in names:
            d = succ(R, (64, 1000.0, a, None, ("F",), 0.25, "S1", v, "P1c"), ks, "重い相の内部")
            db = succ(R, (64, 1000.0, a, None, ("F",), 0.25, "S1", v, "P1c"), ks, "帯")
            print("(E) %s・%s：重い相の内部 差 %s（比 %s、R_1〜R_4 の平均 %.2f） ｜ 帯 差 %.2e（比 %s）" % (nm, names[v], _f(d), _r(ratios(d)), float(np.mean(ratios(d)[1:5])), db[0], _r(ratios(db))))


def main():
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "A"
    {"A": part_a, "E": part_e}[part]()


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
