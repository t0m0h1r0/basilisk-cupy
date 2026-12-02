"""#482 順 63：理想の輸送でも残る項の、(a) 段ごとの切り分け（測るだけ。見込みなし）、(b) 密度比 300 の列の `C·r` での重なりの確かめ（線は 1 本）、
(T) 密度比 10・100・1000 の、試作の読みと同じ形の表（記録だけ）。門つき（`_template.entry3`）。模型は順 60 の `L60`。**D の小さい模型で、試作ではない。未監修。**

P1c の 1 ステップ（順 53 の `Lattice.step`。試作：`prototypes/mac_v3/s1v3.py` の `step`、`p1b.py` の `transport_step`、`mac_v2/tp.py` の `StageSolver.solve`）
  予測・土台：連成の段（半ステップ）を 2 回（輸送の率を入れた物 → 圧力 p_P、入れない物 → 土台 ũ_b・p_b）。係数（面の質量）は**始め**の配置。
  輸送：ũ_d = ũ_b − (τ/2) G(p_P − p_b)/m⁰ を運ぶ。u⋆ = T(ũ_d) + (m⁰/m¹)(uⁿ − ũ_d)。
  補正：2 段（SDIRK）。係数は**終わり**の配置。
替える部品（1 つずつ。番号は表の行）
  0 元 ｜ 1 補正の係数 = 始め ｜ 2 補正の係数 = 中点 ｜ 3 補正の係数 = ステップの中の時間平均 ｜ 4 補正の係数 = 段ごとの時刻（段 1：t_n + γτ、段 2：t_n + τ）
  5 予測・土台の係数 = 半ステップの中点 ｜ 6 予測・土台の係数 = 半ステップの時間平均 ｜ 7 土台の段を 8 回に分ける（係数は小さいステップごとの終わり）
  8 補正を 4 回に分ける（運ぶ項の率は同じ。係数は小さいステップごとの終わり） ｜ 9 = 3 + 6
  輸送の式の中の質量（m⁰・m¹：質量と運動量の同じ流束のための物）は替えない。射影の重みは、連成の段の質量そのものなので、段の係数と分けて替える事は出来ない（行を作らない）。

2 段の実行
  1 段目 `--tools`
    (T1) 符号の一致：行 0 が、順 60 の `L60` の P1c と丸めまで同じ。
    (T2) 答えの分かっている行：密度比 1（質量が動かない）では、行 1〜6・9 が行 0 と丸めまで同じ（1e-12）。行 7・8 は、逐次の差の比が [3.6, 4.4]。
    (T3) 全ての行で、1 ステップの後の発散が 1e-9 以下、一様な場を変えない（1e-10）。
    (S1 感度) 重なりの読み：`C·r` ではない重ね方（α = 0：同じ刻みで比べる）で、密度比 10 と 1000 の曲線の差の平均が 0.14 以上（読みが、重ならない物を見分ける）。
    (T5) 通し。
  1 段目の実行の記録：（実行の後に書く）
  2 段目（`--part A|B|T`）：見込みは PRED の 1 本（B）。A・T は記録だけ。記録は実行の後に書く。
"""

from __future__ import annotations

import importlib.util
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import lu_factor  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
_sp = importlib.util.spec_from_file_location("m60", os.path.join(_here, "482_60_residual_combined.py"))
M60 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(M60)
from _template import entry3, time_phase_table  # noqa: E402

M = M60.M
W, T_PER, M0, GAMMA = M.W, M.T_PER, M.M0, M.GAMMA
A_STAR = M60.A_STAR
NAMES = ("0 元", "1 補正の係数 = 始め", "2 補正の係数 = 中点", "3 補正の係数 = 時間平均", "4 補正の係数 = 段ごとの時刻", "5 予測・土台の係数 = 半ステップの中点",
         "6 予測・土台の係数 = 半ステップの時間平均", "7 土台の段を 8 回に分ける", "8 補正を 4 回に分ける", "9 = 3 + 6")

PRED = {
    "B 密度比 300 の重なり（B の線）": {
        "線": "N = 64・P1c・理想の輸送（δ = T/(148·256)）・t = T/4・a = 0・重い相の内部・k = 0〜8：密度比 300 の比 R_k を、横軸 log₂(C·r)（= −(k + 0.5) + log₂ r）で、密度比 100 と 1000 の曲線に 1 次の補間で重ねた時の、差の絶対値の平均（重なる範囲の全ての点）が 0.14 以下",
        "見積もり": "順 60 の記録：密度比 10・100 を 1000 に重ねた時の差の平均 0.07（3 点）。線は B が置いた（その 2 倍）。k = 3 の比は、どの密度比でも 3.40〜3.43 に下がる（刻みに付いた下がりで、`C·r` では動かない）ので、重なる 10 点ほどのうち 2〜3 点に 0.2 前後の差が入る見込み：平均 0.05〜0.12",
        "感度": "S1 感度",
        "時刻": "t = T/4。a = 0：終わりに界面が面の上（順 60 の 0.07 と同じ配置）。a*（面からずれた例）は同じ読みを記録だけ",
    },
}


class L63(M60.L60):
    variant = 0

    def mass(self, spec):
        if isinstance(spec, tuple):
            da, db = spec
            return np.mean([np.concatenate(self.face_rho(self.cell_rho(da + (j + 0.5) / 16 * (db - da)))) for j in range(16)], axis=0)
        return np.concatenate(self.face_rho(self.cell_rho(spec)))

    def _kkt(self, d, theta):
        key = ((round(d[0], 13), round(d[1], 13)) if isinstance(d, tuple) else round(d, 13), round(theta, 15))
        if key not in self._lu:
            if len(self._lu) > 8:
                self._lu.clear()
            N = self.N
            Mv = self.mass(d)
            A = np.zeros((3 * N + 1, 3 * N + 1))
            A[:2 * N, :2 * N] = np.diag(Mv / theta) + self.K
            A[:2 * N, 2 * N:3 * N] = self.Gm
            A[2 * N:3 * N, :2 * N] = self.Dm
            A[2 * N:3 * N, 3 * N] = 1.0
            A[3 * N, 2 * N:3 * N] = 1.0
            self._lu[key] = (lu_factor(A), Mv)
        return self._lu[key]

    def _corr(self, x, a, c1, c2, tau):
        U1, _ = self.stage(x + GAMMA * tau * a, c1, GAMMA * tau)
        k1 = (U1 - x) / (GAMMA * tau)
        U2, _ = self.stage(x + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * a, c2, GAMMA * tau)
        return U2

    def step(self, form, x, d, tau, tmode):
        assert form == "P1c"
        v, N = self.variant, self.N
        Mv0 = self.mass(d)
        dh = d + 0.5 * W * tau
        cb = {5: d + 0.25 * W * tau, 6: (d, dh), 9: (d, dh)}.get(v, d)
        ac = np.concatenate(self.rate(x[:N], x[N:], d, tmode))
        _, pP = self.stage(x + 0.5 * tau * ac, cb, 0.5 * tau)
        if v == 7:
            ub = x
            for j in range(8):
                ub, pb = self.stage(ub, d + (j + 1) / 8.0 * 0.5 * W * tau, tau / 16.0)
        else:
            ub, pb = self.stage(x, cb, 0.5 * tau)
        ud = ub - 0.5 * tau * (self.Gm @ (pP - pb)) / Mv0
        u1, v1, d1 = self.transport(ud[:N], ud[N:], d, tau, tmode)
        Tu = np.concatenate([u1, v1])
        Mv1 = self.mass(d1)
        us = Tu + (Mv0 / Mv1) * (x - ud)
        a = (us - x) / tau
        if v == 8:
            y = x
            for j in range(4):
                dj = d + (j + 1) / 4.0 * W * tau
                y = self._corr(y, a, dj, dj, tau / 4.0)
            return y, d1
        if v == 4:
            return self._corr(x, a, d + GAMMA * W * tau, d1, tau), d1
        cc = {1: d, 2: dh, 3: (d, d1), 9: (d, d1)}.get(v, d1)
        return self._corr(x, a, cc, cc, tau), d1


def job(args):
    N, ratio, a, k, mode, frac, kf, variant = args
    L = L63(N, ratio, a, kf)
    L.variant = variant
    x, d = L.run("P1c", k, mode, L.initial(ratio), frac)
    return args, x, L.regions(d)


def runs(specs, nproc=8):
    with Pool(nproc) as pool:
        return {r[0]: (r[1], r[2]) for r in pool.map(job, specs, chunksize=1)}


def succ(R, base, ks, region):
    xs = [R[base[:3] + (k,) + base[4:]] for k in ks]
    mk = xs[0][1][region]
    return [M60.rms(xs[i][0] - xs[i + 1][0], mk) for i in range(len(ks) - 1)]


ratios, _f, _r = M60.ratios, M60._f, M60._r


def overlap(curves, r_new, refs, alpha=1.0):
    """curves：{密度比: [R_k]}。r_new の点を、refs の曲線に、横軸 −(k + 0.5) + α log₂ r で 1 次の補間で重ねた時の、差の絶対値の平均と点の数。"""
    err = []
    y = np.array(curves[r_new])
    x = np.array([-(k + 0.5) + alpha * np.log2(r_new) for k in range(len(y))])
    for r in refs:
        y0 = np.array(curves[r])
        x0 = np.array([-(k + 0.5) + alpha * np.log2(r) for k in range(len(y0))])
        sel = (x >= x0.min() - 1e-9) & (x <= x0.max() + 1e-9)
        err += list(np.abs(y[sel] - np.interp(x[sel], x0[::-1], y0[::-1])))
    return (float(np.mean(err)) if err else float("nan")), len(err)


def curves_for(rs, a, ks=tuple(range(9))):
    R = runs([(64, r, a, k, ("F",), 0.25, 8, 0) for r in rs for k in ks])
    out = {}
    for r in rs:
        d = succ(R, (64, r, a, None, ("F",), 0.25, 8, 0), ks, "重い相の内部")
        out[r] = (ratios(d), d)
    return out


def tools():
    ok = {}
    La = M60.L60(32, 1000.0, A_STAR)
    xa, _ = La.run("P1c", 1, ("F",), La.initial(1000.0), 0.125)
    Lb = L63(32, 1000.0, A_STAR)
    xb, _ = Lb.run("P1c", 1, ("F",), Lb.initial(1000.0), 0.125)
    w1 = float(np.abs(xa - xb).max())
    ok["T1"] = w1 <= 1e-13
    print("(T1) 行 0 と順 60 の L60 の差の最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    R = runs([(32, 1.0, 0.0, k, ("F",), 0.25, 6, v) for v in range(10) for k in range(4)])
    w2 = max(float(np.abs(R[(32, 1.0, 0.0, k, ("F",), 0.25, 6, v)][0] - R[(32, 1.0, 0.0, k, ("F",), 0.25, 6, 0)][0]).max()) for v in (1, 2, 3, 4, 5, 6, 9) for k in range(4))
    r78 = [ratios(succ(R, (32, 1.0, 0.0, None, ("F",), 0.25, 6, v), range(4), "全て")) for v in (7, 8)]
    ok["T2"] = w2 <= 1e-12 and all(3.6 <= x <= 4.4 for rr in r78 for x in rr)
    print("(T2) 密度比 1：行 1〜6・9 と行 0 の差の最大 %.1e、行 7・8 の比 %s・%s  %s" % (w2, _r(r78[0]), _r(r78[1]), "当たり" if ok["T2"] else "外れ"))
    w3 = 0.0
    for v in range(10):
        L = L63(32, 1000.0, A_STAR)
        L.variant = v
        x0 = L.initial(1000.0)
        d0, tau = A_STAR * L.h, T_PER / (M0 * 2)
        x1, _ = L.step("P1c", x0, d0, tau, ("F",))
        one = np.concatenate([np.full(32, 0.7), np.full(32, -0.3)])
        L.count = 0
        y1, _ = L.step("P1c", one, d0, tau, ("F",))
        w3 = max(w3, float(np.abs(L.Dm @ x1).max()) * 1e-1, float(np.abs(y1 - one).max()))
    ok["T3"] = w3 <= 1e-10
    print("(T3) 全ての行：発散（× 0.1）と一様な場の変化の最大 %.1e  %s" % (w3, "当たり" if ok["T3"] else "外れ"))
    cv = curves_for((10.0, 1000.0), 0.0)
    s1, n1 = overlap({r: cv[r][0] for r in cv}, 10.0, (1000.0,), alpha=0.0)
    ok["S1 感度"] = s1 >= 0.14
    print("(S1 感度) 同じ刻みで比べた時（α = 0）の、密度比 10 と 1000 の曲線の差の平均 %.3f（点 %d）  %s" % (s1, n1, "当たり" if ok["S1 感度"] else "外れ"))
    fin = all(bool(np.isfinite(v[0]).all()) for v in runs([(32, 1000.0, a, 1, m, 0.125, 6, v) for a in (0.0, A_STAR) for v in range(10) for m in (("F",), "KA1")]).values())
    ok["T5"] = fin
    print("(T5) 通し：有限 %s  %s" % (fin, "当たり" if fin else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def part_a():
    ks = tuple(range(7))
    R = runs([(64, 1000.0, a, k, ("F",), 0.25, 6, v) for a in (0.0, A_STAR) for v in range(10) for k in ks])
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        for v in range(10):
            d = succ(R, (64, 1000.0, a, None, ("F",), 0.25, 6, v), ks, "重い相の内部")
            db = succ(R, (64, 1000.0, a, None, ("F",), 0.25, 6, v), ks, "帯")
            print("(A) %s・%s：重い相の内部 差 %s（比 %s、R_1〜R_4 の平均 %.2f） ｜ 帯 差 %.2e・%.2e（比 %s）" % (
                nm, NAMES[v], _f(d), _r(ratios(d)), float(np.mean(ratios(d)[1:5])), db[0], db[-1], _r(ratios(db))))
        sys.stdout.flush()


def part_b():
    time_phase_table((("N = 64・a = 0・t = T/4", 0.0, 64 / 148.0, 37), ("N = 64・a*・t = T/4", A_STAR, 64 / 148.0, 37)))
    res = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        cv = curves_for((100.0, 300.0, 1000.0), a)
        for r in (100.0, 300.0, 1000.0):
            print("(B) %s・密度比 %g：重い相の内部 差 %s（比 %s）" % (nm, r, _f(cv[r][1]), _r(cv[r][0])))
        cur = {r: cv[r][0] for r in cv}
        res[nm] = overlap(cur, 300.0, (100.0, 1000.0))
        s0 = overlap(cur, 300.0, (100.0, 1000.0), alpha=0.0)
        s5 = overlap(cur, 300.0, (100.0, 1000.0), alpha=0.5)
        print("    %s：密度比 300 を 100・1000 に重ねた差の平均：α = 1 で %.3f（点 %d）、α = 0.5 で %.3f（点 %d）、α = 0 で %.3f（点 %d）" % (nm, res[nm][0], res[nm][1], s5[0], s5[1], s0[0], s0[1]))
        if nm == "a = 0":
            # (c) の材料：比が 3.8 を初めて超える所（横軸の 1 次の補間）。密度比 100・300 の曲線から、C·r の値で
            for r in (100.0, 300.0, 1000.0):
                y = np.array(cur[r])
                kk = np.arange(len(y)) + 0.5
                idx = [i for i in range(1, len(y)) if y[i] >= 3.8 and y[i - 1] < 3.8]
                if idx:
                    i = idx[0]
                    kc = kk[i - 1] + (3.8 - y[i - 1]) / (y[i] - y[i - 1])
                    cz = 64.0 / 148.0 / 2.0**kc
                    print("    密度比 %g：比が 3.8 を超える所 k ≈ %.2f（z の向きのクーラン数 %.2e、法線の向き %.2e、C_z·r = %.2f）" % (r, kc, cz, cz * M.VN / W, cz * r))
                else:
                    print("    密度比 %g：k = 8 までに 3.8 を超えない" % r)
    print("    B 密度比 300 の重なり（a = 0、α = 1）：%.3f  %s" % (res["a = 0"][0], "当たり" if res["a = 0"][0] <= 0.14 else "外れ"))


def part_t():
    """記録だけ：試作の読みと同じ形（t = T、k = 0〜3、a = 0）の表。輸送は、試作の形（KA1）と、細かく刻んだ形（F：δ = T/(148·64)。#525 の形）。"""
    ks = (0, 1, 2, 3)
    R = runs([(N, r, 0.0, k, m, 1.0, 6, 0) for N in (32, 64) for r in (10.0, 100.0, 1000.0) for m in ("KA1", ("F",)) for k in ks])
    for N in (32, 64):
        for r in (10.0, 100.0, 1000.0):
            for m, nm in (("KA1", "KA1"), (("F",), "F")):
                out = []
                for reg in ("重い相の内部", "帯", "軽い相の内部"):
                    d = succ(R, (N, r, 0.0, None, m, 1.0, 6, 0), ks, reg)
                    out.append("%s 差 %s（比 %s）" % (reg, _f(d), _r(ratios(d))))
                print("(T) N = %d・密度比 %g・%s：%s" % (N, r, nm, " ｜ ".join(out)))


def main():
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "A"
    {"A": part_a, "B": part_b, "T": part_t}[part]()


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
