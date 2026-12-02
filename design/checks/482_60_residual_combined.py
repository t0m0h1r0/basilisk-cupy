"""#482 順 60（理想の輸送でも残る項の正体）と順 61（合わせた形 = 運ぶ値の中心化 + 重みの時間平均、を模型で 1 回）。
門つき（`_template.entry3`）。模型は順 57 の `L57`（T2 の配置。帯の集合の判定は直した形）。**D の小さい模型で、試作ではない。未監修。**

足した物（`L60`）
  κ：密度の場を、幅 κh の箱でならす（質量の時間の履歴をなめらかにする対照。質量と流束は同じ平均なので、保存はそのまま）。
  μ：粘度を替える（軽い相の動粘性 = μ × 密度比。かたさの対照）。
  輸送 ("MA",)：1 ステップの輸送。運ぶ値は中点の形（順 54 の MID：半分の掃引で作った値の C = 0 の面の値）、重みは「そのステップの中で内部である時間の割合」（順 57 の A）。
  輸送 ("MS",)：同じ符号で、重みをステップの始めの集合（0・1）にした物（= 順 54 の MID。道具の行）。
読む量：逐次の差 d_k（領域ごとの 2 乗平均）と比 R_k = d_k/d_{k+1}。刻み τ_k = T/(148·2^k)。位置 a = 0（面の上）と a*（面からずれた例）。

2 段の実行
  1 段目 `--tools`
    (T1) 符号の一致：("MS",) が順 54 の MID と丸めまで同じ（a = 0、直す前の判定）。κ = 0・μ = 既定の `L60` が `L57` と同じ。
    (T2) 保存：("MA",)・κ = 1 の輸送が、一様な場を変えない・運動量を保つ（1e-12）。κ = 1 で、掃引の後の質量 = その配置の質量（1e-12）。
    (T3) 答えの分かっている行：密度比 1・("MA",) の逐次の差の比が [3.8, 4.2]（順 54 の MID の単相と同じ）。密度比 1・F（δ = T/(148·1024)）が [3.8, 4.2]。
    (T4) 帯の有界性：値が [0, 1] の乱数の場を ("MA",) で 1 ステップ運んだ時、全ての面の重みが 0 の制御体積のはみ出しが 1e-12 以下。切れているセルに接する制御体積が、全てその中に在る（帯を広げる必要の確かめ）。
    (S1 感度) 比の読み：密度比 1 で、輸送を KA1 に替えると比が 3 以下。
    (S2 感度) 有界性の読み：重みを全て 1 にする（帯でも内部の値）と、同じ読みで、はみ出しが 1e-6 以上出る。
    (T5) 通し：読む行の全ての組を、小さい大きさで。
  1 段目の実行の記録：（実行の後に書く）
  2 段目（`--part A|B|C|M`）の見込み：下の PRED。記録は実行の後に書く。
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
_sp = importlib.util.spec_from_file_location("m57", os.path.join(_here, "482_57_switch_time.py"))
M57 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(M57)
from _template import entry3, time_phase_table  # noqa: E402

M54, M = M57.M54, M57.M
UX, UY, W, T_PER, M0 = M.UX, M.UY, M.W, M.T_PER, M.M0
A_STAR = M57.A_STAR
REG = ("重い相の内部", "帯", "軽い相の内部")

PRED = {
    "A1 密度比への依り方（順 60 の (a)）": {
        "線": "N = 64・P1c・F（δ = T/(148·256)）・t = T/4・a = 0・重い相の内部：k = 2・3・4 の比で、R(密度比 10) ≥ R(100) − 0.05 ≥ R(1000) − 0.10、かつ R(10) − R(1000) ≥ 0.15。重なる α（0・0.5・1）は記録だけ",
        "見積もり": "順 53 の記録（t = T）：N = 32 で 3.74・3.56・3.45（密度比 10・100・1000 の 1 つ目の比）、N = 64 で 3.41・3.12・3.02：密度比 1 桁あたり 0.1〜0.3 下がる。密度比 1 は 4.00",
        "感度": "S1 感度",
        "時刻": "t = T/4。a = 0：終わりに界面が面の上。a*（面からずれた例）も同じ表に出し、線は a = 0 で読む（記録と同じ配置）。a* で向きが逆なら、そう書く",
    },
    "B1 刻みを k = 10 まで（順 60 の (b)）": {
        "線": "N = 64・密度比 1000・a = 0・δ = T/(148·1024)・重い相の内部：差が床の 30 倍以上である比のうち、最後の 2 つが両方 3.70 以上、かつ、その平均が R_1〜R_3 の平均 + 0.10 以上（＝ 4 に向かう）。a*・N = 128（k = 8 まで）は記録だけ",
        "見積もり": "順 57 の記録：N = 64 で 3.53・3.49・3.63・3.57・3.80（k = 6 まで）、N = 128 で 3.17 → 3.39（k = 7 まで）と上がる。密度比 10 は C ≈ 0.1〜0.03 で 3.9 に届く（順 55）：密度比 1000 で同じ C·r なら k ≈ 9〜10。床：差は k = 9 → 10 で 4e-10 程度の見込み、丸めは 1e-12 程度（道具の行で測る）",
        "感度": "S1 感度",
        "時刻": "t = T/4。a = 0：面の上。a*：面からずれた例（記録だけ。向きが違えば書く）",
    },
    "C1 質量の履歴をなめらかにする対照（順 60 の (c)）": {
        "線": "N = 64・密度比 1000・k = 0〜6・重い相の内部：密度を幅 1 セルの箱でならした形（κ = 1）の R_1〜R_4 の平均が、a = 0 と a* のどちらでも、3.75 以上、かつ、ならさない形の平均 + 0.15 以上。形を R2c に替えた行・粘度を 0.1 倍にした行は記録だけ",
        "見積もり": "D の見立て：残りの項は、切れるセルの質量が時間についてなめらかでない事（係数を取る時刻）から来る。格子にそろった界面では、κ = 1 で 1.88〜2.41 → 3.70〜3.78（順 55 の記録）。斜めでは元が 3.5〜3.8 なので、3.8〜3.95 を見込む。ならさない形の平均は 3.62（a = 0。順 54 の記録）",
        "感度": "S1 感度",
        "時刻": "t = T/4。a = 0：面の上、a*：面からずれた例。両方で同じ線",
    },
    "M1 合わせた形（順 61）": {
        "線": "密度比 1000・P1c・t = T・k = 0〜3・輸送 (\"MA\",)：N = 64・128、a = 0・a*、重い相の内部と帯で、比 R_0・R_1 が全て 2.8 以上、かつ d_0(MA) ÷ d_0(KA1) が 0.7 以下",
        "見積もり": "運ぶ値の時刻の分は中点の形で τ²（単相で 4.00）、集合の時刻の分は重みの時間平均で 0.008 倍（順 57）。残るのは、理想の形の残り（比 3.0〜3.5）と、中点の形の τ² の分（比 4）。記録：KA1 の d_0 = 1.97e-4（N = 64）・1.22e-4（128）、MID だけ 9.7e-5・4.7e-5、理想の形 2.9e-5・2.6e-5 → MA は 3e-5〜6e-5",
        "感度": "S1 感度",
        "時刻": "t = T。a = 0：面の上（試作の読みと同じ）、a*：面からずれた例。両方で同じ線",
    },
}


class L60(M57.L57):
    def __init__(self, N, ratio, a=0.0, kf=6, kappa=0.0, mu=M.MU, fix=True):
        super().__init__(N, ratio, a, kf, "D", fix)
        self.kappa = float(kappa)
        self._off = ((np.arange(8) + 0.5) / 8 - 0.5) * self.kappa * self.h if kappa > 0 else None
        if mu != M.MU:
            self.K = self.K * (mu / M.MU)
            self.mu = mu
        self.wmode = "avg"

    def cell_rho(self, d):
        if self._off is None:
            return super().cell_rho(d)
        return np.mean([M.Lattice.cell_rho(self, d + s) for s in self._off], axis=0)

    def flux_x(self, d, dz):
        if self._off is None:
            return super().flux_x(d, dz)
        return np.mean([M.Lattice.flux_x(self, d + s, dz) for s in self._off], axis=0)

    def flux_y(self, d, dz):
        if self._off is None:
            return super().flux_y(d, dz)
        return np.mean([M.Lattice.flux_y(self, d + s, dz) for s in self._off], axis=0)

    def weights(self, d, tau, nq=64):
        if self.wmode == "start":
            return self.inter(d)
        if self.wmode == "one":
            return np.ones((4, self.N))
        return np.mean([self.inter(d + (j + 0.5) / nq * W * tau) for j in range(nq)], axis=0)

    def _sweep_ma(self, u, v, d, tau, axis, w):
        C, dz, sig, Pu, Pv = self._fluxes(d, tau, axis)
        _, _, _, Puh, Pvh = self._fluxes(d, 0.5 * tau, axis)
        mu0, mv0 = self.face_rho(self.cell_rho(d))
        out = []
        for q, Pq, m0, Ph, wq in ((u, Pu, mu0, Puh, w[0 if sig == 1 else 1]), (v, Pv, mv0, Pvh, w[2 if sig == 1 else 3])):
            qG, qU = np.roll(q, sig), np.roll(q, 2 * sig)
            c0 = qG + wq * (2.0 * (q - qG) + (qG - qU)) / 6.0
            Poh = np.roll(Ph, -sig)
            qt = (m0 * q - Poh * np.roll(c0, -sig) + Ph * c0) / (m0 - Poh + Ph)
            tG, tU = np.roll(qt, sig), np.roll(qt, 2 * sig)
            c_in = tG + wq * (2.0 * (qt - tG) + (tG - tU)) / 6.0
            Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
            out.append((m0 * q - Po * c_out + Pq * c_in) / (m0 - Po + Pq))
        return out[0], out[1], d + dz

    def transport(self, u, v, d, tau, mode):
        if isinstance(mode, tuple) and mode[0] in ("MA", "MS"):
            if mode[0] == "MS":
                w = self.inter(d)
            else:
                w = self.weights(d, tau)
            order = (0, 1) if self.count % 2 == 0 else (1, 0)
            self.count += 1
            for axis in order:
                u, v, d = self._sweep_ma(u, v, d, tau, axis, w)
            return u, v, d
        return super().transport(u, v, d, tau, mode)


def job(args):
    """1 本。戻り値：(引数, 場, 領域)。args = (N, 密度比, a, k, 輸送, 読む時刻 ÷ T, kf, κ, μ, 形, 始めの場の乱れ)"""
    N, ratio, a, k, mode, frac, kf, kappa, mu, form, pert = args
    L = L60(N, ratio, a, kf, kappa, mu)
    x0 = L.initial(ratio)
    if pert:
        x0 = x0 * (1.0 + pert * np.random.default_rng(11).normal(size=x0.size))
    x, d = L.run(form, k, mode, x0, frac)
    reg = L.regions(d)
    return args, x, reg


def runs(specs, nproc=8):
    with Pool(nproc) as pool:
        return {r[0]: (r[1], r[2]) for r in pool.map(job, specs, chunksize=1)}


def rms(v, mk):
    return float(np.sqrt(np.mean(v[mk] ** 2))) if mk.any() else float("nan")


def succ(R, base, ks, region):
    """base：k を除いた引数（k の位置に None）。"""
    xs = [R[base[:3] + (k,) + base[4:]] for k in ks]
    mk = xs[0][1][region]
    return [rms(xs[i][0] - xs[i + 1][0], mk) for i in range(len(ks) - 1)]


def ratios(d):
    return [d[i] / d[i + 1] if d[i + 1] > 0 else float("inf") for i in range(len(d) - 1)]


def _f(d):
    return "・".join("%.2e" % x for x in d)


def _r(d):
    return "・".join("%.2f" % x for x in d)


def spec(N, ratio, a, k, mode, frac, kf=6, kappa=0.0, mu=M.MU, form="P1c", pert=0.0):
    return (N, ratio, a, k, mode, frac, kf, kappa, mu, form, pert)


def bounds_row(wmode, N=32, ratio=1000.0):
    """[0, 1] の乱数の場を 1 ステップ運んだ後、全ての面の重みが 0 の制御体積の、[0, 1] からのはみ出しの最大。切れているセルに接する制御体積が、その中に在るか。"""
    L = L60(N, ratio, A_STAR)
    L.wmode = wmode
    rng = np.random.default_rng(7)
    tau = T_PER / M0
    d, worst, covered = A_STAR * L.h, 0.0, True
    for _ in range(148):
        w = np.mean([L.inter(d + (j + 0.5) / 64 * W * tau) for j in range(64)], axis=0)       # 時間平均の重み（読みの集合は、どの wmode でも同じ）
        u, v = rng.uniform(0, 1, N), rng.uniform(0, 1, N)
        L.count = 0
        u1, v1, d1 = L.transport(u, v, d, tau, ("MA",))
        rc0, rc1 = L.cell_rho(d), L.cell_rho(d1)
        cut = ((rc0 < L.r1 - 1e-9) & (rc0 > L.r2 + 1e-9)) | ((rc1 < L.r1 - 1e-9) & (rc1 > L.r2 + 1e-9))      # 始めか終わりの配置で切れているセル
        for q1, (i1, i2), nb in ((u1, (0, 1), 1), (v1, (2, 3), 2)):
            pure = np.ones(N, bool)
            for row, sig in zip((w[i1], w[i2]), (1, 2)):
                pure &= (row == 0.0) & (np.roll(row, -sig) == 0.0)
            if pure.any():
                worst = max(worst, float(max(q1[pure].max() - 1.0, -q1[pure].min())))
            touch = cut | np.roll(cut, nb)                                   # その面の制御体積が、切れているセルに接する
            covered &= bool((pure | ~touch).all())
        d = d1
    return worst, covered


def tools():
    ok = {}
    L4 = M54.L54(32, 1000.0)
    x0 = L4.initial(1000.0)
    xa, _ = L4.run("P1c", 1, "MID", x0, 0.125)
    Lb = L60(32, 1000.0, 0.0, 6, 0.0, M.MU, False)
    xb, _ = Lb.run("P1c", 1, ("MS",), Lb.initial(1000.0), 0.125)
    Lc, Ld = L60(32, 1000.0, A_STAR), M57.L57(32, 1000.0, A_STAR)
    xc, _ = Lc.run("P1c", 1, ("F",), Lc.initial(1000.0), 0.125)
    xd, _ = Ld.run("P1c", 1, ("F",), Ld.initial(1000.0), 0.125)
    w1 = max(float(np.abs(xa - xb).max()), float(np.abs(xc - xd).max()))
    ok["T1"] = w1 <= 1e-13
    print("(T1) (\"MS\",) と順 54 の MID、L60 と L57 の差の最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    worst = 0.0
    rng = np.random.default_rng(3)
    for kappa, mode in ((0.0, ("MA",)), (1.0, ("MA",)), (1.0, ("F",)), (1.0, "KA1")):
        L = L60(32, 1000.0, A_STAR, 6, kappa)
        d, tau = A_STAR * L.h, T_PER / (M0 * 4)
        for _ in range(10):
            q = rng.uniform(0, 1, (2, 32))
            mu0, mv0 = L.face_rho(L.cell_rho(d))
            u1, v1, d1 = L.transport(q[0], q[1], d, tau, mode)
            mu1, mv1 = L.face_rho(L.cell_rho(d1))
            one = np.ones(32)
            u2, v2, _ = L.transport(one, one, d, tau, mode)
            worst = max(worst, abs(float((mu1 * u1).sum() - (mu0 * q[0]).sum())), abs(float((mv1 * v1).sum() - (mv0 * q[1]).sum())), float(np.abs(u2 - 1).max()), float(np.abs(v2 - 1).max()))
            d = d1
    ok["T2"] = worst <= 1e-12
    print("(T2) (\"MA\",)・κ = 1 の輸送：一様な場と運動量の食い違いの最大 %.1e  %s" % (worst, "当たり" if ok["T2"] else "外れ"))
    R = runs([spec(32, 1.0, 0.0, k, m, 0.25, kf) for k in range(4) for m, kf in ((("MA",), 6), (("F",), 10), ("KA1", 6))])
    r3 = [ratios(succ(R, spec(32, 1.0, 0.0, None, m, 0.25, kf), range(4), "全て")) for m, kf in ((("MA",), 6), (("F",), 10), ("KA1", 6))]
    ok["T3"] = all(3.8 <= x <= 4.2 for x in r3[0] + r3[1])
    ok["S1 感度"] = all(x <= 3.0 for x in r3[2])
    print("(T3) 密度比 1：(\"MA\",) の比 %s、F（δ = T/(148·1024)）の比 %s  %s" % (_r(r3[0]), _r(r3[1]), "当たり" if ok["T3"] else "外れ"))
    print("(S1 感度) 輸送を KA1 に替えた時の比 %s  %s" % (_r(r3[2]), "当たり" if ok["S1 感度"] else "外れ"))
    b_avg, cov = bounds_row("avg")
    b_one, _ = bounds_row("one")
    ok["T4"] = b_avg <= 1e-12 and cov
    ok["S2 感度"] = b_one >= 1e-6
    print("(T4) 重みが全て 0 の制御体積のはみ出しの最大 %.1e、切れているセルに接する制御体積が全てその中 = %s  %s" % (b_avg, cov, "当たり" if ok["T4"] else "外れ"))
    print("(S2 感度) 重みを全て 1 にした時のはみ出し %.1e  %s" % (b_one, "当たり" if ok["S2 感度"] else "外れ"))
    S = [spec(32, 1000.0, a, 1, m, 0.125, kf, kap, mu, form) for a in (0.0, A_STAR) for m, kf, kap, mu, form in (
        (("F",), 8, 0.0, M.MU, "P1c"), (("F",), 6, 1.0, M.MU, "P1c"), (("F",), 6, 0.0, 0.1 * M.MU, "P1c"), (("F",), 6, 0.0, M.MU, "R2c"), (("MA",), 6, 0.0, M.MU, "P1c"), ("MID", 6, 0.0, M.MU, "P1c"))]
    fin = all(bool(np.isfinite(v[0]).all()) for v in runs(S).values())
    ok["T5"] = fin
    print("(T5) 通し：有限 %s  %s" % (fin, "当たり" if fin else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def part_a():
    ks = tuple(range(9))
    time_phase_table((("N = 64・a = 0・t = T/4", 0.0, 64 / 148.0, 37), ("N = 64・a*・t = T/4", A_STAR, 64 / 148.0, 37)))
    R = runs([spec(64, r, a, k, ("F",), 0.25, 8) for r in (10.0, 100.0, 1000.0) for a in (0.0, A_STAR) for k in ks])
    tab = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        for r in (10.0, 100.0, 1000.0):
            d = succ(R, spec(64, r, a, None, ("F",), 0.25, 8), ks, "重い相の内部")
            db = succ(R, spec(64, r, a, None, ("F",), 0.25, 8), ks, "帯")
            tab[(nm, r)] = ratios(d)
            print("(A) %s・密度比 %g：重い相の内部 差 %s（比 %s） ｜ 帯の比 %s" % (nm, r, _f(d), _r(ratios(d)), _r(ratios(db))))
    t = tab
    hit = all(t[("a = 0", 10.0)][k] >= t[("a = 0", 100.0)][k] - 0.05 and t[("a = 0", 100.0)][k] >= t[("a = 0", 1000.0)][k] - 0.10 and t[("a = 0", 10.0)][k] - t[("a = 0", 1000.0)][k] >= 0.15 for k in (2, 3, 4))
    # 重なり（記録だけ）：R を log2(C r^α) の関数として、密度比 1000 の曲線に、10・100 の曲線を 1 次の補間で重ねた時の、差の絶対値の平均
    for nm in ("a = 0", "a*"):
        msg = []
        for alpha in (0.0, 0.5, 1.0):
            x0 = np.array([-(k + 0.5) + alpha * np.log2(1000.0) for k in range(7)])
            y0 = np.array(t[(nm, 1000.0)])
            err = []
            for r in (10.0, 100.0):
                x = np.array([-(k + 0.5) + alpha * np.log2(r) for k in range(7)])
                y = np.array(t[(nm, r)])
                sel = (x >= x0.min()) & (x <= x0.max())
                if sel.any():
                    err += list(np.abs(y[sel] - np.interp(x[sel], x0[::-1], y0[::-1])))
            msg.append("α = %.1f：%.3f（点 %d）" % (alpha, float(np.mean(err)) if err else float("nan"), len(err)))
        print("    重なり（%s、記録だけ）：%s" % (nm, "、".join(msg)))
    print("    A1 密度比への依り方：%s" % ("当たり" if hit else "外れ"))


def part_b():
    ks = tuple(range(11))
    S = [spec(64, 1000.0, a, k, ("F",), 0.25, 10) for a in (0.0, A_STAR) for k in ks]
    S += [spec(64, 1000.0, 0.0, k, ("F",), 0.25, 10, pert=1e-15) for k in (8, 10)]
    S += [spec(128, 1000.0, 0.0, k, ("F",), 0.25, 8) for k in range(9)]
    S.sort(key=lambda s: -s[3] - (2 if s[0] == 128 else 0))
    R = runs(S, 10)
    floor = {}
    for k in (8, 10):
        x, reg = R[spec(64, 1000.0, 0.0, k, ("F",), 0.25, 10)]
        xp, _ = R[spec(64, 1000.0, 0.0, k, ("F",), 0.25, 10, pert=1e-15)]
        floor[k] = rms(x - xp, reg["重い相の内部"])
    print("(B) 床（始めの場に相対 1e-15 の乱れ。重い相の内部の差）：k = 8 で %.1e、k = 10 で %.1e" % (floor[8], floor[10]))
    fl = max(floor.values())
    out = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        d = succ(R, spec(64, 1000.0, a, None, ("F",), 0.25, 10), ks, "重い相の内部")
        db = succ(R, spec(64, 1000.0, a, None, ("F",), 0.25, 10), ks, "帯")
        out[nm] = d
        print("(B) N = 64・%s：重い相の内部 差 %s（比 %s） ｜ 帯 差 %s（比 %s）" % (nm, _f(d), _r(ratios(d)), _f(db), _r(ratios(db))))
    d8 = succ(R, spec(128, 1000.0, 0.0, None, ("F",), 0.25, 8), range(9), "重い相の内部")
    print("(B) N = 128・a = 0（記録だけ）：重い相の内部 差 %s（比 %s）" % (_f(d8), _r(ratios(d8))))
    d = out["a = 0"]
    Rr = ratios(d)
    good = [i for i in range(len(Rr)) if d[i + 1] >= 30.0 * fl]
    last = [Rr[i] for i in good[-2:]]
    hit = len(last) == 2 and all(x >= 3.70 for x in last) and float(np.mean(last)) >= float(np.mean(Rr[1:4])) + 0.10
    print("    B1：床の 30 倍以上の差を持つ比は R_0〜R_%d。最後の 2 つ %s、R_1〜R_3 の平均 %.2f  %s" % (good[-1] if good else -1, _r(last), float(np.mean(Rr[1:4])), "当たり" if hit else "外れ"))


def part_c():
    ks = tuple(range(7))
    var = (("ならさない（P1c）", 0.0, M.MU, "P1c"), ("κ = 1", 1.0, M.MU, "P1c"), ("形 R2c〔記録だけ〕", 0.0, M.MU, "R2c"), ("粘度 0.1 倍〔記録だけ〕", 0.0, 0.1 * M.MU, "P1c"))
    R = runs([spec(64, 1000.0, a, k, ("F",), 0.25, 6, kap, mu, form) for a in (0.0, A_STAR) for k in ks for _, kap, mu, form in var])
    mean = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        for name, kap, mu, form in var:
            d = succ(R, spec(64, 1000.0, a, None, ("F",), 0.25, 6, kap, mu, form), ks, "重い相の内部")
            db = succ(R, spec(64, 1000.0, a, None, ("F",), 0.25, 6, kap, mu, form), ks, "帯")
            mean[(nm, name)] = float(np.mean(ratios(d)[1:5]))
            print("(C) %s・%s：重い相の内部 差 %s（比 %s、R_1〜R_4 の平均 %.2f） ｜ 帯の比 %s" % (nm, name, _f(d), _r(ratios(d)), mean[(nm, name)], _r(ratios(db))))
    hit = all(mean[(nm, "κ = 1")] >= 3.75 and mean[(nm, "κ = 1")] >= mean[(nm, "ならさない（P1c）")] + 0.15 for nm in ("a = 0", "a*"))
    print("    C1 質量の履歴をなめらかにする対照：%s" % ("当たり" if hit else "外れ"))


def part_m():
    ks = (0, 1, 2, 3)
    modes = ((("MA",), "MA"), (("F",), "F"), ("KA1", "KA1"), ("MID", "MID"))
    R = runs([spec(N, 1000.0, a, k, m, 1.0) for N in (64, 128) for a in (0.0, A_STAR) for k in ks for m, _ in modes], 10)
    hit = True
    for N in (64, 128):
        for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
            for reg in ("重い相の内部", "帯"):
                dd = {name: succ(R, spec(N, 1000.0, a, None, m, 1.0), ks, reg) for m, name in modes}
                print("(M) N = %d・%s・%s：%s ｜ d_0(MA) ÷ d_0(KA1) = %.2f、d_0(MA) ÷ d_0(F) = %.2f" % (
                    N, nm, reg, " ｜ ".join("%s 差 %s（比 %s）" % (name, _f(dd[name]), _r(ratios(dd[name]))) for _, name in modes), dd["MA"][0] / dd["KA1"][0], dd["MA"][0] / dd["F"][0]))
                hit &= all(x >= 2.8 for x in ratios(dd["MA"])) and dd["MA"][0] / dd["KA1"][0] <= 0.7
        sys.stdout.flush()
    print("    M1 合わせた形：%s" % ("当たり" if hit else "外れ"))


def main():
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "A"
    {"A": part_a, "B": part_b, "C": part_c, "M": part_m}[part]()


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
