"""#482 順 55：s の法則（格子にそろった界面では、固定の格子の時間の次数が s₁ = 密度比 × クーラン数 で決まる：#518 の 15.6 節）が効く範囲の地図。
門つき（`_template.entry2`：見込みと線〔見積もりつき〕を、道具の行の結果より前に push）。**D の小さい模型で、試作ではない。**

模型：順 53 の格子の模型（`482_53_oblique_lattice.py` の `Lattice`：法線 (1, 2)）を、**法線 (1, n)**（n = 0・1・2・3）に一般化した物。
  z = x + n y、m = i + n j（mod N）。x の隣は m ± 1、y の隣は m ± n（n = 0 では自分自身：界面は y 軸に平行で、どの量も x だけの関数）。
  セルの質量 = 密度を「幅 h の箱 ⊗ 幅 w₂ の箱」で平均した物。**w₂ = n h（幾何から決まる）**。n ≥ 1 では、界面はセルの角から入り、質量は時間の 2 次で立ち上がる。n = 0 では辺から入り、1 次。
  **対照（問い (b)）：n = 0 のまま、密度の場を幅 κ h の箱でなめらかにした物（w₂ = κ h）。** 格子の結合は「そろった界面」のまま、質量の立ち上がりだけが、斜めの界面と同じ形（2 次）になる。
  刻みは、法線の向きのクーラン数で決める：C_k = 0.1/2^k（T2 は 0.097）、τ_k = C_k h/V_n、V_n = (U_x + n U_y)/√(1 + n²)、U = (1.0, 0.37)。終わりは 37·2^k ステップ（界面が法線の向きに 3.7 h 進む）。
  形は P1c（試作の形）。輸送は KAf（刻みに依らない固定の小さいステップ δ = τ_0/64 の積。集合も小さいステップごと）：輸送の 1 ステップの時間の誤差と、帯の集合の時刻（順 54）を除いた上で読む。
  読む量：逐次の差の比 R_k = d_k/d_{k+1}（k = 0〜6 の本から、差 6 つ、比 5 つ）。領域ごと（重い相の内部・軽い相の内部・帯）と、**全体（面の質量の重みつき）**。
  界面のセルの中の位置 a（始めの界面を a h ずらす）：0・0.3・0.7。

1 段目 `--tools`
  (T1) 一般化の確かめ：n = 2・κ = 0・a = 0 の 1 ステップ（P1c・KA1、掃引の順 x → y）が、順 53 の `Lattice` の 1 ステップに一致（1e-12）。
  (T2) 幾何と保存：(n, κ) = (0, 0)・(0, 1)・(0, 0.2)・(1, 0)・(2, 0)・(3, 0) で、掃引の後のセルの質量 = 厳密な平均（1e-12）、流出 ≤ 質量、輸送が一様な場を変えない・運動量を保つ（1e-12）。
  (T3) 答えの分かっている行：密度比 1 では、n = 0・1・2・3 とも、P1c + KAf の比が [3.6, 4.4]（N = 32、k = 0〜3）。
  (S1 感度) 密度比 1・n = 0 で、輸送を KAf → KA1 に替えると、比が 3 以下に下がる（Δt の 1 次の項が見える）。
  (T4) 通し（値は出さない）。
読む行は `--part A|B|C|D`。見込みは下の PRED。
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_spec = importlib.util.spec_from_file_location("m53", os.path.join(os.path.dirname(os.path.abspath(__file__)), "482_53_oblique_lattice.py"))
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
UX, UY, ALPHA, WID, H1 = M.UX, M.UY, M.ALPHA, M.WID, M.H1
C0 = 0.1
POS = (0.0, 0.3, 0.7)
KS = tuple(range(7))

PRED = {
    "M1": {"線": "格子にそろった界面（n = 0、κ = 0）・密度比 1000・N = 64・a = 0・0.3・0.7：全体（質量の重みつき）の比 R_0・R_1・R_2 が全て 2.6 以下",
           "見積もり": "C_k = 0.1/2^k なので s₁ = 100・50・25・12.5・…。482_46c の記録 (X2)：s ≥ 31 で次数 0.64〜1.04、s = 25・12.5 で 0.96・1.13（比で 1.6〜2.2）。"
                    "482_53_explore_1d の記録：P1b/dm・密度比 1000 で 1.25〜0.64"},
    "M2": {"線": "斜め（n = 1・2・3）・密度比 1000・N = 64・a = 0・0.3・0.7：重い相の内部の比 R_3・R_4 が全て [3.2, 4.6]",
           "見積もり": "482_53_oblique_lattice の記録 (A)：n = 2・N = 32・P1c・KAf で 4.04・4.09（s₁ = 12〜3 の刻み）"},
    "M3": {"線": "格子にそろった界面（n = 0）・密度比 10・a = 0・0.3・0.7：全体の比 R_2・R_3・R_4 が全て 3.4 以上",
           "見積もり": "s₁ = 0.25・0.125・0.06。482_46c の記録 (X2)：密度比 10 で s ≤ 0.6 の組は 1.99〜2.02（比 4）"},
    "M4": {"線": "対照（n = 0 のまま、質量の立ち上がりをなめらかに：κ = 1）・密度比 1000・a = 0.3：全体の比 R_3・R_4 が 3.0 以上。同じ a の κ = 0 では R_3・R_4 が 2.8 以下",
           "見積もり": "立ち上がりが 2 次なら、速い変化の時間は (h/V)√(2κ/r)：C ≤ √(2κ/r) = 0.045（k ≥ 2）で解像される。482_46c の感度の行：人工の速い変化が解像されると 1.86〜2.00。"
                    "κ = 0 では s₁ = 12.5・6.2 で、482_46c の記録（密度比 100 の行）1.13・1.37（比 2.2〜2.6）"},
}


def H0(s):
    s = np.asarray(s, float)
    f = s - np.floor(s)
    return ((f >= ALPHA) & (f < ALPHA + WID)).astype(float)


def Lw(a, w):
    """幅 w の線分（[a, a + w]）の中の、重い相の割合。w = 0：点の値。"""
    return H0(a) if w == 0.0 else (H1(a + w) - H1(a)) / w


def avgL(lo, width, w):
    """Lw(a′, w) の、a′ ∈ [lo, lo + width] の平均（Lw は区分的に 1 次：折れの点で分けた台形が厳密）。"""
    lo = np.asarray(lo, float)
    if width == 0.0:
        return Lw(lo, w)
    if w == 0.0:
        return (H1(lo + width) - H1(lo)) / width
    hi = lo + width
    pts = [lo, hi]
    for c in (ALPHA, ALPHA + WID, ALPHA - w, ALPHA + WID - w):
        pts.append(np.minimum(lo + np.mod(c - lo, 1.0), hi))
    P = np.sort(np.stack(pts), axis=0)
    Lv = Lw(P, w)
    return (0.5 * (Lv[1:] + Lv[:-1]) * np.diff(P, axis=0)).sum(0) / width


class LatN(M.Lattice):
    def __init__(self, N, ratio, n, kappa=0.0, a=0.0, mu=M.MU):
        assert n >= 1 or kappa >= 0.0
        self.N, self.h = N, 1.0 / N
        self.r1, self.r2 = 1.0, 1.0 / ratio
        self.mu, self.n, self.kappa, self.a = mu, int(n), float(kappa), float(a)
        self.m = np.arange(N)
        self.eye = np.eye(N)
        h = self.h
        sh = lambda k: np.roll(self.eye, k, axis=1)                    # noqa: E731
        self.Dm = np.hstack([(sh(1) - self.eye) / h, (sh(self.n) - self.eye) / h])
        self.Gm = -self.Dm.T
        lap = (sh(1) + sh(-1) + sh(self.n) + sh(-self.n) - 4.0 * self.eye) / h**2
        Z = np.zeros((N, N))
        self.K = -mu * np.block([[lap, Z], [Z, lap]])
        self._lu = {}
        self.W = UX + self.n * UY
        self.Vn = self.W / math.sqrt(1.0 + self.n**2)
        self.w2 = (self.n if self.n >= 1 else self.kappa) * h           # 横の幅（z の単位）
        self.tau0 = C0 * h / self.Vn
        self.deltaf = self.tau0 / 64.0
        self.count = 0

    def cell_rho(self, d):
        return self.rho(avgL(self.m * self.h - d, self.w2, self.h))

    def face_rho(self, rc):
        return 0.5 * (np.roll(rc, 1) + rc), 0.5 * (np.roll(rc, self.n) + rc)

    def flux_x(self, d, dz):
        a = self.m * self.h - d
        return self.rho(avgL(a - dz, dz, self.w2))

    def flux_y(self, d, dz):
        a = self.m * self.h - d
        if self.n == 0:
            return self.rho(avgL(a, self.w2, self.h))                 # 界面は動かない向き：その時刻の値
        return self.rho(avgL(a - dz, dz, self.h))

    def masks(self, d):
        rc = self.cell_rho(d)
        un = np.ones(self.N, bool)
        for k in sorted({di + self.n * dj for di in (-1, 0, 1) for dj in (-1, 0, 1)}):
            un &= np.abs(np.roll(rc, -k) - rc) <= 1e-12 * np.abs(rc)
        return un & np.roll(un, 1), un & np.roll(un, self.n), rc

    def _geo(self, tau, axis):
        h = self.h
        if axis == 0:
            return UX * tau / h, UX * tau, 1
        return UY * tau / h, self.n * UY * tau, self.n

    def _sweepN(self, u, v, d, tau, axis, Iu, Iv, md):
        C, dz, sig = self._geo(tau, axis)
        F = C * (self.flux_x(d, dz) if axis == 0 else self.flux_y(d, dz))
        Pu, Pv = 0.5 * (np.roll(F, 1) + F), 0.5 * (np.roll(F, self.n) + F)
        mu0, mv0 = self.face_rho(self.cell_rho(d))
        out = []
        for q, Pq, m0, Iq in ((u, Pu, mu0, Iu), (v, Pv, mv0, Iv)):
            c_in = self._carry(q, sig, C, Iq, md)
            Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
            out.append((m0 * q - Po * c_out + Pq * c_in) / (m0 - Po + Pq))
        return out[0], out[1], d + dz

    def transport(self, u, v, d, tau, mode, alternate=True):
        md = "D" if mode == "D1" else "KA"
        if mode == "KAf":
            nsub = int(round(tau / self.deltaf))
            assert nsub >= 1 and abs(nsub * self.deltaf - tau) <= 1e-12 * tau, (tau, self.deltaf)
        else:
            nsub = 1
        Iu, Iv, _ = self.masks(d)
        for _ in range(nsub):
            if mode == "KAf":
                Iu, Iv, _ = self.masks(d)
            order = (0, 1) if (not alternate or self.count % 2 == 0) else (1, 0)
            self.count += 1
            for axis in order:
                u, v, d = self._sweepN(u, v, d, tau / nsub, axis, Iu, Iv, md)
        return u, v, d

    def rate(self, u, v, d, mode):
        Iu, Iv, rc = self.masks(d)
        mu0, mv0 = self.face_rho(rc)
        md = "D" if mode == "D1" else "KA"
        au, av = np.zeros(self.N), np.zeros(self.N)
        for axis in (0, 1):
            _, _, sig = self._geo(1.0, axis)
            F = (UX * self.flux_x(d, 0.0) if axis == 0 else UY * self.flux_y(d, 0.0)) / self.h
            Pu, Pv = 0.5 * (np.roll(F, 1) + F), 0.5 * (np.roll(F, self.n) + F)
            for q, Pq, acc, Iq in ((u, Pu, au, Iu), (v, Pv, av, Iv)):
                c_in = self._carry(q, sig, 0.0, Iq, md, rate=True)
                Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
                acc += -(Po * c_out - Pq * c_in) + q * (Po - Pq)
        return au / mu0, av / mv0

    def initial(self, ratio):
        from cases.r0_shear import Shear
        ex = Shear(n=(1, max(self.n, 0)), U=(UX, UY), rho=(1.0, 1.0 / ratio), mu=(self.mu, self.mu))
        d0 = self.a * self.h
        zu, zv = (self.m + 0.5 * self.n) * self.h - d0, (self.m + 0.5) * self.h - d0
        s = math.sqrt(1.0 + self.n**2)
        x = np.concatenate([-self.n / s * np.asarray(ex.w_at(zu, 0.0)), 1.0 / s * np.asarray(ex.w_at(zv, 0.0))])
        x, _ = self.stage(x, d0, 1e-9)
        return x

    def runN(self, form, k, tmode, x0):
        ns = 37 * 2**k
        tau = self.tau0 / 2**k
        x, d = x0.copy(), self.a * self.h
        self.count = 0
        for _ in range(ns):
            x, d = self.step(form, x, d, tau, tmode)
        return x, d


def diffsN(N, ratio, n, kappa, a, tmode="KAf", ks=KS, form="P1c"):
    L = LatN(N, ratio, n, kappa, a)
    x0 = L.initial(ratio)
    xs = [L.runN(form, k, tmode, x0) for k in ks]
    reg = dict(L.regions(xs[0][1]))
    Mv = np.concatenate(L.face_rho(L.cell_rho(xs[0][1])))
    out = {name: [float(np.sqrt(np.mean((xs[i][0] - xs[i + 1][0])[mk] ** 2))) if mk.any() else float("nan") for i in range(len(ks) - 1)] for name, mk in reg.items()}
    out["全体（質量）"] = [float(np.sqrt((Mv * (xs[i][0] - xs[i + 1][0]) ** 2).sum() / Mv.sum())) for i in range(len(ks) - 1)]
    return out


def ratios(d):
    return [d[i] / d[i + 1] for i in range(len(d) - 1)]


def tools():
    ok = {}
    L2, L0 = LatN(32, 1000.0, 2), M.Lattice(32, 1000.0)
    x0 = L0.initial(1000.0)
    w1 = 0.0
    for d, tau in ((0.0, M.T_PER / M.M0), (0.1234, M.T_PER / (2 * M.M0))):
        ya, _ = L0.step("P1c", x0, d, tau, "KA1")
        L2.count = 0
        yb, _ = M.Lattice.step(L2, "P1c", x0, d, tau, "KA1") if False else L2.step("P1c", x0, d, tau, "KA1")
        w1 = max(w1, float(np.abs(ya - yb).max()))
    ok["T1"] = w1 <= 1e-12
    print("(T1) n = 2 の 1 ステップと、順 53 の模型の 1 ステップの差 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    w2, pos = 0.0, True
    rng = np.random.default_rng(5)
    for n, kap in ((0, 0.0), (0, 1.0), (0, 0.2), (1, 0.0), (2, 0.0), (3, 0.0)):
        L = LatN(32, 1000.0, n, kap)
        for d, tau in ((0.0, L.tau0), (0.0123, L.tau0), (0.31, L.tau0 / 8)):
            rc0 = L.cell_rho(d)
            Cx, dzx, _ = L._geo(tau, 0)
            Fx = Cx * L.flux_x(d, dzx)
            rc1 = rc0 + Fx - np.roll(Fx, -1)
            w2 = max(w2, float(np.abs(rc1 - L.cell_rho(d + dzx)).max()))
            Cy, dzy, sg = L._geo(tau, 1)
            Fy = Cy * L.flux_y(d + dzx, dzy)
            rc2 = rc1 + Fy - np.roll(Fy, -sg)
            w2 = max(w2, float(np.abs(rc2 - L.cell_rho(d + dzx + dzy)).max()))
            pos = pos and bool((rc0 - np.roll(Fx, -1) >= -1e-15).all())
            u, v = rng.standard_normal(32), rng.standard_normal(32)
            mu0, mv0 = L.face_rho(rc0)
            L.count = 0
            one = L.transport(np.ones(32), np.ones(32), d, tau, "KA1")
            L.count = 0
            u1, v1, d1 = L.transport(u, v, d, tau, "KA1")
            mu1, mv1 = L.face_rho(L.cell_rho(d1))
            w2 = max(w2, float(np.abs(one[0] - 1).max()), float(np.abs(one[1] - 1).max()), abs(float((mu1 * u1).sum() - (mu0 * u).sum())), abs(float((mv1 * v1).sum() - (mv0 * v).sum())))
    ok["T2"] = w2 <= 1e-12 and pos
    print("(T2) 幾何・保存の食い違いの最大（6 通りの (n, κ)）%.1e、流出 ≤ 質量 %s  %s" % (w2, pos, "当たり" if ok["T2"] else "外れ"))
    r3 = {n: ratios(diffsN(32, 1.0, n, 0.0, 0.3, ks=(0, 1, 2, 3))["全体（質量）"]) for n in (0, 1, 2, 3)}
    ok["T3"] = all(3.6 <= x <= 4.4 for v in r3.values() for x in v)
    print("(T3) 密度比 1・P1c・KAf の比：%s  %s" % ("、".join("n = %d：%s" % (n, "・".join("%.2f" % x for x in v)) for n, v in r3.items()), "当たり" if ok["T3"] else "外れ"))
    r5 = ratios(diffsN(32, 1.0, 0, 0.0, 0.3, tmode="KA1", ks=(0, 1, 2, 3))["全体（質量）"])
    ok["S1 感度"] = all(x <= 3.0 for x in r5)
    print("(S1 感度) 密度比 1・n = 0：輸送を KA1 に替えた時の比 %s  %s" % ("・".join("%.2f" % x for x in r5), "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for n, kap in ((0, 0.0), (0, 1.0), (1, 0.0), (3, 0.0)):
        d = diffsN(16, 100.0, n, kap, 0.3, ks=(0, 1))
        fin = fin and all(math.isfinite(v[0]) or k != "全体（質量）" for k, v in d.items())
    ok["T4"] = bool(fin)
    print("(T4) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def _show(tag, d):
    print("(%s) %s" % (tag, " ｜ ".join("%s 比 %s" % (k, "・".join("%.2f" % x for x in ratios(v))) for k, v in d.items())) + " ｜ 全体の差（k = 0 → 1、5 → 6）%.2e・%.2e" % (d["全体（質量）"][0], d["全体（質量）"][-1]))


def part_a():
    """格子にそろった界面（n = 0、κ = 0）：密度比 1000（M1）と 10（M3）。"""
    res = {"M1": True, "M3": True}
    for a in POS:
        d = diffsN(64, 1000.0, 0, 0.0, a)
        _show("A：n = 0、密度比 1000、a = %.1f" % a, d)
        res["M1"] = res["M1"] and all(x <= 2.6 for x in ratios(d["全体（質量）"])[0:3])
        d = diffsN(64, 10.0, 0, 0.0, a)
        _show("A：n = 0、密度比 10、a = %.1f" % a, d)
        res["M3"] = res["M3"] and all(x >= 3.4 for x in ratios(d["全体（質量）"])[2:5])
    return res


def part_b():
    """斜め（n = 1・2・3）、密度比 1000（M2）。"""
    res = {"M2": True}
    for n in (1, 2, 3):
        for a in POS:
            d = diffsN(64, 1000.0, n, 0.0, a)
            _show("B：n = %d、密度比 1000、a = %.1f" % (n, a), d)
            res["M2"] = res["M2"] and all(3.2 <= x <= 4.6 for x in ratios(d["重い相の内部"])[3:5])
    return res


def part_c():
    """対照：n = 0 のまま、質量の立ち上がりをなめらかに（M4）。κ = 0.2・0.05 は記録だけ。"""
    res = {}
    d0 = diffsN(64, 1000.0, 0, 0.0, 0.3)
    _show("C：n = 0、κ = 0、密度比 1000、a = 0.3", d0)
    d1 = diffsN(64, 1000.0, 0, 1.0, 0.3)
    _show("C：n = 0、κ = 1、密度比 1000、a = 0.3", d1)
    res["M4"] = all(x >= 3.0 for x in ratios(d1["全体（質量）"])[3:5]) and all(x <= 2.8 for x in ratios(d0["全体（質量）"])[3:5])
    for kap in (0.2, 0.05):
        _show("C（記録だけ）：n = 0、κ = %g、密度比 1000、a = 0.3" % kap, diffsN(64, 1000.0, 0, kap, 0.3))
    return res


def part_d():
    """記録だけ：斜め・密度比 10、試作の形の輸送（KA1）での n = 0・2。"""
    for n in (1, 2, 3):
        _show("D（記録だけ）：n = %d、密度比 10、a = 0.3" % n, diffsN(64, 10.0, n, 0.0, 0.3))
    for n in (0, 2):
        _show("D（記録だけ）：n = %d、密度比 1000、a = 0.3、輸送 KA1" % n, diffsN(64, 1000.0, n, 0.0, 0.3, tmode="KA1"))
    return {}


def main():
    parts = {"A": part_a, "B": part_b, "C": part_c, "D": part_d}
    sel = [a for a in sys.argv[1:] if a in parts] or list(parts)
    res = {}
    for name in sel:
        res.update(parts[name]())
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in res.items()))


if __name__ == "__main__":
    from _template import entry2
    entry2(tools, main, PRED, __file__)
