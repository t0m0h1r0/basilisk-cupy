"""#482（B の #145 7466913647 の決め 4。行：G2・G7。項目にしない定型）：(c) の本（界面の在る並進：試作）の、(c-1) 形 P・(c-2) 帯だけの小区間の圧力（形 Ploc）の仕様の数。#518 の 94 節。門つき（`_template.entry10`）。
**模型の数で、試作の本の値ではない。採用の提案ではない。凍結した形（時間の重みを含む）には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物：**CCD ではない**。
配置（升目：B の #145 7462875118・7463296075）：Y7 の型（帯の幅 N/4・`U = (1, 0)`・周期・平らな帯）、N = 32、波数 4、提供側の値。
  擾乱 2 つ（L：縁の近く、S：滑らか）× 帯の位置 2 つ（a = 0：質量の折れはステップの境だけ／a = 2/3：縁がステップの途中で面を越える。位相は 1/3・2/3 が交互）× 密度比 10・100・1e3。
  刻み C = 1/4・1/8・1/16・1/32。比 2 つ（(1/4→1/8→1/16)・(1/8→1/16→1/32)）。a = 2/3 は、2 つの比の相乗平均で読む（B の決め）。
形
  P（主：(c-1)）：90 節。ステップの質量 `m₀`・`m₁` と、ステップの流束 F（どちらも VOF の輸送の量）だけを使う。
  Ploc(q, w)（腕：(c-2)）：93 節の形を、**小区間の質量・流束を、VOF を Δt/q ずつ進めた量から取る**形に一般化した物（この台本の `p_loc_g`）。
    帯 B ＝ そのステップの間に体積率が変わるセルから ±w 個。入る値は、上流の制御体積の「流束で重みを付けた時間平均」`c = Σ_j F_j v_j ÷ Σ_j F_j`（小区間ごとに流束が違う時の、保存の為の形。
    流束の率が一定なら、ふつうの時間平均と同じ）。外の圧力の拘束は、ふつうの時間平均 `⟨u⟩ = (1/q)Σ v_j` に置く。q = 8・w = 2。
  (A1m)（対照）：#507 の形（`BandF.step(…, "A1m")`）。基準（対照）：P1c × K-A（`Mode(…, carry="KA").build().Lc`。測るだけの行）。
道具の行（`--tools`）
  (K1) 一般化した形の既知の答え：a = 0 で、`p_loc_g`（小区間の量を細かい刻みの VOF から）＝ `482_129` の `p_loc`（1 次の内挿）（密度比 100・C = 1/4・q = 4・w = 2・全てのステップ：差 ≤ 丸めの線 × q）。
       q = 1・帯 ＝ 空で、形 P に一致。
  (K2) ずれた帯（a = 2/3）の作り：1 セル進んだ後の体積率が、始めの体積率を 1 セルずらした物（≤ 1e-12）。細かい刻みの流束の和 ＝ 粗い刻みの流束（相対 ≤ 1e-10）、質量も一致（≤ 1e-12）。
       縁がステップの途中で面を越えるステップが在る（C = 1/4：体積率が変わるセルが 2 つの縁の合計で 3 個以上のステップ）。
  (K3) 87.1 節の記録の再現（(A1m)・a = 2/3・密度比 10・C = 1/2 → 1/16）：擾乱 S 3.45・4.03、擾乱 L 5.11・3.12 と ±0.01（この台本の流束は質量の差から、87 節は提供側の輸送の行列から：別の読み方）。
  (K4) 形 Ploc(8, 2)・a = 2/3 の作り：`D_外⟨u⟩`・`D u₁` の残り ≤ 1e-9、u の線の一様な場の像 − 1・u の線の運動量の和の残り ≤ 丸めの線 × q（密度比 100・C = 1/4・全てのステップ）。
  (S1 感度)・(S2 感度)：`482_128` と同じ。
  (M0) 最小の組（印字）：密度比 10・100 の 8 升目（擾乱 2 × 位置 2 × 密度比 2）。形 P・(A1m)・Ploc(8, 2) の比と逐次の差。
見込み：下の PRED。**段 1（このコミット）は、補題の見込み V0 だけ。密度比 1e3 の升目の見込みは、M0（密度比 10・100）の後に、段 2 で足して固定する。**
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10, rlab  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P129 = _load("p129", "482_129_cost_and_local.py")
P128, P127, P125 = P129.P128, P129.P127, P129.P125
P74 = P125.P74
tol, coef, CP = P127.tol, P127.coef, P127.CP
A23 = 2.0 / 3.0
QL, WL = 8, 2                                                              # (c-2) の小区間の数と、帯の幅
TY = "帯の並進の模型（拘束つき・提供側。形 P と、帯だけの小区間の圧力の形 Ploc。帯の位置 a = 0・2/3）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・平らな帯）", "格子": "N = 32（固定）", "波数": "m = 4", "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形（L・S）",
       "読む時刻": "帯が 1 セル進んだ時刻", "刻み": "C = 1/4〜1/32"}

TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K2": {"長さ": "N = 32、密度比 100、a = 2/3、C = 1/4・1/16、全てのステップ"},
    "K3": {"長さ": "N = 32、密度比 10、a = 2/3、C = 1/2〜1/16、1 セル"},
    "K4": {"長さ": "N = 32、密度比 100、a = 2/3、C = 1/4、全てのステップ"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "N = 32、密度比 10・100、C = 1/4〜1/32（印字だけ）"},
}

PRED = {
    "V0（補題 127-1・129-1 の、流束が小区間ごとに違う時の形）形 P・Ploc(8, 2) の 1 ステップは、縁がステップの途中で面を越える配置（a = 2/3）でも、質量のノルムを増やさない": {
        "線": "N = 32・a = 2/3・密度比 1e2・1e3・1e6、C = 1/4・1/16、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` の q 倍以下（形 P は q = 1、形 Ploc は q = 8）",
        "見積もり": "形 P は、ステップの `m₀`・`m₁`・F だけで式が決まる：補題 127-1 は、その式の性質（流束の率が本当に一定かには依らない）。形 Ploc：小区間ごとに補題 126-2 の収支。"
                    "入る値を「流束で重みを付けた時間平均」にすると、入るエネルギー `(Σ_j F_j) c²` と、出るエネルギー `Σ_j F_j⟨u²⟩_j` の差は、重みつきの Jensen で 0 以下（94.1 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 帯の位置="a = 2/3", 形="P・Ploc(8, 2)"),
        "軸": {"密度比": [1e2, 1e6]},
        "最小": {TY: "該当しない：見積もりではなく、補題（収支の式）"},
    },
}


# ---------------------------------------------------------------- 帯（位置のずれつき）
class BandA(P125.BandF):
    """`BandF`（質量は試作から、流束は質量の差の積み上げから）に、帯の位置のずれ a（セルの単位）を足す。"""

    def __init__(self, n, ratio, m, C, a=0.0):
        super().__init__(n, ratio, m, C)
        self.a = a
        if a != 0.0:
            md = self.md
            i = np.arange(n)
            col = np.clip(np.minimum(i + 1.0, 3 * n / 8 + a) - np.maximum(i + 0.0, n / 8 + a), 0.0, 1.0)
            one, zero = np.ones((n, n)), np.zeros((n, n))
            md.f = [col[:, None] * np.ones((n, n))]
            for _ in range(md.ncyc):
                f1, _, _ = md.T.step(md.f[-1], one.copy(), zero.copy(), one.copy(), zero.copy(), md.dt)
                md.f.append(np.asarray(f1, float))
            self._m = {}

    def shift_err(self):
        return float(np.abs(self.md.f[self.nc] - np.roll(self.md.f[0], 1, axis=0)).max())

    def changed(self, k):
        """ステップ k の間に体積率が変わるセル（x の番号の印）。"""
        return np.abs(self.md.f[k + 1][:, 0] - self.md.f[k][:, 0]) > 1e-12


_BA = {}


def getA(ratio, C, a=0.0, n=32, m=4):
    key = (ratio, C, a)
    if key not in _BA:
        if len(_BA) > 80:
            _BA.clear()
        _BA[key] = BandA(n, ratio, m, C, a)
    return _BA[key]


def band_rows_g(B, k, w):
    n = B.n
    ch = B.changed(k)
    mk = np.zeros(n, bool)
    for e in np.nonzero(ch)[0]:
        for j in range(-w, w + 1):
            mk[(e + j) % n] = True
    return np.tile(mk, 2)


def p_loc_g(B, Bq, k, q, w, info=None):
    """形 Ploc(q, w)：小区間の質量・流束を、細かい刻みの帯 Bq（C/q）から取る。w < 0：帯は空。返す T（u₁ = T u₀）。"""
    n, nz, Z, D = B.n, 4 * B.n, B.Z, B.D
    R = np.kron(np.eye(4), np.roll(np.eye(n), 1, axis=0))
    ms = [Bq.mass(k * q + j) for j in range(q + 1)]
    Fs = [Bq.flux(k * q + j) for j in range(q)]
    Fins = [R @ F for F in Fs]
    Fin_tot = sum(Fins)
    rows = band_rows_g(B, k, w) if w >= 0 else np.zeros(2 * n, bool)
    DB, Do = D[rows], D[~rows]
    ZB = null_space(DB) if DB.shape[0] else np.eye(nz)
    I = np.eye(nz)
    Uu, Uc, Uf = I.copy(), np.zeros((nz, nz)), np.zeros((nz, nz))
    Au, Ac, Af = (np.zeros((nz, nz)) for _ in range(3))                   # ふつうの時間平均 ⟨u⟩
    Bu, Bc, Bf = (np.zeros((nz, nz)) for _ in range(3))                   # 流束の重みつきの和 Σ_j F_j v_j
    for j in range(q):
        W, _W2, X = coef(ms[j], ms[j + 1], Fins[j], Fs[j])
        K = (ZB.T / X[None, :]) @ ZB
        Yu = np.linalg.solve(K, ZB.T * (W / X)[None, :])
        Yc = np.linalg.solve(K, ZB.T * ((1.0 - W) / X)[None, :])
        Yf = -np.linalg.solve(K, ZB.T) / q
        Vu, Vc, Vf = ZB @ Yu @ Uu, ZB @ (Yu @ Uc + Yc), ZB @ (Yu @ Uf + Yf)
        Au, Ac, Af = Au + Vu / q, Ac + Vc / q, Af + Vf / q
        Bu, Bc, Bf = Bu + Fs[j][:, None] * Vu, Bc + Fs[j][:, None] * Vc, Bf + Fs[j][:, None] * Vf
        Pj = ZB @ np.linalg.solve((ZB.T * ms[j + 1][None, :]) @ ZB, ZB.T)
        Uu, Uc, Uf = (Pj @ (ms[j][:, None] * Uu - Fs[j][:, None] * Vu),
                      Pj @ (ms[j][:, None] * Uc + np.diag(Fins[j]) - Fs[j][:, None] * Vc),
                      Pj @ (ms[j][:, None] * Uf - Fs[j][:, None] * Vf - I / q))
    Rc = lambda M: (R @ M) / Fin_tot[:, None]                              # noqa: E731  入る値 c = (上流の Σ F_j v_j) ÷ (入る流束の合計)
    Sc = np.linalg.inv(I - Rc(Bc))
    Cu, Cf = Sc @ Rc(Bu), Sc @ Rc(Bf)                                      # c = Cu u₀ + Cf f̄
    Mu, Mf = Au + Ac @ Cu, Af + Ac @ Cf                                    # ⟨u⟩ = Mu u₀ + Mf f̄
    if Do.shape[0]:                                                        # 帯が空の時は、外 ＝ 全てのセル（＝ 形 P の拘束）
        Pb = -np.linalg.lstsq(Do @ Mf @ Do.T, Do @ Mu, rcond=1e-12)[0]
        Fm = Do.T @ Pb
    else:
        Fm = np.zeros((nz, nz))
    Cm = Cu + Cf @ Fm
    uq = Uu + Uc @ Cm + Uf @ Fm
    T = Z @ np.linalg.solve((Z.T * ms[q][None, :]) @ Z, (Z.T * ms[q][None, :]) @ uq)
    if info is not None:
        info["Do_mean"] = Do @ (Mu + Mf @ Fm) if Do.shape[0] else np.zeros((1, nz))
        info["flux_sum_err"] = float(np.abs(sum(Fs) - B.flux(k)).max() / np.abs(B.flux(k)).max())
        info["mass_err"] = float(max(np.abs(ms[0] - B.mass(k)).max(), np.abs(ms[q] - B.mass(k + 1)).max()) / B.mass(k).max())
        info["nband"] = int(rows.sum()) // 2
    return T


def gmap(ratio, C, a, k, form):
    B = getA(ratio, C, a)
    if form == "A1m":
        return B.step(k, 1.0, "A1m", constrained=True)
    if form == "P":
        T = P127.Step(B, k).parts("P")["T"]
    else:
        T = p_loc_g(B, getA(ratio, C / QL, a), k, QL, WL)
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * T / s0[None, :]


_SOL = {}


def march(ratio, C, a, ic, form):
    key = (ratio, C, a, ic, form)
    if key not in _SOL:
        B = getA(ratio, C, a)
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        for k in range(B.nc):
            g = gmap(ratio, C, a, k, form) @ g
        _SOL[key] = B.Sb @ g / n0
    return _SOL[key]


def seqd(ratio, a, ic, form, Cs=CP):
    xs = [march(ratio, C, a, ic, form) for C in Cs]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]


def norm_max(ratio, C, a, form):
    return max(float(np.linalg.norm(gmap(ratio, C, a, k, form), 2)) for k in range(getA(ratio, C, a).nc))


FORMS = (("P", "形 P"), ("A1m", "(A1m)"), ("Ploc", "形 Ploc(%d, %d)" % (QL, WL)))
CELLS = tuple((ic, a) for a in (0.0, A23) for ic in ("L", "S"))


def cell_table(ratio, tag=""):
    """返す：{(ic, a, form): (r1, r2, 相乗平均, 逐次の差)}。"""
    out = {}
    for ic, a in CELLS:
        for form, nm in FORMS:
            d = seqd(ratio, a, ic, form)
            r1, r2 = d[0] / d[1], d[1] / d[2]
            out[(ic, a, form)] = (r1, r2, math.sqrt(r1 * r2), d)
            print("%s密度比 %.0e・擾乱 %s・a = %s・%s：比 %s（相乗平均 %.2f）｜逐次の差 %s"
                  % (tag, ratio, ic, "0" if a == 0 else "2/3", nm, rlab(CP, d), math.sqrt(r1 * r2), "・".join("%.3e" % x for x in d)))
    return out


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    B = getA(100.0, 0.25)
    e1 = e1p = 0.0
    for k in range(B.nc):
        e1 = max(e1, float(np.abs(p_loc_g(B, getA(100.0, 0.25 / 4), k, 4, 2) - P129.p_loc(B, k, 4, 2)).max()))
        e1p = max(e1p, float(np.abs(p_loc_g(B, B, k, 1, -1) - P127.Step(B, k).parts("P")["T"]).max()))
    ok["K1"] = e1 <= 4 * tol(100.0) and e1p <= tol(100.0)
    print("(K1) a = 0：`p_loc_g`（細かい刻みの VOF から）− `482_129` の `p_loc`（q = 4・w = 2）%.1e、q = 1・帯 ＝ 空 − 形 P %.1e  %s" % (e1, e1p, "当たり" if ok["K1"] else "外れ"))

    Ba, Bq = getA(100.0, 0.25, A23), getA(100.0, 0.25 / 4, A23)
    se = max(Ba.shift_err(), Bq.shift_err())
    fe = me = 0.0
    nch = 0
    for k in range(Ba.nc):
        info = {}
        p_loc_g(Ba, Bq, k, 4, 2, info)
        fe, me = max(fe, info["flux_sum_err"]), max(me, info["mass_err"])
        nch = max(nch, int(Ba.changed(k).sum()))
    ok["K2"] = se <= 1e-12 and fe <= 1e-10 and me <= 1e-12 and nch >= 3
    print("(K2) a = 2/3：1 セル進んだ後の体積率のずれ %.1e、細かい刻みの流束の和 − 粗い刻みの流束（相対）%.1e、質量の差 %.1e、体積率が変わるセルの数の最大 %d  %s"
          % (se, fe, me, nch, "当たり" if ok["K2"] else "外れ"))

    CS4 = (0.5, 0.25, 0.125, 0.0625)
    rec = {"S": (3.45, 4.03), "L": (5.11, 3.12)}
    e3, rows = 0.0, []
    for ic, want in rec.items():
        d = seqd(10.0, A23, ic, "A1m", CS4)
        r = (d[0] / d[1], d[1] / d[2])
        e3 = max(e3, abs(r[0] - want[0]), abs(r[1] - want[1]))
        rows.append("%s %.3f・%.3f" % (ic, r[0], r[1]))
    ok["K3"] = e3 <= 0.01
    print("(K3) 87.1 節の記録の再現（(A1m)・a = 2/3・密度比 10・C = 1/2 → 1/16）：%s。記録との差の最大 %.3f  %s" % ("、".join(rows), e3, "当たり" if ok["K3"] else "外れ"))

    Bq8 = getA(100.0, 0.25 / QL, A23)
    r4 = [0.0, 0.0, 0.0]
    n = Ba.n
    nb = 0
    for k in range(Ba.nc):
        info = {}
        T = p_loc_g(Ba, Bq8, k, QL, WL, info)
        nb = max(nb, info["nband"])
        dn = float(np.linalg.norm(Ba.D, 2))
        r4[0] = max(r4[0], float(np.linalg.norm(info["Do_mean"] @ Ba.Z, 2)) / dn, float(np.linalg.norm(Ba.D @ T, 2)) / dn)
        m0_, m1_ = Ba.mass(k), Ba.mass(k + 1)
        for b in range(2):
            one = np.zeros(4 * n)
            one[b * n:(b + 1) * n] = 1.0
            r4[1] = max(r4[1], float(np.abs(T @ one - one).max()))
            r4[2] = max(r4[2], float(np.abs((m1_ * one) @ T - m0_ * one).max() / m0_.max()))
    ok["K4"] = r4[0] <= 1e-9 and r4[1] <= QL * tol(100.0) and r4[2] <= QL * tol(100.0)
    print("(K4) 形 Ploc(%d, %d)・a = 2/3：`D_外⟨u⟩`・`D u₁` の残り %.1e、u の線の一様な場の像 − 1 %.1e、u の線の運動量の和の残り %.1e（帯のセルの数の最大 %d ÷ 32）  %s"
          % (QL, WL, r4[0], r4[1], r4[2], nb, "当たり" if ok["K4"] else "外れ"))

    d = P127.seq(10.0, "S", "IE", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    nbad = P127.norm_max(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = nbad >= 1e-3
    print("(S2 感度) 質量を入れない射影（既知の違反）・密度比 100・C = 1/4：ノルムの最大 − 1 = %+.3e  %s" % (nbad, "当たり" if ok["S2 感度"] else "外れ"))
    cell_table(10.0, "(M0) ")
    cell_table(100.0, "(M0) ")
    ok["M0"] = True
    return ok


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    hit, rows = True, []
    for ratio in (1e2, 1e3, 1e6):
        wp = max(norm_max(ratio, C, A23, "P") - 1.0 for C in (0.25, 0.0625))
        wl = max(norm_max(ratio, C, A23, "Ploc") - 1.0 for C in (0.25, 0.0625)) / QL
        hit = hit and wp <= tol(ratio) and wl <= tol(ratio)
        rows.append("%.0e：形 P %+.1e・形 Ploc（÷ q）%+.1e（線 %.1e）" % (ratio, wp, wl, tol(ratio)))
    print("V0：a = 2/3（C = 1/4・1/16）の 1 ステップの質量のノルムの最大 − 1：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    return res


if __name__ == "__main__":
    entry10(tools, main, {}, PRED, TOOLS, __file__)
