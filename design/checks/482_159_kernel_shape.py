"""#482 自選 順 159（7527086638。行：G2）：形 P が「圧力の力は、ステップの間 一定」と置く事の代償の、厳密な式（核の形の補題）。#518 の 125 節。門つき（`_template.entry12`）。
**方式（同一性）**：89〜99 節と同じ、流束を止めた 1 ステップの、制御体積ごとの局所の閉じた解と、拘束（離散の発散 0）つきの時間の形 P（格子・質量・発散は、試作では MAC・VOF の物：
  CCD ではなく、CCD から導いた作用素でもない）。この台本は、**乱数の小さい拘束つきの系**（制御体積 8 つ・拘束 3 つ）と、制御体積 1 つの式だけ。模型（N = 32）・試作は流さない。新しい時間の形・解き方は無い。
式（125.1 節）：制御体積 1 つ（`a = F_in/m₀`、`b = F_out/m₀`、`s = a − b`、`m(θ) = m₀(1 + sθ)`、力 `π(θ)`）で
  `⟨u⟩ = W u₀ + (1 − W) c − (1/m₀) ∫₀¹ κ(σ) π(σ) dσ`、**`κ(σ) = (1/b)[1 − ((1 + sσ)/(1 + s))^{b/s}]`**、`∫κ = m₀ X`。核の形 `κ̂ = κ/∫κ`。
補題 159-1：拘束つきで、圧力を時刻ごとに解いた形の時間平均と、形 P の渡す値の差は **`d = −Π_X X ∫₀¹ (𝒦̂(σ) − κ̂_ref(σ) I) π(σ) dσ`**（`Π_X = Z(ZᵀX⁻¹Z)⁻¹ZᵀX⁻¹`、κ̂_ref は任意）。
道具の行（`--tools`）
  (K1) 制御体積 1 つ：RK4（4000 段）の時間平均 − 核の式（相対）≤ 1e-8（満ちる側・空く側・a = b・出るだけ、力は 1 次式 + 余弦）。
  (K2) 既知の答え：`∫κ ÷ m₀` と W が、台本 `482_127` の係数の関数（`coef`）と ≤ 1e-9（Simpson の積分の誤差の分。初めに 1e-12 と置いて外れた：2.5e-12）。a・b → 0 で `κ̂ → 2(1 − σ)`（a = b = 1e-4 で、差の最大 ≤ 1e-3）。
  (S1 感度) 補題の物差しが、違う式を見る：`Π_X` を外した式は、測った d と 1e-2 以上（相対）違う。
見込み：下の PRED（補題からの堅い行 2 本）。大きさ・次数の見込みは無い（測るだけの行）。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

_spec = importlib.util.spec_from_file_location("p147", os.path.join(_here, "482_147_p_step_solvable.py"))
P147 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P147)
P127 = P147.P127
TY = "流束を止めた 1 ステップの、乱数の小さい拘束つきの系（制御体積 8・拘束 3。入る値は与えた定数）"
FIX = {"系": "制御体積 8・拘束 3（乱数の行列）", "質量": "1〜1e3（対数で一様）", "入る値": "与えた定数（ステップの間 一定）", "積分": "RK4 4000 段・Simpson", "始めの値": "拘束を満たす乱数"}
NQ = 4000


def kappa(a, b, sig):
    """核 `κ(σ) = (1/b)[1 − ((1 + sσ)/(1 + s))^{b/s}]`（桁落ちしない書き方。b → 0・s → 0 の極限を含む）。"""
    s = a - b
    if abs(s) > 1e-10:
        ex = (b / s) * (np.log1p(s * sig) - math.log1p(s)) if b != 0 else None
        if b == 0:
            return (math.log1p(s) - np.log1p(s * sig)) / s
    else:
        ex = -b * (1.0 - sig)
        if b == 0:
            return 1.0 - sig
    return -np.expm1(ex) / b


def simpson(y, h):
    return h / 3.0 * (y[0] + y[-1] + 4.0 * y[1:-1:2].sum(axis=0) + 2.0 * y[2:-1:2].sum(axis=0))


SIG = np.linspace(0.0, 1.0, NQ + 1)


def khat(a, b):
    k = kappa(a, b, SIG)
    return k / simpson(k, 1.0 / NQ), simpson(k, 1.0 / NQ)


def scalar_avg(m0, a, b, u0, c, pi):
    """制御体積 1 つ：`m(θ)u′ = F_in(c − u) − π(θ)` を RK4 で。返す：(時間平均〔Simpson〕, 核の式)。pi：θ の関数。"""
    s = a - b
    f = lambda th, u: (m0 * a * (c - u) - pi(th)) / (m0 * (1.0 + s * th))        # noqa: E731
    h = 1.0 / NQ
    us = np.empty(NQ + 1)
    u = u0
    us[0] = u
    for k in range(NQ):
        th = k * h
        k1 = f(th, u)
        k2 = f(th + h / 2, u + h / 2 * k1)
        k3 = f(th + h / 2, u + h / 2 * k2)
        k4 = f(th + h, u + h * k3)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        us[k + 1] = u
    avg = simpson(us, h)
    kap = kappa(a, b, SIG)
    W = 1.0 - a * simpson(kap, h)                                                 # a = 0（出るだけ）なら W = 1：入る値は効かない
    form = W * u0 + (1.0 - W) * c - simpson(kap * np.array([pi(t) for t in SIG]), h) / m0
    return avg, form


class Sys:
    """乱数の拘束つきの系。equal = True：全ての制御体積で (a, b) が同じ（質量は違う）。scale：a・b の大きさの倍率。"""

    def __init__(self, seed, equal=False, scale=1.0, n=8, nc=3):
        rng = np.random.default_rng(seed)
        self.n = n
        self.m0 = 10.0 ** rng.uniform(0, 3, n)
        if equal:
            a = np.full(n, scale * 10.0 ** rng.uniform(-1, 1))
            b = np.full(n, a[0] * rng.uniform(0.1, 0.9))
        else:
            a = scale * 10.0 ** rng.uniform(-1.5, 1.5, n)
            b = a * rng.uniform(0.0, 1.5, n)
            b = np.minimum(b, a + 0.9)                                           # 終わりの質量が正（1 + a − b ≥ 0.1）
        self.a, self.b = a, b
        D = rng.standard_normal((nc, n))
        self.Z = np.linalg.svd(D)[2][nc:].T                                       # 拘束の零空間（n × (n − nc)）
        self.c = rng.standard_normal(n)
        self.u0 = self.Z @ rng.standard_normal(n - nc)
        ks = [khat(a[i], b[i]) for i in range(n)]
        self.Kh = np.array([k[0] for k in ks]).T                                  # (NQ + 1, n)：核の形
        self.X = np.array([k[1] for k in ks]) / self.m0
        self.W = np.where(a > 0, 1.0 - a * self.X * self.m0, 1.0)

    def resolved(self):
        """圧力を時刻ごとに解いた形：`u = Zy`、`ZᵀM(θ)Z y′ = Zᵀ F_in (c − u)`。返す：(⟨u⟩, π(σ) の表〔(NQ + 1, n)〕)。"""
        Z, m0, a, b, c = self.Z, self.m0, self.a, self.b, self.c
        Fin = m0 * a

        def rhs(th, y):
            M = m0 * (1.0 + (a - b) * th)
            u = Z @ y
            g = Fin * (c - u)
            yd = np.linalg.solve((Z.T * M[None, :]) @ Z, Z.T @ g)
            return yd, g - M * (Z @ yd)

        h = 1.0 / NQ
        y = np.linalg.lstsq(Z, self.u0, rcond=None)[0]
        us = np.empty((NQ + 1, self.n))
        ps = np.empty((NQ + 1, self.n))
        for k in range(NQ + 1):
            th = k * h
            k1, p = rhs(th, y)
            us[k], ps[k] = Z @ y, p
            if k == NQ:
                break
            k2 = rhs(th + h / 2, y + h / 2 * k1)[0]
            k3 = rhs(th + h / 2, y + h / 2 * k2)[0]
            k4 = rhs(th + h, y + h * k3)[0]
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return simpson(us, h), ps

    def form_p(self):
        b0 = (1.0 - self.W) * self.c + self.W * self.u0
        Z = self.Z
        return Z @ np.linalg.solve((Z.T / self.X[None, :]) @ Z, Z.T @ (b0 / self.X))

    def lemma(self, ps, proj=True):
        """`−Π_X X ∫ (𝒦̂ − κ̂_ref I) π dσ`、κ̂_ref ＝ 制御体積 0 の形。proj = False：`Π_X` を外した式（感度の行）。"""
        g = self.X * simpson((self.Kh - self.Kh[:, [0]]) * ps, 1.0 / NQ)
        if not proj:
            return -g
        Z = self.Z
        return -Z @ np.linalg.solve((Z.T / self.X[None, :]) @ Z, Z.T @ (g / self.X))


TOOLS = {
    "K1": {"長さ": "該当しない：制御体積 1 つ"},
    "K2": {"長さ": "該当しない：係数の式"},
    "S1 感度": {"長さ": "該当しない：既知の違反"},
}

PRED = {
    "Z0（補題 159-1：証明）圧力を時刻ごとに解いた形の時間平均 − 形 P の渡す値 ＝ `−Π_X X ∫ (𝒦̂ − κ̂_ref I) π dσ`": {
        "線": "乱数の系 20 組（a は 0.03〜30、b は 0〜1.5a）：`‖d_測 − d_式‖ ÷ ‖d_測‖` ≤ 1e-6（RK4 4000 段と Simpson の誤差を見込む）",
        "見積もり": "125.1 節の証明（核の表示と、`Π_X X w = 0`〔w が拘束の空間に直交〕）",
        "感度": "S1 感度",
        "時刻": "該当しない：1 ステップ",
        "退化": "無い（終わりの質量は、始めの 0.1 倍以上）",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"種": list(range(20))},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、補題（証明）"},
        "参照": "無い：2 つの式の差（参照の解を使わない。時間の積分の細かさは道具の行 K1 で見た 4000 段）",
        "切り方": "無い：全ての制御体積で読む（切らない）",
    },
    "T1（補題 159-1 の系：証明）全ての制御体積で (a, b) が同じなら、圧力の時間の形は、渡す値に効かない（d = 0）": {
        "線": "(a, b) が全ての制御体積で同じ乱数の系 20 組（質量は違う。a は 0.1〜10）：`‖d_測‖ ÷ ‖⟨u⟩‖` ≤ 1e-9",
        "見積もり": "核の形が同じなら `∫ κ̂ π dσ` は拘束の空間に直交し、`Π_X X` が消す",
        "感度": "S1 感度",
        "時刻": "該当しない：1 ステップ",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"種": list(range(20))},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、補題（証明）"},
        "参照": "無い：2 つの形の差（参照の解を使わない）",
        "切り方": "無い：全ての制御体積で読む（切らない）",
    },
}


def tools():
    ok = {}
    pi = lambda th: 0.7 - 1.3 * th + 0.4 * math.cos(3.0 * th)                       # noqa: E731
    worst = 0.0
    for (a, b) in ((5.0, 0.5), (0.3, 1.1), (2.0, 2.0), (0.0, 0.6), (40.0, 1.0), (1e-3, 1e-3)):
        av, fm = scalar_avg(3.0, a, b, 0.8, -0.4, pi)
        worst = max(worst, abs(av - fm) / abs(av))
    ok["K1"] = worst <= 1e-8
    print("(K1) 制御体積 1 つ：RK4 の時間平均 − 核の式（相対。6 組の最大）%.1e  %s" % (worst, "当たり" if ok["K1"] else "外れ"))
    d2 = 0.0
    for (a, b) in ((5.0, 0.5), (0.3, 1.1), (2.0, 2.0), (40.0, 1.0)):
        m0 = 3.0
        W, _W2, X = P127.coef(np.array([m0]), np.array([m0 * (1 + a - b)]), np.array([m0 * a]), np.array([m0 * b]))
        kh, tot = khat(a, b)
        d2 = max(d2, abs(tot / m0 - float(X[0])) / float(X[0]), abs((1.0 - a * tot) - float(W[0])))
    k0 = khat(1e-4, 1e-4)[0]
    d3 = float(np.abs(k0 - 2.0 * (1.0 - SIG)).max())
    ok["K2"] = d2 <= 1e-9 and d3 <= 1e-3                                           # 線 1e-9：Simpson（4000 区間）の誤差 (a h)⁴/180 は、a = 40 で 6e-11
    print("(K2) `∫κ ÷ m₀`・W − 台本 `482_127` の係数の関数（4 組の最大）%.1e。a = b = 1e-4 の `κ̂ − 2(1 − σ)` の最大 %.1e  %s" % (d2, d3, "当たり" if ok["K2"] else "外れ"))
    sy = Sys(0)
    avg, ps = sy.resolved()
    d = avg - sy.form_p()
    e_ok = float(np.linalg.norm(d - sy.lemma(ps)) / np.linalg.norm(d))
    e_bad = float(np.linalg.norm(d - sy.lemma(ps, proj=False)) / np.linalg.norm(d))
    ok["S1 感度"] = e_bad > 1e-2
    print("(S1 感度) 乱数の系（種 0）：補題の式との差（相対）%.1e、`Π_X` を外した式との差 %.1e（違う式を見る）  %s" % (e_ok, e_bad, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    res = {}
    worst, dmin = 0.0, np.inf
    for sd in range(20):
        sy = Sys(sd)
        avg, ps = sy.resolved()
        d = avg - sy.form_p()
        worst = max(worst, float(np.linalg.norm(d - sy.lemma(ps)) / np.linalg.norm(d)))
        dmin = min(dmin, float(np.linalg.norm(d) / np.linalg.norm(avg)))
    res[keys[0]] = worst <= 1e-6
    print("    乱数の系 20 組：`‖d_測 − d_式‖ ÷ ‖d_測‖` の最大 %.1e（`‖d_測‖ ÷ ‖⟨u⟩‖` の最小 %.1e：d は 0 でない）" % (worst, dmin))
    print("Z0：補題 159-1  %s" % ("当たり" if res[keys[0]] else "外れ"))
    worst = 0.0
    for sd in range(20):
        sy = Sys(100 + sd, equal=True)
        avg, _ps = sy.resolved()
        worst = max(worst, float(np.linalg.norm(avg - sy.form_p()) / np.linalg.norm(avg)))
    res[keys[1]] = worst <= 1e-9
    print("    (a, b) が全ての制御体積で同じ系 20 組：`‖d_測‖ ÷ ‖⟨u⟩‖` の最大 %.1e" % worst)
    print("T1：核の形が同じなら d = 0  %s" % ("当たり" if res[keys[1]] else "外れ"))
    return res


def measure_shape():
    """測るだけ：核の形の違いの大きさ `‖κ̂_{a,b} − κ̂_{0,0}‖_{L¹}`（κ̂_{0,0} = 2(1 − σ)）。a（b = 0・b = a/2・b = a）。"""
    ref = 2.0 * (1.0 - SIG)
    for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1e3, 1e4):
        row = []
        for bf in (0.0, 0.5, 1.0):
            row.append(simpson(np.abs(khat(a, bf * a)[0] - ref), 1.0 / NQ))
        print("    a = %-7g：b = 0 %.4e｜b = a/2 %.4e｜b = a %.4e｜b = 0 の値 ÷ a %.4f" % (a, row[0], row[1], row[2], row[0] / a), flush=True)


def measure_scale():
    """測るだけ：a・b の大きさの倍率 scale を変えた時の `‖d‖ ÷ ‖⟨u⟩‖`（乱数の系 10 組の中央値。同じ種で、a・b だけを倍にする）。"""
    for sc in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
        v = []
        for sd in range(10):
            sy = Sys(200 + sd, scale=sc)
            avg, _ps = sy.resolved()
            v.append(float(np.linalg.norm(avg - sy.form_p()) / np.linalg.norm(avg)))
        print("    倍率 %-5g：`‖d‖ ÷ ‖⟨u⟩‖` の中央値 %.4e・最大 %.4e" % (sc, float(np.median(v)), float(np.max(v))), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"shape": measure_shape, "scale": measure_scale}, PRED, TOOLS, __file__)
