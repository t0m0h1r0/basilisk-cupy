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
〔足し：#482 の順 161（B の 7528718730 の 1・7528917485。#518 の 129 節）。見込みは足していない：道具の行 2 つと、測るだけの行 `tied`〕
  式（129.1 節）：`G(a, b) := a/(1 − W(a, b))`（形 P の重み `X⁻¹ = F_in/(1 − W) = m₀ G`）。拘束が自由度を 1 つだけ残す系（`Z = z` の 1 列：「結ばれた組」）では、
  形 P：`y_P − y₀ = (c̄ − y₀) a_e/Ḡ`、圧力を時刻ごとに解いた形：`⟨y⟩ − y₀ = (c̄ − y₀) a_e/G(a_e, b_e)`。`a_e = Σ w_i a_i`・`b_e = Σ w_i b_i`・`Ḡ = Σ w_i G(a_i, b_i)`・`w_i = z_i² m_i/Σ z_j² m_j`。
  ＝ 代償は、関数 G の Jensen の差。`G = 2 + (4a − 2b)/3 − (a − 2b)(2a − b)/18 + O(3)`、`a = 2b` の上では `G = 2 + a`（1 次式）。
  (K3) 結ばれた組（乱数 10 組）：台本の一般の式（`form_p`・`resolved`）と、上の閉じた式の差（相対）≤ 1e-8。
  (K4) G の展開：3 次の余り（倍率 0.1 と 0.05 の比が [6.5, 9.5]。4 つの向き）。`a = 2b` の上で `G − (2 + a)` ≤ 1e-11、`b = 2a`（a < 1）の上で `G − 2` ≤ 1e-11。
       〔記録：初めに、余りの比の向きに (0.5, 1.0)（`b = 2a` の線）を入れて外れた（比 −0.22）。その線の上では `W = 1 − a/2` で **G ≡ 2（厳密）**：余りは丸めだけで、比は読めない。
        向きから外し、既知の答えの行（`G − 2` ≤ 1e-11）に替えた。ほかの 4 つの向きの値（7.76・8.03・8.16・7.81）と、線 [6.5, 9.5] は変えていない〕
  (S2 感度) Jensen の差を落とした式（`Ḡ` を `G(a_e, b_e)` に替える）は、形 P の値と 1e-4 以上（相対）違う。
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


def W_fun(a, b):
    """`W(a, b) = [1 − (1 + s)^{−b/s}]/b`（s = a − b。b → 0・s → 0 の極限を含む）。"""
    s = a - b
    if abs(s) < 1e-12:
        return -math.expm1(-b) / b if b > 1e-300 else 1.0
    if b < 1e-300:
        return math.log1p(s) / s
    return -math.expm1(-(b / s) * math.log1p(s)) / b


def G_fun(a, b):
    """`G(a, b) = a/(1 − W(a, b))`（a > 0）。形 P の重み：`F_in/(1 − W) = m₀ G`。"""
    return a / (1.0 - W_fun(a, b))


def G2_fun(a, b):
    """G の 2 次までの展開。"""
    return 2.0 + (4.0 * a - 2.0 * b) / 3.0 - (a - 2.0 * b) * (2.0 * a - b) / 18.0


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


class Tied(Sys):
    """拘束が、自由度を 1 つだけ残す系（`Z = z` の 1 列。z の成分は全て 0 でない）。"""

    def __init__(self, seed, n=4, scale=1.0):
        super().__init__(seed, scale=scale, n=n, nc=n - 1)
        rng = np.random.default_rng(1000 + seed)
        z = rng.uniform(0.3, 1.5, n) * rng.choice([-1.0, 1.0], n)
        self.Z = (z / np.linalg.norm(z))[:, None]
        self.u0 = self.Z[:, 0] * float(rng.standard_normal())

    def closed(self, nogap=False):
        """閉じた式：(形 P の渡す値, 圧力を時刻ごとに解いた形の時間平均)。nogap = True：Jensen の差を落とした式（感度の行）。"""
        z = self.Z[:, 0]
        w = z * z * self.m0
        w = w / w.sum()
        ae, be = float(w @ self.a), float(w @ self.b)
        gbar = float(sum(w[i] * G_fun(self.a[i], self.b[i]) for i in range(self.n)))
        fin = self.m0 * self.a
        y0 = float(z @ self.u0)
        cbar = float(z @ (fin * self.c)) / float((z * z) @ fin)
        ge = G_fun(ae, be)
        return z * (y0 + (cbar - y0) * ae / (ge if nogap else gbar)), z * (y0 + (cbar - y0) * ae / ge)


TOOLS = {
    "K1": {"長さ": "該当しない：制御体積 1 つ"},
    "K3": {"長さ": "該当しない：結ばれた組（制御体積 4・自由度 1）"},
    "K4": {"長さ": "該当しない：関数の展開"},
    "S2 感度": {"長さ": "該当しない：既知の違反"},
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
    eP, eR, eB = 0.0, 0.0, np.inf
    for sd in range(10):
        ty = Tied(sd)
        vP, vR = ty.closed()
        fp, rs = ty.form_p(), ty.resolved()[0]
        eP = max(eP, float(np.linalg.norm(vP - fp) / np.linalg.norm(fp)))
        eR = max(eR, float(np.linalg.norm(vR - rs) / np.linalg.norm(rs)))
        eB = min(eB, float(np.linalg.norm(ty.closed(nogap=True)[0] - fp) / np.linalg.norm(fp)))
    ok["K3"] = eP <= 1e-8 and eR <= 1e-8
    print("(K3) 結ばれた組（乱数 10 組）：閉じた式 − 一般の式（相対の最大）：形 P %.1e、圧力を時刻ごとに解いた形 %.1e  %s" % (eP, eR, "当たり" if ok["K3"] else "外れ"))
    rs_, lin = [], 0.0
    for (a, b) in ((1.0, 0.0), (1.0, 1.0), (0.3, 1.0), (1.0, 0.25)):
        r1 = G_fun(0.1 * a, 0.1 * b) - G2_fun(0.1 * a, 0.1 * b)
        r2 = G_fun(0.05 * a, 0.05 * b) - G2_fun(0.05 * a, 0.05 * b)
        rs_.append(r1 / r2)
    for a in (0.1, 1.0, 10.0, 100.0):
        lin = max(lin, abs(G_fun(a, a / 2.0) - (2.0 + a)) / (2.0 + a))
    lin2 = max(abs(G_fun(a, 2.0 * a) - 2.0) for a in (0.01, 0.1, 0.5, 0.9))
    ok["K4"] = all(6.5 <= r <= 9.5 for r in rs_) and lin <= 1e-11 and lin2 <= 1e-11
    print("(K4) G の 2 次までの展開の余りの比（倍率 0.1 ÷ 0.05。4 つの向き）%s。`a = 2b` の上の `G − (2 + a)`（相対の最大）%.1e、`b = 2a` の上の `G − 2`（最大）%.1e  %s"
          % ("・".join("%.2f" % r for r in rs_), lin, lin2, "当たり" if ok["K4"] else "外れ"))
    ok["S2 感度"] = eB > 1e-4
    print("(S2 感度) 結ばれた組：Jensen の差を落とした式と、形 P の値の差（相対の最小）%.1e（違う式を見る）  %s" % (eB, "当たり" if ok["S2 感度"] else "外れ"))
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


def measure_tied():
    """測るだけ（見込みは置いていない。#482 の順 161：129 節）：結ばれた組（自由度 1）の閉じた式の値。多倍長（30 桁）。
    (1) 符号：G の 2 次の形 `−(a − 2b)(2a − b)/18` は不定：`b = 0` の線の上の 2 つと、`a = b` の線の上の 2 つで、Jensen の差の符号が逆。
    (2) 軽い組（質量 1 の満ち始めの制御体積〔a = A・b = 0〕と、質量 μ の遅い制御体積〔a = b = 1/4〕）：`Ψ(A) = (⟨y⟩_P − ⟨y⟩)/(c̄ − y₀)`。
    (3) 小区間 q：同じ組の 1 ステップを、形 P の小区間 q 個で進めた時の、渡す値（ステップの時間平均）と終わりの値の、厳密な値との差。
    (4) 満ち始めの制御体積が、小区間 k で通る a の列 `a_k = ε/(1 + kε)`（ε = A/q）。"""
    import mpmath as mp
    mp.mp.dps = 30

    def Wm(a, b):
        a, b = mp.mpf(a), mp.mpf(b)
        s = a - b
        if abs(s) < mp.mpf("1e-25"):
            return (1 - mp.e ** (-b)) / b if b != 0 else mp.mpf(1)
        if b == 0:
            return mp.log(1 + s) / s
        return (1 - (1 + s) ** (-b / s)) / b

    def Gm(a, b):
        return mp.mpf(a) / (1 - Wm(a, b))

    def psi(cells):
        """cells：(重み, a, b) の並び。返す：`a_e (1/Ḡ − 1/G(a_e, b_e))`。"""
        ws = sum(mp.mpf(c[0]) for c in cells)
        ae = sum(mp.mpf(c[0]) * c[1] for c in cells) / ws
        be = sum(mp.mpf(c[0]) * c[2] for c in cells) / ws
        gb = sum(mp.mpf(c[0]) * Gm(c[1], c[2]) for c in cells) / ws
        return ae * (1 / gb - 1 / Gm(ae, be))

    print("(1) 符号（重みが同じ 2 つの制御体積。`Ψ = (⟨y⟩_P − ⟨y⟩)/(c̄ − y₀)`。2 次までの式：`(ā/72) Σ w (δa − 2δb)(2δa − δb)`）")
    for e in (0.01, 0.1, 1.0):
        for nm, cl in (("b = 0 の線：(e, 0)・(3e, 0)", [(1, e, 0.0), (1, 3 * e, 0.0)]), ("a = b の線：(e, e)・(3e, 3e)", [(1, e, e), (1, 3 * e, 3 * e)]),
                       ("a = 2b の線：(e, e/2)・(3e, 3e/2)", [(1, e, e / 2), (1, 3 * e, 3 * e / 2)])):
            ab = 2 * e
            sec = (ab / 72) * sum(0.5 * ((c[1] - ab) - 2 * (c[2] - 0.5 * (cl[0][2] + cl[1][2]))) * (2 * (c[1] - ab) - (c[2] - 0.5 * (cl[0][2] + cl[1][2]))) for c in cl)
            print("    e = %-5g %s：Ψ = %+.4e（2 次までの式 %+.4e）" % (e, nm, float(psi(cl)), float(sec)))
    print("(2) 軽い組：満ち始めの制御体積（質量 1・a = A・b = 0）＋ 遅い制御体積（質量 μ・a = b = 1/4）。Ψ(A)")
    for mu in (1.0, 1e3):
        row = []
        for A in (0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0, 1e3, 1e4):
            row.append("%g：%+.3e" % (A, float(psi([(1, A, 0.0), (mu, 0.25, 0.25)]))))
        print("    μ = %g｜%s" % (mu, "｜".join(row)))

    def run(A, mu, q):
        """1 ステップ（y₀ = 0・c̄ = 1）。返す：(形 P の小区間 q 個のステップの時間平均, 終わりの値, 厳密な時間平均, 厳密な終わりの値)。"""
        m = [mp.mpf(1), mp.mpf(mu)]
        F = [mp.mpf(A), mp.mpf(mu) / 4]
        O = [mp.mpf(0), mp.mpf(mu) / 4]
        M0, Fi, Oo = sum(m), sum(F), sum(O)
        ae, be = Fi / M0, Oo / M0
        vex = 1 - Wm(ae, be)
        yex = 1 - (M0 / (M0 + Fi - Oo)) ** (Fi / (Fi - Oo))
        y, tot = mp.mpf(0), mp.mpf(0)
        for _k in range(q):
            M = sum(m)
            den = sum(mi * Gm(Fj / q / mi, Oj / q / mi) for mi, Fj, Oj in zip(m, F, O))
            v = y + (1 - y) * (Fi / q) / den
            y = (M * y + Fi / q - Oo / q * v) / (M + (Fi - Oo) / q)
            m = [mi + (Fj - Oj) / q for mi, Fj, Oj in zip(m, F, O)]
            tot += v
        return tot / q, y, vex, yex

    print("(3) 小区間 q（1 ステップ・y₀ = 0・c̄ = 1）：渡す値の差 `d_q`（形 P の小区間 q 個 − 厳密）｜q を倍にした時の比｜終わりの値の差")
    for A, mu in ((250.0, 1.0), (2500.0, 1.0), (250.0, 1e3)):
        qs = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
        ds, es = [], []
        for q in qs:
            v, y, vex, yex = run(A, mu, q)
            ds.append(v - vex)
            es.append(y - yex)
        print("    A = %g・μ = %g：" % (A, mu))
        print("      d_q %s" % "・".join("%.3e" % float(x) for x in ds))
        print("      比 %s" % "・".join("%.2f" % float(ds[i] / ds[i + 1]) for i in range(len(ds) - 1)))
        print("      終わりの値の差 %s" % "・".join("%.2e" % float(x) for x in es), flush=True)
    print("(4) 満ち始めの制御体積（b = 0）が通る a の列 `a_k = ε/(1 + kε)`（k = 0〜5）")
    for A, q in ((250.0, 1), (250.0, 16), (250.0, 64), (250.0, 1024)):
        e = A / q
        print("    A = %g・q = %d（ε = %g）：%s" % (A, q, e, "・".join("%.4f" % (e / (1 + k * e)) for k in range(6))))


if __name__ == "__main__":
    entry12(tools, main, {"shape": measure_shape, "scale": measure_scale, "tied": measure_tied}, PRED, TOOLS, __file__)
