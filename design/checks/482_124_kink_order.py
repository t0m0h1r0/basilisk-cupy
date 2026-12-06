"""#482 自選 順 124（7460132300。行：G2・G7）：(A1m)（`g = √m u` の中点則・掃過の流束）の時間の次数は、界面が横切る制御体積（質量が時間で折れる所）で、格子を固定して 1 か 2 か。
#518 の 87 節。門つき（`_template.entry10`）。**試作の `Grid3`・`Transport3Box` を呼ぶだけ**（`482_74` の `Mode`・`482_123c_band.py` の `Band` を通す）。**新しい方式は作っていない。試作に (A1m) の実装は無い：試作の量から組んだ、線形の作用素の模型。**
配置：86.4 節と同じ Y7 の型（N × N・周期、帯の幅 N/4、一様な基の流れ U = (1, 0)、粘性 0、y の波数 m の線形の擾乱）。振る物：
  クーラン数 `C = UΔt/h` = 1/2・1/4・1/8・1/16（・1/32）：**格子は固定で、刻みだけを半分ずつ**（帯が 1 セル進むのに 1/C ステップ）。
  帯の位置のずれ a（セルの単位）：a = 0（縁が、いつもステップの境で面を越える：ステップの中で流束は一定）、**a = 0.37（縁が、ステップの途中で面を越える：そのステップの中で、質量の流束が跳び、質量が時間で折れる）**。
  擾乱の始めの場：`Mode.y7_init` の L（縁の 1 つ先の節の列の渦）・S（滑らかな渦）。発散 0 へ射影してから使う。
読む量：帯が 1 セル進んだ時刻（`T_c = h/U`。格子に対して始めと同じ位置：1 セル戻して比べる）の解の、**逐次の差 `d_j = ‖x(C_j) − x(C_{j+1})‖ ÷ ‖x_0‖`（質量のノルム）と、その比**。
  (A1m)：86.4 節の作り（提供側の値 θ = 1 と、両側の平均 θ = 0）。質量の流束は、試作の提供側の輸送から読んだ、ステップごとの時間の積分（縁がステップの途中で面を越える時は、その跳びを含んだ平均）。
  対照：基準の P1c × K-A（`Mode.build()` の `Lc`）と、素の形 `P₂T`（提供側。予測の段なし：1 次の形）。
道具の行（`--tools`）
  (K1) a = 0・C = 1/4 で、この台本の `BandC` の (A1m) の写像が、`482_123c_band.py` の `Band` の物と同じ（N = 32、差 ≤ 1e-12）。
  (K2) ずらした帯（a = 0.37、C = 1/4・1/8）：試作の輸送で 1 セル進めた体積率が、始めの物を 1 セルずらした物と合う（≤ 1e-12）。流束の読みの残り ÷ 質量の最大 ≤ 1e-10、流束 ≥ −1e-12。
  (S1 感度) 次数の物差しが 1 次を見る：素の形 `P₂T`（提供側。密度比 1e3、a = 0.37、擾乱 S）の `d_1/d_2`（C = 1/4・1/8・1/16）が 3 以下（素の形が時間 1 次である事：15.3・41.3 節）。
  (M0) 最小の組（印字）：N = 32・m = 4・密度比 1e3、a = 0・0.37、擾乱 L・S、C = 1/2〜1/16。〔段 1 の足し〕(A1m) だけ、密度比 10・100 も。
見込み：下の PRED。**段 1（このコミット）は、既知の型の見込み W0（密度比 1）だけ。M0 の後、段 2 で、残りを足して固定する。**

実行の記録
  2026-12-06 段 1（24d1044）`--tools`（102 秒）：K1 0、K2 0・7.2e-16・0、S1 2.830e-02・1.282e-02（比 2.21）：当たり。M0（密度比 1e3。逐次の差 C = 1/2→1/4→1/8→1/16 と比）：
    a = 0・L：(A1m) 提供側 8.308e-03・2.894e-03・1.429e-03（2.87・2.03）、両側の平均 2.875e-02・1.727e-02・1.656e-02（1.67・1.04）、基準 P1c × K-A 7.726e-01・2.347e-01・6.901e-02（3.29・3.40）
    a = 0・S：提供側 5.764e-03・1.416e-03・3.485e-04（4.07・4.06）、両側の平均 6.357e-03・2.365e-03・1.742e-03（2.69・1.36）、基準 4.827e-02・2.139e-02・1.013e-02（2.26・2.11）
    a = 0.37・L：提供側 1.789e-02・7.901e-03・4.522e-04（2.26・17.47）、両側の平均 1.138e-02・7.931e-03・2.043e-03（1.43・3.88）、基準 9.623e-02・3.192e-02・1.264e-02（3.01・2.53）
    a = 0.37・S：提供側 8.835e-03・2.682e-03・5.513e-04（3.29・4.87）、両側の平均 1.093e-02・8.459e-03・1.435e-03（1.29・5.89）、基準 5.596e-02・2.114e-02・1.073e-02（2.65・1.97）
    → D が置こうとしていた見積もり（格子を固定すれば、縁がステップの途中で面を越えても 2 次）は、密度比 1e3・C = 1/2〜1/16 では、滑らかな擾乱・a = 0・提供側の値の 1 組でしか見えない。
      見込みを固定する前に、密度比 10・100 の組を M0 に足す（次のコミット）。
  段 1 の足し（89827f9）`--tools`（163 秒）：(A1m) の逐次の差の比（提供側の値｜両側の平均）
    密度比 10：a = 0・L 3.74・3.73｜3.63・4.03、a = 0・S 3.73・3.78｜3.87・3.98、a = 0.37・L 3.33・5.18｜1.44・6.92、a = 0.37・S 2.59・11.49｜2.27・9.51
    密度比 100：a = 0・L 2.58・2.26｜1.75・1.71、a = 0・S 3.98・3.61｜2.70・2.04、a = 0.37・L 2.21・11.77｜0.94・9.94、a = 0.37・S 2.78・10.18｜1.82・5.14
    → (i) a = 0（折れがステップの中に無い）でも、密度比とともに比が下がる。(ii) a = 0.37 は、事象の位相が C ごとに変わって、比が散る（密度比 10 でも）。
  段 2（このコミット）：見込み W1（密度比への依り方）・W2（位相をそろえた a = 2/3 での、折れの次数）を固定。測るだけの行 eig・a23。
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10  # noqa: E402

_spec = importlib.util.spec_from_file_location("p123c", os.path.join(_here, "482_123c_band.py"))
PC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PC)
P74 = PC.P74
TY = "Y7 の型の帯の並進（試作の格子・提供側の掃過の流束）・格子を固定して刻みを半分ずつ"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）1 つ", "格子": "N = 32（固定）", "波数": "m = 4", "粘性": "0", "読む時刻": "帯が 1 セル進んだ時刻 T_c = h/U",
       "流束": "試作の提供側の輸送から読んだ、ステップごとの時間の積分", "擾乱": "線形（一様な基の流れのまわり）"}

TOOLS = {
    "K1": {"長さ": "N = 32、k = 0〜3"},
    "K2": {"長さ": "N = 32、C = 1/4・1/8"},
    "S1 感度": {"長さ": "N = 32、C = 1/4・1/8・1/16、1 セル"},
    "M0": {"長さ": "N = 32、C = 1/2〜1/16、1 セル（印字だけ）"},
}

PRED = {
    "W0（既知の型）密度比 1（質量が一様）では、(A1m) は時間 2 次": {
        "線": "N = 32・m = 4・密度比 1・擾乱 S・θ = 0・1：逐次の差の比 `d_1/d_2`・`d_2/d_3`（C = 1/2・1/4・1/8・1/16 から）が [3.6, 4.4]",
        "見積もり": "質量が一様なら、(A1m) は、定数係数の線形の式の中点則（Cayley 変換）：2 次。空間の離散は刻みに依らない（流束は C に比例）",
        "感度": "S1 感度",
        "時刻": "帯（密度比 1 では印だけ）が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": "該当しない：既知の型の確かめ（読む量 1e-4 の程度は、丸めの 1e10 倍）",
        "型": [TY],
        "固定": dict(FIX, 密度比="1", 帯の位置="a = 0"),
        "軸": {"θ": [0.0, 1.0]},
        "最小": {TY: "該当しない：見積もりではなく、既知の型（定数係数の線形の式に中点則）"},
    },
    "W1 縁がいつもステップの境で面を越える配置（a = 0：質量の折れがステップの中に無い）でも、(A1m) の比は、密度比が大きいほど 4 から下がる（縁の近くの擾乱）": {
        "線": "N = 32・a = 0・擾乱 L・提供側の値、C = 1/2→1/4→1/8→1/16 の逐次の差の、後ろの比 `d_2/d_3`：密度比 30 で [2.4, 3.8]、密度比 300 で [1.7, 2.7]",
        "見積もり": "M0：同じ組の `d_2/d_3` は、密度比 10・100・1e3 で 3.73・2.26・2.03（単調に下がる）。間の密度比に、その並びを当てる。"
                  "見立て（式は導いていない）：中点則は L 安定でなく、界面のセルの硬い成分（率が C × 密度比 ÷ Δt の程度）が、符号を替えながら減らずに残る：C × 密度比 ≫ 1 では、刻みを半分にしても、その成分の誤差が下がらない",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e6,   # 逐次の差の最小（M0：3e-4 の程度）÷ 丸め（1e-12 の程度）
        "型": [TY],
        "固定": dict(FIX, 帯の位置="a = 0", 擾乱="L（縁の 1 つ先の節の列の渦）1 つ", 運ぶ値="提供側", クーラン数="1/2〜1/16（C × 密度比 は 2〜150）"),
        "軸": {"密度比": [30.0, 300.0]},
        "最小": {TY: {"組": "M0：N = 32・a = 0・擾乱 L・提供側の値、密度比 10・100・1e3（`d_2/d_3`。密度比 100 の値）", "値": 2.26, "式": 2.26,
                      "軸の値": {"密度比": [10.0, 100.0, 1e3]}}},
    },
    "W2 縁がステップの途中で面を越えても（質量の折れがステップの中に在る）、位相が同じなら、密度比 10 では比は 4 の近く（折れそのものは、格子を固定した時の次数を落とさない）": {
        "線": "N = 32・密度比 10・**a = 2/3**（縁が面を越える時刻が T_c/3：ステップの中の位相が、C = 1/2・1/4・1/8・1/16 で 2/3・1/3・2/3・1/3 と、`s(1 − s)` が同じ）、擾乱 L・S、θ = 0・1："
              "比 `d_1/d_2`・`d_2/d_3` が、8 つとも [3.0, 5.0]",
        "見積もり": "流束がステップの途中で跳ぶ時、(A1m)（流束はステップの時間平均・運ぶ値は中点）の、事象 1 つの誤差は `Δt² s(1 − s)` に比例（s：事象のステップの中の位相。順 57 の Q1 と同じ型）：事象の数は刻みに依らないので、全体も Δt²。"
                  "M0（a = 0.37：位相が C ごとに 0.26・0.52・0.04・0.08 と変わる）：密度比 10 の比は 3.33・5.18、2.59・11.49 など（2 つの比の相乗平均は 4.2〜5.5：位相で散るが、平均は 4 以上）。a = 0 の密度比 10 は 3.63〜4.03",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e6,
        "型": [TY],
        "固定": dict(FIX, 密度比="10", 帯の位置="a = 2/3（位相が自己相似になる 1 つ）", クーラン数="1/2〜1/16"),
        "軸": {"擾乱": ["L", "S"], "θ": [0.0, 1.0]},
        "最小": {TY: {"組": "M0：N = 32・密度比 10・a = 0.37・擾乱 L と S・θ = 0 と 1（2 つの比の相乗平均。擾乱 L・提供側の値）", "値": 4.15, "式": 4.0,
                      "軸の値": {"擾乱": ["L", "S"], "θ": [0.0, 1.0]}}},
    },
}


class BandC(PC.Band):
    """`Band` に、クーラン数 C と、帯の位置のずれ a（セルの単位）を足す。"""

    def __init__(self, n, ratio, m, C=0.25, a=0.0, carry="donor"):
        self.n, self.ratio, self.m, self.C, self.a = n, ratio, m, C, a
        md = P74.Mode(n, ratio, m, carry=carry, C=C)
        if a != 0.0:
            i = np.arange(n)
            col = np.clip(np.minimum(i + 1.0, 3 * n / 8 + a) - np.maximum(i + 0.0, n / 8 + a), 0.0, 1.0)
            f0 = col[:, None] * np.ones((n, n))
            one, zero = np.ones((n, n)), np.zeros((n, n))
            md.f = [f0]
            for _ in range(md.ncyc):
                f1, _, _ = md.T.step(md.f[-1], one.copy(), zero.copy(), one.copy(), zero.copy(), md.dt)
                md.f.append(np.asarray(f1, float))
        self.md = md
        self.nc = md.ncyc
        D, _G = md.DG()
        self.D = D
        self.Z = null_space(D)
        self.Sb = md.shift_back()
        self._td = {}

    def shift_err(self):
        return float(np.abs(self.md.f[self.nc] - np.roll(self.md.f[0], 1, axis=0)).max())

    def x0(self, ic):
        z = self.md.coords(*self.md.y7_init(ic))
        return self.Z @ (self.Z.T @ z)

    def march_a1m(self, theta, ic, nper=1):
        g = np.sqrt(self.mass(0)) * self.x0(ic)
        n0 = float(np.linalg.norm(g))
        for _ in range(nper):
            for k in range(self.nc):
                g = self.a1m(k, theta)[0] @ g
            g = self.Sb @ g
        return g / n0

    def march_base(self, form, ic, nper=1):
        """対照：`Mode.build()` の線形の作用素（form = "P1c"：`Lc`、"plain"：`Lp`）。返す：√質量を掛けた解 ÷ 始めのノルム。"""
        md = self.md
        if not hasattr(md, "Lc"):
            md.build()
        Ls = md.Lc if form == "P1c" else md.Lp
        s0 = np.sqrt(self.mass(0))
        z = self.x0(ic)
        n0 = float(np.linalg.norm(s0 * z))
        for _ in range(nper):
            for k in range(self.nc):
                z = Ls[k] @ z
            z = self.Sb @ z
        return s0 * z / n0


CS = (0.5, 0.25, 0.125, 0.0625)


def succ(kind, n, ratio, a, ic, theta=1.0, Cs=CS, m=4):
    """逐次の差 `d_j`。kind："A1m"・"P1c"（K-A）・"plain"（提供側）。"""
    xs = []
    for C in Cs:
        if kind == "A1m":
            xs.append(BandC(n, ratio, m, C, a).march_a1m(theta, ic))
        else:
            xs.append(BandC(n, ratio, m, C, a, carry="KA" if kind == "P1c" else "donor").march_base(kind, ic))
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]


def _f(d):
    return "・".join("%.3e" % x for x in d)


def _r(d):
    return "・".join("%.2f" % (d[j] / d[j + 1]) for j in range(len(d) - 1))


def tools():
    ok = {}
    Bn, Bo = BandC(32, 1e3, 4), PC.Band(32, 1e3, 4)
    d1 = max(float(np.abs(Bn.a1m(k, th)[0] - Bo.a1m(k, th)[0]).max()) for k in range(4) for th in (0.0, 1.0))
    ok["K1"] = d1 <= 1e-12
    print("(K1) a = 0・C = 1/4：`BandC` の (A1m) − `Band` の (A1m) %.1e  %s" % (d1, "当たり" if ok["K1"] else "外れ"))
    w = [0.0, 0.0, 0.0]
    for C in (0.25, 0.125):
        B = BandC(32, 1e3, 4, C, 0.37)
        w[0] = max(w[0], B.shift_err())
        for k in range(B.nc):
            F, res = B.flux(k)
            w[1], w[2] = max(w[1], res), min(w[2], float(F.min()))
    ok["K2"] = w[0] <= 1e-12 and w[1] <= 1e-10 and w[2] >= -1e-12
    print("(K2) ずらした帯（a = 0.37）：1 セル進めた体積率のずれ %.1e、流束の読みの残り ÷ 質量の最大 %.1e、流束の最小 %.1e  %s" % (w[0], w[1], w[2], "当たり" if ok["K2"] else "外れ"))
    d = succ("plain", 32, 1e3, 0.37, "S", Cs=(0.25, 0.125, 0.0625))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 素の形 `P₂T`（提供側）・a = 0.37・擾乱 S：逐次の差 %s（比 %.2f）  %s" % (_f(d), d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    for a in (0.0, 0.37):
        for ic in ("L", "S"):
            row = []
            for lab, kind, th in (("(A1m)・提供側の値", "A1m", 1.0), ("(A1m)・両側の平均", "A1m", 0.0), ("基準 P1c × K-A", "P1c", 1.0)):
                d = succ(kind, 32, 1e3, a, ic, th)
                row.append("%s %s（比 %s）" % (lab, _f(d), _r(d)))
            print("(M0) N = 32・密度比 1e3・a = %.2f・擾乱 %s：逐次の差（C = 1/2→1/4→1/8→1/16）：%s" % (a, ic, "｜".join(row)))
    for ratio in (10.0, 100.0):                                           # 段 1 の足し：密度比を振る（硬い成分〔率が C × 密度比の程度〕が出所か、の切り分けの組）
        for a in (0.0, 0.37):
            for ic in ("L", "S"):
                row = []
                for lab, th in (("提供側の値", 1.0), ("両側の平均", 0.0)):
                    d = succ("A1m", 32, ratio, a, ic, th)
                    row.append("%s %s（比 %s）" % (lab, _f(d), _r(d)))
                print("(M0) N = 32・密度比 %.0f・a = %.2f・擾乱 %s・(A1m)：%s" % (ratio, a, ic, "｜".join(row)))
    ok["M0"] = True
    return ok


def main():
    hit, rows = True, []
    for th in (0.0, 1.0):
        d = succ("A1m", 32, 1.0, 0.0, "S", th)
        r = [d[0] / d[1], d[1] / d[2]]
        hit = hit and min(d) >= 1e-11 and all(3.6 <= x <= 4.4 for x in r)
        rows.append("θ = %.0f：%s（比 %.3f・%.3f）" % (th, _f(d), r[0], r[1]))
    print("W0：密度比 1・(A1m)：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    keys = list(PRED)
    res = {keys[0]: hit}
    hit, rows = True, []
    for ratio, lo, hi in ((30.0, 2.4, 3.8), (300.0, 1.7, 2.7)):
        d = succ("A1m", 32, ratio, 0.0, "L", 1.0)
        hit = hit and min(d) >= 1e-11 and lo <= d[1] / d[2] <= hi
        rows.append("密度比 %.0f：%s（比 %s）" % (ratio, _f(d), _r(d)))
    print("W1：a = 0・擾乱 L・提供側の値：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    hit, rows = True, []
    for ic in ("L", "S"):
        for th in (1.0, 0.0):
            d = succ("A1m", 32, 10.0, 2.0 / 3.0, ic, th)
            hit = hit and min(d) >= 1e-11 and all(3.0 <= x <= 5.0 for x in (d[0] / d[1], d[1] / d[2]))
            rows.append("擾乱 %s・θ = %.0f：%s（比 %s）" % (ic, th, _f(d), _r(d)))
    print("W2：密度比 10・a = 2/3：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    return res


def measure_eig():
    """測るだけ（見立ての確かめの材料）：(A1m) の 1 ステップの写像（発散 0 の上）の固有値のうち、実部が −0.5 より小さい物（符号を替えながら減らない成分）の数と、絶対値の最大。N = 32・m = 4・a = 0・k = 0。"""
    for th in (1.0, 0.0):
        for C in (0.25, 0.0625):
            row = []
            for ratio in (1.0, 10.0, 100.0, 1e3):
                B = BandC(32, ratio, 4, C, 0.0)
                Phi, s0, s2 = B.a1m(0, th)
                Y0 = (s0[:, None] * B.Z)
                Q0, _ = np.linalg.qr(Y0)                                  # 始めの拘束の空間（g の上）の正規直交の基底
                ev = np.linalg.eigvals(Q0.T @ Phi @ Q0)
                neg = ev[ev.real < -0.5]
                row.append("%.0e：%d 個（|λ| の最大 %.3f）" % (ratio, neg.size, float(np.abs(neg).max()) if neg.size else 0.0))
            print("θ = %.0f・C = 1/%d：実部 < −0.5 の固有値の数（密度比ごと）：%s" % (th, int(round(1 / C)), "、".join(row)))


def measure_a23():
    """測るだけ：a = 2/3（位相が同じ）で、密度比を上げた時の比（W1 と W2 の重なり）。擾乱 S・提供側の値。"""
    for ratio in (10.0, 100.0, 1e3):
        for ic in ("S", "L"):
            d = succ("A1m", 32, ratio, 2.0 / 3.0, ic, 1.0)
            print("a = 2/3・密度比 %.0f・擾乱 %s・提供側の値：%s（比 %s）" % (ratio, ic, _f(d), _r(d)))


if __name__ == "__main__":
    entry10(tools, main, {"eig": measure_eig, "a23": measure_a23}, PRED, TOOLS, __file__)
