"""#482（F の頼み 7466015782。行：G1）：粘着壁の正式の本（壁つき・単相・Stokes。`T₆` の壁の対）の仕様の数。#518 の 92 節。門つき（`_template.entry10`）。
**方式（同一性）**：y（壁の向き）＝「CCD から導いた作用素」：`T₆` の差分の形 𝔻 と、その随伴の積（射影の対 `D = H_c⁻¹𝔻`、`G = −H_v⁻¹𝔻ᵀ`、粘性は対から作る形）。
  閉じ方：CCD の組 `(v, D₁v, D₂v)` の端の点で作り替えた端の行（78 節の型 C、主の形 K = R = 10）。**CCD そのものではない**。x（周期）＝周期の `T₆` と、CCD の `D₂`（類：CCD）。
この台本は、**A の滑る壁の本（`prototypes/g1/wall_t6.py`：#573）の部品を呼んで**、粘着壁の本と同じ離散の問題を、製造解が持つ x のモード 1 つ（と、その共役）だけで解く
  （ほかの x のモードは、始めの値も右辺も 0 なので、解は 0）。`prototypes/` は読むだけ・呼ぶだけ（書き換えない）。
粘着壁の作り（滑る壁の本との違いは 1 か所。92.1 節）
  壁に平行な成分 u（セル中心）の、壁の向きの粘性：`L_u = (H_c⁻¹𝔻)(−H_v⁻¹𝔻ᵀ)`（**全ての頂点 0..N の列**：壁の頂点の応力 `τ_壁 = −(H_v⁻¹𝔻ᵀu)_壁`〔壁の値 0〕を入れる）。
    滑る壁の本は、内部の頂点の列だけ（`τ_壁 = 0`）。壁に垂直な成分 v（内部の頂点）：`L_v = (G D)` の内部の行・列（同じ）。発散・勾配（拘束）は内部の頂点（同じ）。
製造解
  N1：`prototypes/g1/formal_wn.py` の `fields`（#469 の W-n の製造解）：`ψ = sin(kx) g(y) e^{−t}`、`g = y²(1 − y)² e^y`、`u = sin(kx) g′ e^{−t}`、`v = −k cos(kx) g e^{−t}`、
      `p = 0.5 sin(kx) sin(ky) e^{−t}`、`k = 2π`、`f = u_t − νΔu + ∇p`。壁で `g = g′ = 0`（u = v = 0）。x は、セルの平均（面 i の双対のセル・セル i）。
  N2：同じ形で、x の波数を `2k`、`g₂ = P₂(y) e^y`、`P₂ = ½ y²(1 − y)²(1 + 3y)`（壁で `g₂ = g₂′ = 0`。y について対称でない）、`p = 0.5 sin(2kx) sin(ky) e^{−t}`。
道具の行（`--tools`）
  (K1) **#469 の W-n の本の記録の再現**（`docs/figures/g1_formal_wn.json`：6/3 の SBP の対・x は G1 の形・製造解 N1・T/16384）：この台本の進め方に、その対と x の記号を入れた時の誤差が、
       記録（N = 32・64・128：1.646004453532829e-04・1.2270339613831838e-05・8.339526598993147e-07）と、相対 1e-6 以内。
  (K2) **滑る壁の本の記録の再現**（`docs/figures/g1_wall_t6.json`：主の形・対照、製造解 M1・T/16384）：粘性を滑る壁の形（内部の頂点の列だけ）にした時の誤差が、
       記録（主 N = 32・64：6.581173106523508e-05・3.2208653727439085e-06。対照 N = 32：9.801599962060425e-04）と、相対 1e-6 以内。
  (K3) 製造解の式：この台本の `fields2`（波数と多項式を引数に）が、N1 の引数で `formal_wn.fields` と一致（≤ 1e-13）。N2 の `g₂`・`g₂′` が壁で 0（≤ 1e-15）。
       始めの値・右辺の、製造解の x のモード以外の成分 ÷ 全体 ≤ 1e-12（N = 32）。
  (K4) 粘着壁の粘性の構造：`H_c L_u`・`H_v L_v` が対称（相対 ≤ 1e-12）で、固有値の最大 < 0（主・最小の幅・対照、N = 32・64）。
  (K5) 時間の誤差：N = 64・主・N1 で、T/8192 と T/16384 の誤差の差 ÷ 誤差 ≤ 0.01。
  (S1 感度) 次数の物差しが 2 次を見る：対照 (L)（`T₄`・ライブラリの閉じ方のまま）の、N1 の傾き（32 → 64）が [1.5, 2.5]（78.4 節の 1 モードの模型：1.97・1.99）。
  (M0) 最小の組（印字）：N = 32・64。N1・N2 × 主（C10）・最小の幅（C5）・対照（L）。誤差、傾き、発散。
見込み：下の PRED。**段 1（f69f326）は、作りの見込み W0 だけ。段 2（このコミット）で、M0（N = 32・64）の後に、N = 128・256 の見込み W1〜W4 を足して固定した。**

実行の記録
  2026-12-06 段 1（f69f326）`--tools`（5 秒）：7 行とも当たり。
    K1：6/3 の SBP の対・N1：1.646004454e-04・1.227033980e-05・8.339525870e-07（記録との相対の差 8.7e-08）。K2：滑る壁の本・M1：6.581173107e-05・3.220865078e-06・9.801599962e-04（9.1e-08）。
    K3：0.0・0.0・8.8e-16。K4：対称からの外れ 3.7e-16、固有値の最大 −9.8691。K5：2.243800e-06・2.243801e-06（2.0e-07）。S1：対照の傾き 1.87。
    M0（誤差 N = 32・64、傾き、発散の最大）
      N1：主 4.318357e-05・2.243801e-06（4.266、3.6e-14・8.6e-14）、最小の幅 6.691563e-05・4.496316e-06（3.896）、対照 2.208680e-03・6.047478e-04（1.869）。
      N2：主 3.021092e-04・1.590864e-05（4.247、7.4e-14・2.2e-13）、最小の幅 4.101440e-04・2.871186e-05（3.836）、対照 4.733424e-03・1.355239e-03（1.804）。
  2026-12-06 段 2（676b358）`--tools`（7 行とも当たり：段 1 と同じ値）。`--read`（14 秒）：見込み 5 本、外れ 0 本。`--ack … 0`。
    W0：発散の最大 8.6e-14、ノルム − 1（N = 64）：T/16384 −1.5e-05、T/16 −1.5e-02（主・対照とも）：当たり。
    誤差（N = 32・64・128・256）と傾き、発散の最大
      N1・主 4.318357e-05・2.243801e-06・1.211808e-07・6.893523e-09（4.266・4.211・4.136。3.6e-14〜5.7e-13）、最小の幅 6.691563e-05・4.496316e-06・2.911916e-07・1.852383e-08（3.896・3.949・3.975）、
        対照 2.208680e-03・6.047478e-04・1.575248e-04・4.015511e-05（1.869・1.941・1.972）。
      N2・主 3.021092e-04・1.590864e-05・8.423649e-07・4.689518e-08（4.247・4.239・4.167。〜1.4e-12）、最小の幅 4.101440e-04・2.871186e-05・1.888435e-06・1.209585e-07（3.836・3.926・3.965）、
        対照 4.733424e-03・1.355239e-03・3.749699e-04・9.809299e-05（1.804・1.854・1.935）。
    W1：誤差 ÷ 78.4 節の模型の値 1.000・1.000：当たり。W2：主 ÷ 対照 3.710e-03・7.693e-04・1.717e-04：当たり。W3：N2 の主 ÷ 対照 1.174e-02・2.246e-03・4.781e-04：当たり。W4：当たり。
  2026-12-06 `--measure spec`（676b358。9 秒）：前提（主・N = 256）：N1 場の差 2.760e-11、÷ 3 ÷ e(256) = 1.33e-03。N2 1.071e-10、7.61e-04。
    時間（N1・N = 64、T/16〜128 の場の差）：主 9.472211e-06・2.364999e-06・5.909145e-07（比 4.0052・4.0023）、対照 9.454149e-06・2.360499e-06・5.897905e-07（4.0051・4.0023）。
    ノルム − 1：主・最小の幅・対照とも、T/16384 −1.5e-05、T/16 −1.5e-02。対照の H_v ÷ h：0.4636788231・1.0228870682・…（92.1 節）。主の H_v ÷ h：0.348416024943・1.228417478813・…。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from numpy.polynomial import polynomial as Pn  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10  # noqa: E402

from prototypes.g1 import formal as F  # noqa: E402
from prototypes.g1 import formal_wn as FW  # noqa: E402
from prototypes.g1 import sbp63  # noqa: E402
from prototypes.g1 import wall_t6 as W  # noqa: E402
from prototypes.g1 import walls_sbp as WS  # noqa: E402

K, NU, T_END, GAM = F.K, F.NU, F.T_END, F.GAM
T16 = 16384
P1 = Pn.polymul(Pn.polymul([0, 0, 1], [1, -1]), [1, -1])                  # y²(1 − y)²
P2 = 0.5 * Pn.polymul(P1, [1, 3])                                          # ½ y²(1 − y)²(1 + 3y)
SOLS = {"N1": (K, P1), "N2": (2 * K, P2)}
LINE_W = {32: 1e-12, 64: 1e-12, 128: 3e-12, 256: 6e-12}                   # #469 の発散の線
TY = "粘着壁の本と同じ離散の問題（x のモード 1 つ。y：`T₆` の壁の対、x：周期の `T₆` + CCD の `D₂`）"
FIX = {"方程式": "単相・Stokes（移流なし）、ν = 0.05、T = 0.5", "時間": "SDIRK2（γ = 1 − 1/√2）、T/16384", "x": "周期・セルの平均・製造解の波数 1 つ", "壁": "粘着（u = v = 0）、上下 2 枚",
       "係数": "主の形は D の表（`tests/data/wall_t6_K10R10.json`）、最小の幅の形は A の作り（`wall_t6.design(5, 5)`）"}

TOOLS = {
    "K1": {"長さ": "N = 32・64・128、T/16384"},
    "K2": {"長さ": "N = 32・64、T/16384"},
    "K3": {"長さ": "N = 32（式の一致）"},
    "K4": {"長さ": "N = 32・64（行列）"},
    "K5": {"長さ": "N = 64、T/8192・T/16384"},
    "S1 感度": {"長さ": "N = 32・64、T/16384"},
    "M0": {"長さ": "N = 32・64、T/16384（印字だけ）"},
}

PRED = {
    "W0（作りから）粘着壁の本の離散の発散は丸めで、右辺 0 の 1 ステップは、質量のノルムを増やさない": {
        "線": "主・対照、N1、N = 32・64、T/16384：離散の発散の最大 ≤ #469 の線（1e-12）。N = 64、Δt = T/16384・T/16、全ての x のモード：右辺 0 の SDIRK2 の 1 ステップの写像の、質量の重みの 2 ノルム ≤ 1 + 1e-10",
        "見積もり": "拘束は段ごとに厳密に解く（鞍点の式）。粘性は、質量の内積で対称・負（`H_c L_u = −𝔻 H_v⁻¹ 𝔻ᵀ`、77.5 節）、x の粘性の記号は負の実数：発散 0 の空間の上で、SDIRK2 の安定関数の絶対値は 1 以下",
        "感度": "S1 感度",
        "時刻": "全てのステップ（発散）、1 ステップ（ノルム）",
        "退化": "無い",
        "床": "該当しない：丸めと、不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 製造解="N1", 形="主（C10）・対照（L）"),
        "軸": {"格子 N": [32, 64]},
        "最小": {TY: "該当しない：見積もりではなく、作り（厳密な拘束・対称で負の粘性）"},
    },
    "W1 主の形・N1：空間の傾き（64 → 128 → 256）は 4 の少し上で、誤差は 78.4 節の 1 モードの模型の値の ±10 %": {
        "線": "主（C10）・N1・T/16384：傾き 2 つ（64 → 128、128 → 256）が共に [3.7, 4.6]。N = 128・256 の誤差が、78.4 節の模型の値（1.2123e-7・6.8941e-9）の [0.9, 1.1] 倍",
        "見積もり": "78.4 節の模型（同じ速度の形 `g = y²(1 − y)²e^y`、圧力は別の式、x は厳密）：2.2474e-6・1.2123e-7・6.8941e-9（傾き 4.212・4.136）。M0：N = 64 の誤差 2.243801e-06（模型の 0.998 倍）、傾き（32 → 64）4.266",
        "感度": "S1 感度",
        "時刻": "T = 0.5（終わりの時刻だけ）",
        "退化": "離散の発散が #469 の線を越えた本は読まない",
        "床": 1e5,
        "型": [TY],
        "固定": dict(FIX, 製造解="N1", 形="主（C10）"),
        "軸": {"格子 N": [128, 256]},
        "最小": {TY: {"組": "M0：主・N1、N = 32・64（N = 64 の誤差 ÷ 78.4 節の模型の値）", "値": 0.998, "式": 1.0, "軸の値": {"格子 N": [32, 64]}}},
    },
    "W2 対照 (L)・N1：傾きは 2。主 ÷ 対照は、N = 128 で 0.002 以下、N = 256 で 0.0005 以下": {
        "線": "対照（L）・N1・T/16384：傾き 2 つ（64 → 128、128 → 256）が共に [1.7, 2.3]。主の誤差 ÷ 対照の誤差が、N = 128 で ≤ 0.002、N = 256 で ≤ 0.0005",
        "見積もり": "78.4 節の模型：対照の傾き 1.97・1.99、N = 128 の比 7.7e-4。M0：対照の傾き（32 → 64）1.869、N = 64 の比 2.243801e-06 ÷ 6.047478e-04 = 3.7e-3。"
                    "主の傾き 4.2・対照 2 なら、比は格子を 2 倍にするごとに約 1/4.6：N = 128 で 8e-4、256 で 1.7e-4 の見当",
        "感度": "S1 感度",
        "時刻": "T = 0.5",
        "退化": "離散の発散が #469 の線を越えた本は読まない",
        "床": 1e5,
        "型": [TY],
        "固定": dict(FIX, 製造解="N1", 形="対照（L）と、主 ÷ 対照"),
        "軸": {"格子 N": [128, 256]},
        "最小": {TY: {"組": "M0：対照・N1、N = 32・64（傾き）", "値": 1.869, "式": 2.0, "軸の値": {"格子 N": [32, 64]}}},
    },
    "W3 製造解 N2（x の波数 2k・対称でない形）でも、主の傾きは [3.7, 4.6]、対照は [1.7, 2.3]": {
        "線": "N2・T/16384：主（C10）の傾き 2 つ（64 → 128、128 → 256）が共に [3.7, 4.6]、対照（L）の 2 つが共に [1.7, 2.3]",
        "見積もり": "M0：N2 の傾き（32 → 64）は、主 4.247・対照 1.804（N1 は 4.266・1.869：ほぼ同じ）。N1 の 64 以上の傾き（模型 4.212・4.136、1.97・1.99）を、N2 に当てる",
        "感度": "S1 感度",
        "時刻": "T = 0.5",
        "退化": "離散の発散が #469 の線を越えた本は読まない",
        "床": 1e5,
        "型": [TY],
        "固定": dict(FIX, 製造解="N2", 形="主（C10）・対照（L）"),
        "軸": {"格子 N": [128, 256]},
        "最小": {TY: {"組": "M0：主・N2、N = 32・64（傾き）", "値": 4.247, "式": 4.2, "軸の値": {"格子 N": [32, 64]}}},
    },
    "W4 最小の幅の形（K = R = 5）：傾きは 4 の近く（N1・N2）": {
        "線": "最小の幅（C5）・N1・N2・T/16384：傾き 2 つ（64 → 128、128 → 256）が、どちらの製造解でも [3.7, 4.3]",
        "見積もり": "78.4 節の模型（最小の幅）：4.5035e-6・2.9131e-7・1.8526e-8（傾き 3.950・3.975）。M0：傾き（32 → 64）3.896（N1）・3.836（N2）、N1・N = 64 の誤差 4.496316e-06（模型の 0.998 倍）",
        "感度": "S1 感度",
        "時刻": "T = 0.5",
        "退化": "離散の発散が #469 の線を越えた本は読まない",
        "床": 1e5,
        "型": [TY],
        "固定": dict(FIX, 製造解="N1・N2", 形="最小の幅（C5）"),
        "軸": {"格子 N": [128, 256]},
        "最小": {TY: {"組": "M0：最小の幅・N1、N = 32・64（傾き）", "値": 3.896, "式": 3.95, "軸の値": {"格子 N": [32, 64]}}},
    },
}


# ---------------------------------------------------------------- 製造解
def g_deriv(P, y, m):
    out = 0.0
    for j in range(m + 1):
        out = out + math.comb(m, j) * Pn.polyval(y, Pn.polyder(P, j) if j else P)
    return out * np.exp(y)


def fields2(n, t, part, a, P):
    """`formal_wn.fields` と同じ形（x の波数 a、`g = P(y) e^y`、`p = 0.5 sin(ax) sin(ky) e^{−t}`）。"""
    h = 1.0 / n
    i = np.arange(n)[:, None] * h
    yc = ((np.arange(n) + 0.5) * h)[None, :]
    yv = (np.arange(1, n) * h)[None, :]
    e = math.exp(-t)
    su = F._avs(a, i - h / 2, i + h / 2)
    cv = F._avc(a, i, i + h)
    if part == "q":
        return su * g_deriv(P, yc, 1) * e, -a * cv * g_deriv(P, yv, 0) * e
    c = -1.0 + NU * a * a
    fu = su * (c * g_deriv(P, yc, 1) - NU * g_deriv(P, yc, 3)) * e + 0.5 * a * e * F._avc(a, i - h / 2, i + h / 2) * np.sin(K * yc)
    fv = -a * cv * (c * g_deriv(P, yv, 0) - NU * g_deriv(P, yv, 2)) * e + 0.5 * K * e * F._avs(a, i, i + h) * np.cos(K * yv)
    return fu, fv


def sol_fields(sol, n, t, part):
    if sol == "M1":                                                        # 滑る壁の本の製造解（K2 の既知の答えだけ）
        return F._fields(n, t, F.SOLUTIONS["M1"], True, part)
    a, P = SOLS[sol]
    return fields2(n, t, part, a, P)


def kx_of(sol):
    return 1 if sol == "M1" else int(round(SOLS[sol][0] / K))


# ---------------------------------------------------------------- 作用素
def y_ops(n, form, wall="noslip"):
    """返す：(Dy, Gy, Luy, Lvy, hc, hv_in)。form："C10"（主）・"C5"（最小の幅）・"L"（対照）・"S63"（#469 の W-n の対：K1 の既知の答え）。"""
    if form == "S63":
        WS.ops = sbp63.ops
        Dy, Gy = WS.y_ops(n)[:2]
        Luy, Lvy = FW.y_visc(n)
        _Dcv, _Dvc, Hv, Hc, _l, _r = sbp63.ops(n)
        return Dy, Gy, Luy, Lvy, np.diag(Hc).copy(), np.diag(Hv)[1:n].copy()
    p = W.PAIRS[form](n)
    h = p["h"]
    Ddiv, Ggr = p["D"] / p["Hc"][:, None], p["G"]
    Dy, Gy = Ddiv[:, 1:n], Ggr[1:n, :]
    Luy = Ddiv @ Ggr if wall == "noslip" else Dy @ Gy                     # 粘着壁：全ての頂点の列（壁の頂点の応力つき）。滑る壁：内部の頂点だけ
    return Dy, Gy, Luy, (Ggr @ Ddiv)[1:n, 1:n], h * p["Hc"], h * p["Hv"][1:n]


def x_sym(n, form):
    if form == "S63":                                                      # #469 の x（G1 の形：`formal_wn.build` と同じ式）
        h = 1.0 / n
        th = 2 * np.pi * np.fft.fftfreq(n)
        d2x = -4 * np.sin(th / 2) ** 2
        return {"Tx": 1.0 / (1.0 + d2x / 24.0), "Lx": (d2x / h ** 2) / (1.0 + d2x / 12.0), "Dx": (np.exp(1j * th) - 1.0) / h}
    return W.x_symbols(n)


def mode_ops(n, b, form, kx, wall="noslip", ops=None, X=None):
    """x のモード kx の、段の式の逆（速度の部分 m × m、m = 2n − 1）と、発散の作用素。並びは `wall_t6.build` と同じ。"""
    Dy, Gy, Luy, Lvy, _, _ = ops if ops is not None else y_ops(n, form, wall)
    X = X if X is not None else x_sym(n, form)
    m = n - 1
    Au = (1 - b * NU * X["Lx"][kx]) * np.eye(n) - b * NU * Luy
    Av = (1 - b * NU * X["Lx"][kx]) * np.eye(m) - b * NU * Lvy
    Cu = X["Dx"][kx] * X["Tx"][kx] * np.eye(n)
    C = np.hstack([Cu, Dy])
    Gm = np.vstack([-np.conj(Cu).T, Gy])
    A = np.zeros((3 * n, 3 * n), complex)
    A[:n, :n] = Au
    A[n:2 * n - 1, n:2 * n - 1] = Av
    A[:2 * n - 1, 2 * n - 1:3 * n - 1] = b * Gm
    A[2 * n - 1:3 * n - 1, :2 * n - 1] = C
    if kx == 0:
        A[3 * n - 1, 2 * n - 1:3 * n - 1] = 1.0
        A[2 * n - 1:3 * n - 1, 3 * n - 1] = 1.0
    else:
        A[3 * n - 1, 3 * n - 1] = 1.0
    return np.linalg.inv(A)[:2 * n - 1, :2 * n - 1], C


def run(n, steps, sol, form, wall="noslip"):
    """粘着壁の本と同じ進め方（`formal_wn.run` の式）を、製造解の x のモード（と共役）だけで。返す：dict(error, div_max, outside)。"""
    dt = T_END / steps
    gd = GAM * dt
    kx = kx_of(sol)
    P, C = mode_ops(n, gd, form, kx, wall)
    qu, qv = sol_fields(sol, n, 0.0, "q")
    fu, fv = sol_fields(sol, n, 0.0, "f")
    Q0 = np.concatenate([np.fft.fft(qu, axis=0), np.fft.fft(qv, axis=0)], axis=1)
    F0 = np.concatenate([np.fft.fft(fu, axis=0), np.fft.fft(fv, axis=0)], axis=1)
    keep = np.zeros(n, bool)
    keep[[kx, n - kx]] = True
    outside = max(float(np.abs(Q0[~keep]).max() / np.abs(Q0).max()), float(np.abs(F0[~keep]).max() / np.abs(F0).max()))
    Q, Fh = Q0[kx].copy(), F0[kx].copy()
    div = 0.0
    for s in range(steps):
        t = s * dt
        U1 = P @ (Q + gd * Fh * math.exp(-(t + gd)))
        k1 = (U1 - Q) / gd
        Q = P @ (Q + (1 - GAM) * dt * k1 + gd * Fh * math.exp(-(t + dt)))
        div = max(div, 2.0 / n * float(np.abs(C @ Q).max()))              # 実の場の発散の最大の上限（モード kx と共役の和）
    Qf = np.zeros_like(Q0)
    Qf[kx], Qf[n - kx] = Q, np.conj(Q)
    uu, vv = np.fft.ifft(Qf[:, :n], axis=0).real, np.fft.ifft(Qf[:, n:], axis=0).real
    ex = sol_fields(sol, n, T_END, "q")
    return {"error": float(max(np.abs(uu - ex[0]).max(), np.abs(vv - ex[1]).max())), "div_max": div, "outside": outside, "field": (uu, vv)}


def amplification(n, steps, form):
    """右辺 0 の SDIRK2 の 1 ステップの写像の、質量の重みの 2 ノルムの最大（全ての x のモード）。"""
    dt = T_END / steps
    gd = GAM * dt
    ops = y_ops(n, form)
    X = x_sym(n, form)
    w = np.sqrt(np.r_[ops[4], ops[5]])
    m = 2 * n - 1
    worst = 0.0
    for kx in range(n):
        P, _ = mode_ops(n, gd, form, kx, ops=ops, X=X)
        S = P @ (np.eye(m) + (1 - GAM) * dt * (P - np.eye(m)) / gd)
        worst = max(worst, float(np.linalg.norm(w[:, None] * S / w[None, :], 2)))
    return worst


def slope(e1, e2):
    return math.log2(e1 / e2)


_ERR = {}


def err(n, sol, form, steps=T16, wall="noslip"):
    key = (n, sol, form, steps, wall)
    if key not in _ERR:
        r = run(n, steps, sol, form, wall)
        _ERR[key] = (r["error"], r["div_max"], r["outside"])
    return _ERR[key]


FORMS = (("C10", "主（K = R = 10）"), ("C5", "最小の幅（K = R = 5）"), ("L", "対照 (L)"))


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    rec = {32: 1.646004453532829e-04, 64: 1.2270339613831838e-05, 128: 8.339526598993147e-07}
    e1 = max(abs(err(n, "N1", "S63")[0] / v - 1.0) for n, v in rec.items())
    ok["K1"] = e1 <= 1e-6
    print("(K1) #469 の W-n の記録の再現（6/3 の SBP の対・N1）：誤差 %s、記録との相対の差の最大 %.1e  %s"
          % ("・".join("%.9e" % err(n, "N1", "S63")[0] for n in rec), e1, "当たり" if ok["K1"] else "外れ"))
    rec2 = {("C10", 32): 6.581173106523508e-05, ("C10", 64): 3.2208653727439085e-06, ("L", 32): 9.801599962060425e-04}
    e2 = max(abs(err(n, "M1", form, T16, "slip")[0] / v - 1.0) for (form, n), v in rec2.items())
    ok["K2"] = e2 <= 1e-6
    print("(K2) 滑る壁の本の記録の再現（M1）：誤差 %s、記録との相対の差の最大 %.1e  %s"
          % ("・".join("%.9e" % err(n, "M1", form, T16, "slip")[0] for (form, n) in rec2), e2, "当たり" if ok["K2"] else "外れ"))
    d3 = 0.0
    for part in ("q", "f"):
        for t in (0.0, 0.3):
            a_, b_ = fields2(32, t, part, K, P1), FW.fields(32, t, part)
            d3 = max(d3, float(np.abs(a_[0] - b_[0]).max()), float(np.abs(a_[1] - b_[1]).max()))
    gw = max(float(np.abs(g_deriv(P2, np.array([0.0, 1.0]), m_)).max()) for m_ in (0, 1))
    out3 = max(err(32, s_, "C10")[2] for s_ in ("N1", "N2"))
    ok["K3"] = d3 <= 1e-13 and gw <= 1e-15 and out3 <= 1e-12
    print("(K3) `fields2`（N1 の引数）− `formal_wn.fields` %.1e、N2 の `g₂`・`g₂′` の壁の値 %.1e、製造解の x のモード以外の成分 ÷ 全体 %.1e  %s" % (d3, gw, out3, "当たり" if ok["K3"] else "外れ"))
    w4, ev4 = 0.0, -np.inf
    for n in (32, 64):
        for form, _nm in FORMS:
            _Dy, _Gy, Lu, Lv, hc, hv = y_ops(n, form)
            HL, HLv = hc[:, None] * Lu, hv[:, None] * Lv
            w4 = max(w4, float(np.abs(HL - HL.T).max() / np.abs(HL).max()), float(np.abs(HLv - HLv.T).max() / np.abs(HLv).max()))
            ev4 = max(ev4, float(np.linalg.eigvals(Lu).real.max()), float(np.linalg.eigvals(Lv).real.max()))
    ok["K4"] = w4 <= 1e-12 and ev4 < 0
    print("(K4) 粘着壁の粘性：`H_c L_u`・`H_v L_v` の対称からの外れ（相対）%.1e、固有値の実部の最大 %.4f（< 0）  %s" % (w4, ev4, "当たり" if ok["K4"] else "外れ"))
    ea, eb = err(64, "N1", "C10", 8192)[0], err(64, "N1", "C10")[0]
    ok["K5"] = abs(ea - eb) / eb <= 0.01
    print("(K5) 時間の誤差：N = 64・主・N1：T/8192 と T/16384 の誤差 %.6e・%.6e（差 ÷ 誤差 %.1e）  %s" % (ea, eb, abs(ea - eb) / eb, "当たり" if ok["K5"] else "外れ"))
    sl = slope(err(32, "N1", "L")[0], err(64, "N1", "L")[0])
    ok["S1 感度"] = 1.5 <= sl <= 2.5
    print("(S1 感度) 対照 (L)・N1：誤差 %.4e・%.4e（N = 32・64）、傾き %.2f  %s" % (err(32, "N1", "L")[0], err(64, "N1", "L")[0], sl, "当たり" if ok["S1 感度"] else "外れ"))
    for sol in ("N1", "N2"):
        for form, nm in FORMS:
            e = [err(n, sol, form) for n in (32, 64)]
            print("(M0) %s・%s：誤差 %.6e・%.6e（N = 32・64）、傾き %.3f、発散の最大 %.1e・%.1e" % (sol, nm, e[0][0], e[1][0], slope(e[0][0], e[1][0]), e[0][1], e[1][1]))
    ok["M0"] = True
    return ok


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    dv = max(err(n, "N1", form)[1] for n in (32, 64) for form in ("C10", "L"))
    am = {(form, st): amplification(64, st, form) for form in ("C10", "L") for st in (T16, 16)}
    hit = dv <= 1e-12 and max(am.values()) <= 1.0 + 1e-10
    print("W0：離散の発散の最大（主・対照、N = 32・64）%.1e。右辺 0 の 1 ステップのノルム − 1（N = 64）：%s  %s"
          % (dv, "、".join("%s・T/%d %+.1e" % (f_, s_, v - 1.0) for (f_, s_), v in am.items()), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    NS = (32, 64, 128, 256)
    E = {(sol, form): [err(n, sol, form) for n in NS] for sol in ("N1", "N2") for form, _nm in FORMS}
    for (sol, form), r in E.items():
        e = [x[0] for x in r]
        bad = [n for n, x in zip(NS, r) if x[1] > LINE_W[n]]
        print("    %s・%s：誤差 %s（N = 32・64・128・256）、傾き %s、発散の最大 %s%s"
              % (sol, dict(FORMS)[form], "・".join("%.6e" % v for v in e), "・".join("%.3f" % slope(e[i], e[i + 1]) for i in range(3)),
                 "・".join("%.1e" % x[1] for x in r), "　〔発散が線を越えた格子：%s〕" % bad if bad else ""))
    sl = lambda sol, form: [slope(E[(sol, form)][i][0], E[(sol, form)][i + 1][0]) for i in (1, 2)]   # noqa: E731
    valid = all(x[1] <= LINE_W[n] for r in E.values() for n, x in zip(NS, r))
    e = [x[0] for x in E[("N1", "C10")]]
    hit = valid and all(3.7 <= x <= 4.6 for x in sl("N1", "C10")) and 0.9 <= e[2] / 1.2123e-7 <= 1.1 and 0.9 <= e[3] / 6.8941e-9 <= 1.1
    print("W1：主・N1：傾き %s、誤差 ÷ 78.4 節の模型の値（N = 128・256）%.3f・%.3f  %s" % ("・".join("%.3f" % x for x in sl("N1", "C10")), e[2] / 1.2123e-7, e[3] / 6.8941e-9, "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    c = [x[0] for x in E[("N1", "L")]]
    hit = valid and all(1.7 <= x <= 2.3 for x in sl("N1", "L")) and e[2] / c[2] <= 0.002 and e[3] / c[3] <= 0.0005
    print("W2：対照・N1：傾き %s、主 ÷ 対照（N = 64・128・256）%.3e・%.3e・%.3e  %s" % ("・".join("%.3f" % x for x in sl("N1", "L")), e[1] / c[1], e[2] / c[2], e[3] / c[3], "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    e2, c2 = [x[0] for x in E[("N2", "C10")]], [x[0] for x in E[("N2", "L")]]
    hit = valid and all(3.7 <= x <= 4.6 for x in sl("N2", "C10")) and all(1.7 <= x <= 2.3 for x in sl("N2", "L"))
    print("W3：N2：主の傾き %s、対照の傾き %s、主 ÷ 対照（N = 64・128・256）%.3e・%.3e・%.3e  %s"
          % ("・".join("%.3f" % x for x in sl("N2", "C10")), "・".join("%.3f" % x for x in sl("N2", "L")), e2[1] / c2[1], e2[2] / c2[2], e2[3] / c2[3], "当たり" if hit else "外れ"))
    res[keys[3]] = hit
    hit = valid and all(3.7 <= x <= 4.3 for s_ in ("N1", "N2") for x in sl(s_, "C5"))
    print("W4：最小の幅：傾き N1 %s、N2 %s  %s" % ("・".join("%.3f" % x for x in sl("N1", "C5")), "・".join("%.3f" % x for x in sl("N2", "C5")), "当たり" if hit else "外れ"))
    res[keys[4]] = hit
    return res


def measure_spec():
    """測るだけ：A の本の「前提の行」「時間の次数の行」「近くの値」に当たる量（92.3 節の表に写す数）。"""
    for sol in ("N1", "N2"):
        ra, rb = run(256, 8192, sol, "C10"), run(256, T16, sol, "C10")
        d = max(float(np.abs(ra["field"][0] - rb["field"][0]).max()), float(np.abs(ra["field"][1] - rb["field"][1]).max()))
        print("前提（#469 の (a)）・主・%s・N = 256：T/8192 と T/16384 の場の差の最大 %.3e、÷ 3 = %.3e、誤差 e(256) = %.6e、比 %.2e（線 0.01）" % (sol, d, d / 3, rb["error"], d / 3 / rb["error"]))
    for form, nm in (("C10", "主"), ("L", "対照")):
        fs = [run(64, st, "N1", form)["field"] for st in (16, 32, 64, 128)]
        dd = [max(float(np.abs(fs[i][0] - fs[i + 1][0]).max()), float(np.abs(fs[i][1] - fs[i + 1][1]).max())) for i in range(3)]
        print("時間の次数・%s・N1・N = 64：T/16・32・64・128 の場の差 %s、比 %.4f・%.4f" % (nm, "・".join("%.6e" % x for x in dd), dd[0] / dd[1], dd[1] / dd[2]))
    for form, nm in FORMS:
        print("右辺 0 の 1 ステップのノルム − 1（N = 64、全ての x のモード）・%s：T/16384 %+.1e、T/16 %+.1e" % (nm, amplification(64, T16, form) - 1.0, amplification(64, 16, form) - 1.0))
    p = W.PAIRS["L"](64)
    print("対照 (L) の H_v ÷ h（壁の頂点・1..7。粘着壁では、壁の頂点の重みを使う）：%s" % "・".join("%.10f" % x for x in p["Hv"][:8]))
    p = W.PAIRS["C10"](64)
    print("主の形の H_v ÷ h（壁の頂点・1..6）：%s" % "・".join("%.12f" % x for x in p["Hv"][:7]))




if __name__ == "__main__":
    entry10(tools, main, {"spec": measure_spec}, PRED, TOOLS, __file__)
