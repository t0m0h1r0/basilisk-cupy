"""#482 順 107 の足し（#557 の正式の本：比 1e3 の内部の傾きが、流し直しで再現しない〔E 7455727045〕。F 7455733487 の「見込みの側の確かめ」）。
門つき（`_template.entry8`）。#518 の 70.5 節。
方式：模型 (d)（**CCD の結合の系の 2 階の作用素から導いた `T = I − (h²/24)D₂` を、随伴の対に使う形**。CCD そのものではない）に、右辺の直し
      （h²・h³ の項）を足した形。1 次元・定常・静止の界面。`482_107_jump_h3.py` の `run(corr=3)` と同じ式（その台本の関数を呼ぶ）。
何を確かめるか：倍精度で組み立てた行列 `L = Dm T diag(b) Tᵀ Gd / h` の要素の丸めが、比 1e3 で、内部の誤差（h⁴：n = 784 で 5e-10）と同じ桁の
      乱れを作る（E・A の観測）。**D の見方：`L` を組み立てずに、流束の形のまま `Dm(T(b ∘ (Tᵀ(Gd u))))/h` を拡張精度（x86 の 80 ビット、
      ε = 1.1e-19）で当てて残差を取れば、要素の丸めは入らない。** 倍精度の解きを前処理にした反復改良で、その残差を 0 にする：得られる解は、
      「倍精度の数として与えた T・R・右辺で決まる方式」の、丸めの無い解（丸め ≈ 1e-19 × r × n）。
      b は拡張精度で `1/(Tᵀ R)`、R = h/β（界面の区間は a h/β_左 + (1 − a) h/β_右）。T は倍精度の値をそのまま（方式の定義）。
格子・位相・比は、A の正式の本（`prototypes/iface1d/adjoint.py` の `SPEC_QS`・`SPEC_PHASES`）と同じ：n = 144・272・400・528・656・784、
      位相 a = 1/8・1/4・3/8・1/2（2 つの界面とも a）。読む量：内部（界面から 1/16 より遠い節点）の L∞ の誤差（定数は内部の平均で固定）
      ÷ max|u|（A の「Q1c・[内部]・L∞」と同じ取り方：`prototypes/iface1d/adjoint.py` の `_norms` 390〜398 行は、全体の max|ref|、
      `ref = u` で割る。`482_107` の `run` の `inner` は max|u − 平均| で割るので、値は 0.63 倍ほど違う）。

型（見込みを当てる配置の型）
  (r10) 比 10、(r1e3) 比 1e3。
道具の行（`--tools`）
  (K1) 既知の答え：比 10・位相 1/2・n = 784 の内部の誤差（倍精度の縁つきの解き＝A と同じ解き方、と、拡張精度）が、A の記録を E が流し直した
       値 5.604e-10（#557 の 7455727045。A の記録は 5.61e-10）に 1 % 以内。
  (K2) 比 10 では、拡張精度の解と倍精度の解の内部の誤差が、相対 1e-2 以内（比 10 は丸めが小さい：E の観測 0.1 %）。
  (K3) 反復改良の収束：比 1e3・n = 784 で、流束の形の残差（拡張精度）の最大 ÷ max|右辺| が 1e-12 以下
       （見積もり：ε_拡張 × r × n² × max|u| ÷ max|f| = 1.1e-19 × 1e3 × 6.1e5 × 0.1 ÷ 19 ≈ 4e-13）、かつ、反復 5 回と 8 回の内部の誤差の差 ≤ 1e-14。
  (S1 感度) 丸めが見える：比 1e3・n = 784・位相 1/2 で、|倍精度の解の内部の誤差 − 拡張精度の解の内部の誤差| ≥ 1e-12
       （値そのものは印字しない：見込み Q1 の前なので、差だけ）。
  (M0) 型ごとの最小の組（n = 272・400。n = 144 は内部の誤差が 5e-5 で、漸近の前：初めの版の M0 で見た）：拡張精度の解の内部の誤差と傾き、倍精度との差。

見込み：下の PRED。**段 1（このコミット）は、構造の見込み Q0 だけ。M0 を出した後、段 2 のコミットで Q1〜Q3 を足して固定する。**

実行の記録
  段 1 の初めの版（b238177。`--tools`）：K1・K3 が外れ。読む行は流していない。
    K1：倍精度 8.8940e-10 ÷ E の値 5.604e-10 = 1.587。原因：割る数が違った（D は max|u − 平均|、A は max|u|）。A の定義に合わせた。
    K3：残差 7.6e-14（線 1e-15）。線を、見積もりを計算せずに置いていた（D の誤り）。拡張精度の残差そのものの丸めは
        ε × r × n² × max|u| ÷ max|f| ≈ 4e-13：線を 1e-12 にし、反復 5 回と 8 回で内部の誤差が変わらない事（1e-14）を足した。
    M0 の n = 144 → 272 の傾きは 10.7（n = 144 は漸近の前）：M0 を n = 272・400 に替えた。
  段 1 の 2 つ目の版（8b308f9。`--tools`）：K1 が外れ（倍精度の最小二乗の解き 5.5465e-10 ÷ 5.604e-10 = 0.9897。線 1 %）。拡張精度は 5.5995e-10
    （0.9992）。原因：D の倍精度の解きは最小二乗（`482_107` と同じ）で、A の縁つきの解きと違う：最小二乗の解きは、比 10 でも拡張精度から
    1 % 離れる。倍精度の側を A と同じ縁つきの解きに替え、既知の答えは「縁つきの倍精度」と「拡張精度」の両方に当てる。最小二乗の値は印字に残す。
  段 1（896906e。`--tools`、約 1 秒）：道具の行は全て当たり。
    (K1) 比 10・位相 1/2・n = 784：倍精度（縁つき）5.6128e-10、拡張精度 5.5995e-10（E の値との比 1.0016・0.9992）。最小二乗の解き 5.5465e-10
    (K2) 比 10：拡張精度と倍精度の相対の差 2.4e-03
    (K3) 比 1e3・n = 784：流束の形の残差 ÷ max|右辺| = 7.6e-14、反復 5 回と 8 回の内部の誤差の差 2.1e-25
    (S1) 比 1e3・n = 784・位相 1/2：|倍精度 − 拡張精度| = 4.41e-11
    (M0) (r10) 位相 1/4：n = 272・400 で 3.6246e-08・6.8234e-09（傾き 4.33）。倍精度との差 1.4e-14・6.5e-14
    (M0) (r1e3) 位相 1/4：n = 272・400 で 3.5982e-08・6.7533e-09（傾き 4.34）。倍精度との差 7.5e-13・5.5e-13
  段 2（7c66cda。見込み Q1〜Q4 を固定）→ 読む行（`--read`、数秒）：見込み 5 本、外れ 1 本（Q2）。`--ack … 1`。
    Q0 当たり：比 1 の直しの項は 0、|拡張精度 − 倍精度| 3.7e-14・5.3e-14
    Q1 当たり：拡張精度の解の傾き（528 → 656、656 → 784）は、比 1e3・比 10 の 4 つの位相とも 3.999〜4.000。
       比 1e3 の誤差（528・656・784）：位相 1/8 2.3818e-09・9.9979e-10・4.9013e-10｜1/4 2.2257e-09・9.3428e-10・4.5806e-10｜
                                    3/8 2.6896e-09・1.1290e-09・5.5350e-10｜1/2 2.7471e-09・1.1531e-09・5.6518e-10
       比 10 の誤差：1/8 2.2947e-09・9.6318e-10・4.7218e-10｜1/4 2.2487e-09・9.4392e-10・4.6277e-10｜3/8 2.6693e-09・1.1205e-09・5.4932e-10｜
                    1/2 2.7219e-09・1.1423e-09・5.5995e-10
    Q2 外れ：比 1e3 ÷ 比 10 ＝ 0.9898〜1.0380（線 [0.95, 1.03]）。位相 1/8 が 1.038。見積もりは位相 1/4 の最小の組だけから置いた
       （型を比だけで分け、位相で分けなかった：1 つの位相の値を、4 つの位相に当てた D の誤り）。
    Q3 当たり：|倍精度 − 拡張精度|、比 1e3（位相 × n = 528・656・784）：8.81e-12・3.27e-12・8.49e-12｜3.25e-11・3.99e-12・2.50e-11｜
       4.04e-11・9.33e-12・3.53e-11｜6.11e-11・2.21e-11・4.41e-11。比 10：2.0e-13〜1.33e-12。÷ (r n 1.1e-16) の最大 1.05（比 1e3）・1.55（比 10）
    Q4 当たり：比 1e3・n = 784 の |丸めた L の厳密な解 − 拡張精度| ＝ 5.27e-12・1.73e-11・2.81e-11・3.18e-11（位相 1/8〜1/2）
  測るだけの行（e655955。`--measure table`・`--measure floors`、各 数秒〜十数秒）：値は #518 の 70.5 節の 2 つの表。
    table：比 1e3 の倍精度（縁つき）の n = 784 の誤差 4.8164e-10・4.8304e-10・5.8882e-10・6.0928e-10、最後の傾き 4.079・3.677・3.698・3.470
           （A の記録の値と同じ）。拡張精度の傾きは、比 1e3・1e-3・0.1 の 12 組で 3.992〜4.001。
    floors：比 1e3 の真の乱れ（n = 784）8.49e-12・2.50e-11・3.53e-11・4.41e-11。床 (rel) はその 1.08〜1.61 倍、床 (row) は 2.9〜4.3 倍。
            傾きの幅 (rel) 0.10・0.38・0.46・0.66、(row) 1.03・3.74・4.92・3.59。比 10：床 (rel) は真の乱れの 0.27〜0.45 倍。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry8  # noqa: E402

_spec = importlib.util.spec_from_file_location("p107", os.path.join(_here, "482_107_jump_h3.py"))
P107 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P107)
P101 = P107.P101
LD = np.longdouble

TYPES = ["比 10", "比 1e3"]
GRIDS = (144, 272, 400, 528, 656, 784)
PHASES = (0.125, 0.25, 0.375, 0.5)
REC_E_R10 = 5.604e-10                             # #557 の E 7455727045：位相 0.5・比 10・n = 784 の流し直しの値

TOOLS = {
    "K1": {"長さ": "n = 784（記録と同じ格子）"},
    "K2": {"長さ": "n = 784"},
    "K3": {"長さ": "n = 784（最も厳しい組：比 1e3）"},
    "S1 感度": {"長さ": "n = 784"},
    "M0": {"長さ": "n = 272・400（印字だけ）"},
}

PRED = {
    "Q0 比 1 では、右辺の直しは 0 で、拡張精度の解と倍精度の解の内部の誤差は同じ": {
        "線": "比 1、位相 1/4・n = 272・528：直しの項 J₁ = J₂ = 0（厳密に 0）、|拡張精度 − 倍精度| の内部の誤差の差 ≤ 1e-12",
        "見積もり": "J_Γ は [1/β] に比例（#518 の 69 節の式）：比 1 で 0。丸めの乱れは r × n × 1e-16 の桁（比 1・n = 528 で 5e-14）",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "該当しない",
        "床": "該当しない：差そのものが丸めの量。線 1e-12 は見積もり 5e-14 の 20 倍",
        "型": ["比 10"],
        "最小": {"比 10": "該当しない：比 1 は、型 (r10)・(r1e3) の外の対照（式の恒等式 [1/β] = 0）。この読む行そのものが最小の組"},
    },
    # ---- 段 2（道具の行 M0〔版 896906e〕の後に足して固定。Q0 は変えていない。比 1e3 の n ≥ 528 の拡張精度の値は、まだ見ていない）
    "Q1 丸めの無い解では、比 1e3 でも内部は 4 次（比 10 と同じ）": {
        "線": "拡張精度の解、比 1e3、位相 1/8・1/4・3/8・1/2 の全てで、内部の L∞ の誤差の傾き 528 → 656、656 → 784 が共に [3.8, 4.2]。"
              "比 10 の同じ 8 つの傾きも [3.8, 4.2]",
        "見積もり": "直した後の内部の誤差は、J_Γ（[1/β] に比例）を消した残りの h⁴ の項。r → ∞ の極限は正則（β の大きい相の中は u′ = F/β → 0、"
                  "流束の定数は ΣJ ÷ ΣR で有界）：比 10 と同じ次数。比 10 は A の記録で 3.98〜4.01（16 組）",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "該当しない：拡張精度の解の丸めは 1e-14 の桁（K3）で、読む誤差 5e-10 の 1e-4 以下",
        "床": 1000,
        "型": ["比 10", "比 1e3"],
        "最小": {"比 10": {"組": "この台本の M0：位相 1/4、n = 272 → 400 の傾き 4.33（誤差 3.6246e-8・6.8234e-9）", "値": 4.33, "式": 4.0},
                 "比 1e3": {"組": "この台本の M0：位相 1/4、n = 272 → 400 の傾き 4.34（誤差 3.5982e-8・6.7533e-9）", "値": 4.34, "式": 4.0}},
    },
    "Q2 丸めの無い解では、比 1e3 の内部の誤差は、比 10 の値とほぼ同じ": {
        "線": "拡張精度の解、位相 4 つ × n = 528・656・784（12 組）：比 1e3 の誤差 ÷ 比 10 の誤差 が [0.95, 1.03]",
        "見積もり": "Q1 と同じ（極限が正則）。M0：0.9927（n = 272）・0.9897（n = 400）",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "該当しない",
        "床": 1000,
        "型": ["比 10", "比 1e3"],
        "最小": {"比 10": {"組": "この台本の M0：位相 1/4・n = 400 の誤差 6.8234e-9（割る数）", "値": 6.8234e-9, "式": 6.8234e-9},
                 "比 1e3": {"組": "この台本の M0：位相 1/4・n = 272・400 の、比 1e3 ÷ 比 10 ＝ 0.9927・0.9897", "値": 0.9897, "式": 1.0}},
    },
    "Q3 倍精度（縁つきの解き）の丸めの乱れは、3 × r × n × 1.1e-16 以下で、比 1e3 の最後の格子では 1e-11 を超える": {
        "線": "|倍精度 − 拡張精度| の内部の誤差の差：位相 4 つ × n = 528・656・784 で、比 1e3・比 10 とも 3 × r × n × 1.1e-16 以下"
              "（n = 784：比 1e3 で 2.6e-10、比 10 で 2.6e-12）。かつ、比 1e3・n = 784 の 4 つの位相の最大が 1e-11 以上",
        "見積もり": "硬い相（β = r）の流束 b ∘ (Tᵀ Gd u) で、u の差の丸め ε|u| が b ≈ r n 倍される：流束の乱れ ≈ r n ε|u|。それが流束の定数を動かし、"
                  "β = 1 の相の内部を、長さ × その分だけ動かす。係数は組で散る（道具の行：0.51〔比 1e3・784・位相 1/2〕、0.01〜0.03〔272・400・位相 1/4〕、"
                  "比 10 で 0.15〜1.6）：上限の係数を 3 と置く",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "該当しない",
        "床": "該当しない：読む量そのものが丸めの乱れ。拡張精度の側の丸め 1e-14（K3）に対して、線の下端 1e-11 は 1000 倍",
        "型": ["比 10", "比 1e3"],
        "最小": {"比 10": {"組": "この台本の K2・M0：比 10 の差 1.3e-12（784・位相 1/2）、1.4e-14・6.5e-14（272・400・位相 1/4）＝ r n ε の 1.6・0.05・0.15 倍", "値": 1.6, "式": 3.0},
                 "比 1e3": {"組": "この台本の S1・M0：比 1e3 の差 4.41e-11（784・位相 1/2）、7.5e-13・5.5e-13（272・400・位相 1/4）＝ r n ε の 0.51・0.025・0.013 倍", "値": 0.51, "式": 3.0}},
    },
    "Q4 組み立てた L で残差を取る反復改良は、丸めを除かない（行列の要素の丸めが残る）": {
        "線": "比 1e3・n = 784・位相 4 つ：|「丸めた L の厳密な解」− 拡張精度（流束の形）| の内部の誤差の差の、4 つの位相の最大が 1e-11 以上",
        "見積もり": "反復改良は「倍精度で組み立てた L」の解に収束する。Q3 の乱れの源は、解き手ではなく L の要素の丸め。"
                  "A の手元の試し（#557 の 7455762156 の 2：改良 2 回でも傾きは 3.38〜3.61）と同じ向き：**その観測を見た後の見込み**",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "該当しない",
        "床": "該当しない：Q3 と同じ",
        "型": ["比 1e3"],
        "最小": {"比 1e3": {"組": "この台本の S1：比 1e3・784・位相 1/2 の、倍精度（縁つき）と拡張精度の差 4.41e-11（Q4 の量そのものは道具の行に無い："
                                "同じ組の、解き手の誤差つきの量）", "値": 4.41e-11, "式": 1e-11}},
    },
}


# ----------------------------------------------------------- 組み立てと、2 つの解き方 -----------------------------------------------------------
def setup(n, a, r, corr=3):
    ph = (a, a)
    L, b, T, info = P101.build(n, ph, r, "adjoint")
    g1, g2, a1, a2, x1, x2, beta, R = info
    x, u, f = P101.exact(n, ph, r)
    gam = np.zeros(n)
    if corr and r != 1.0:
        J1, J2 = P107.jumps(n, ph, r, corr)
        gam[g1], gam[g2] = -J1, -J2
    dph = np.minimum(np.abs(np.mod(x - x1 + 0.5, 1.0) - 0.5), np.abs(np.mod(x - x2 + 0.5, 1.0) - 0.5))
    return dict(n=n, r=r, L=L, b=b, T=T, info=info, u=u, f=f, gam=gam, inner=dph > 1.0 / 16.0)


def inner_err(S, sol):
    e = np.asarray(sol, float) - S["u"]
    e = e - e[S["inner"]].mean()
    return float(np.abs(e[S["inner"]]).max() / np.abs(S["u"]).max())       # A の `_norms` と同じ：全体の max|u| で割る


def solve64(S, how="bordered", L=None):
    """倍精度（組み立てた L）。how = "bordered"：A の `adjoint.solve` 135〜143 行と同じ縁つきの行列の解き（u_0 を固定）。
    how = "lstsq"：`482_107` の `run` と同じ最小二乗。"""
    n = S["n"]
    h = 1.0 / n
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
    rhs = S["f"] + (Dm @ S["T"] @ (S["b"] * (S["T"].T @ S["gam"]))) / h
    if how == "lstsq":
        return np.linalg.lstsq(S["L"], rhs - rhs.mean(), rcond=1e-13)[0]
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = S["L"] if L is None else L
    A[:n, n] = 1.0
    A[n, 0] = 1.0
    return np.linalg.solve(A, np.r_[rhs, S["u"][0]])[:n]


def _dm(v):
    return v - np.roll(v, 1)


def _gd(v):
    return np.roll(v, -1) - v


def factored(S):
    """拡張精度の、流束の形の作用素と右辺。T は倍精度の値をそのまま拡張精度に（方式の定義）。b・R・h は拡張精度で作る。"""
    n, r = S["n"], S["r"]
    g1, g2, a1, a2, x1, x2, beta, R = S["info"]
    h = LD(1) / LD(n)
    Rl = h / beta.astype(LD)
    Rl[g1] = LD(a1) * h + (LD(1) - LD(a1)) * h / LD(r)
    Rl[g2] = LD(a2) * h / LD(r) + (LD(1) - LD(a2)) * h
    Tl = S["T"].astype(LD)
    bl = LD(1) / (Tl.T @ Rl)
    gam = S["gam"].astype(LD)

    def apply(v):
        return _dm(Tl @ (bl * (Tl.T @ _gd(v)))) / h

    rhs = S["f"].astype(LD) + _dm(Tl @ (bl * (Tl.T @ gam))) / h
    return apply, rhs - rhs.mean()


def refine(S, apply, rhs, iters=8, mode="factored"):
    """倍精度の解き（縁つきの行列の LU）を前処理にした反復改良。mode = "factored"：残差は流束の形（拡張精度）。
    mode = "rounded"：残差は、倍精度で組み立てた L を拡張精度に写した物（＝丸めた行列の、丸めの無い解に収束する）。"""
    from scipy.linalg import lu_factor, lu_solve
    n = S["n"]
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = S["L"]
    A[:n, n] = 1.0
    A[n, 0] = 1.0
    lu = lu_factor(A)
    Ll = S["L"].astype(LD) if mode == "rounded" else None
    op = (lambda v: Ll @ v) if mode == "rounded" else apply
    sol = np.zeros(n, LD)
    hist = []
    for _ in range(iters):
        res = rhs - op(sol)
        res = res - res.mean()
        hist.append(float(np.abs(res).max() / np.abs(rhs).max()))
        d = lu_solve(lu, np.r_[np.asarray(res, float), 0.0])[:n]
        sol = sol + d.astype(LD)
    res = rhs - op(sol)
    hist.append(float(np.abs(res - res.mean()).max() / np.abs(rhs).max()))
    return sol, hist


def case(n, a, r, modes=("f64", "ld")):
    S = setup(n, a, r)
    out = {}
    if "f64" in modes:
        out["f64"] = inner_err(S, solve64(S))
    if "lstsq" in modes:
        out["lstsq"] = inner_err(S, solve64(S, "lstsq"))
    if "ld" in modes or "rounded" in modes:
        apply, rhs = factored(S)
        if "ld" in modes:
            sol, hist = refine(S, apply, rhs)
            out["ld"], out["res"] = inner_err(S, sol), hist[-1]
            if "conv" in modes:
                out["conv"] = abs(out["ld"] - inner_err(S, refine(S, apply, rhs, iters=5)[0]))
        if "rounded" in modes:
            sol, hist = refine(S, apply, rhs, mode="rounded")
            out["rounded"] = inner_err(S, sol)
    return out


def slope(e0, e1, n0, n1):
    return math.log(e0 / e1) / math.log(n1 / n0)


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    c10 = case(784, 0.5, 10.0, modes=("f64", "ld", "lstsq"))
    ok["K1"] = abs(c10["f64"] / REC_E_R10 - 1) <= 0.01 and abs(c10["ld"] / REC_E_R10 - 1) <= 0.01
    print("(K1) 比 10・位相 1/2・n = 784 の内部の誤差：倍精度（縁つき）%.4e、拡張精度 %.4e（E の流し直し %.3e、比 %.4f・%.4f）。最小二乗の解き %.4e  %s"
          % (c10["f64"], c10["ld"], REC_E_R10, c10["f64"] / REC_E_R10, c10["ld"] / REC_E_R10, c10["lstsq"], "当たり" if ok["K1"] else "外れ"))
    ok["K2"] = abs(c10["ld"] / c10["f64"] - 1) <= 1e-2
    print("(K2) 比 10：拡張精度 %.4e、倍精度との相対の差 %.1e  %s" % (c10["ld"], abs(c10["ld"] / c10["f64"] - 1), "当たり" if ok["K2"] else "外れ"))
    c3 = case(784, 0.5, 1e3, modes=("f64", "ld", "conv"))
    ok["K3"] = c3["res"] <= 1e-12 and c3["conv"] <= 1e-14
    print("(K3) 比 1e3・n = 784：流束の形の残差（拡張精度）÷ max|右辺| = %.1e、反復 5 回と 8 回の内部の誤差の差 %.1e  %s"
          % (c3["res"], c3["conv"], "当たり" if ok["K3"] else "外れ"))
    dd = abs(c3["f64"] - c3["ld"])
    ok["S1 感度"] = dd >= 1e-12
    print("(S1 感度) 比 1e3・n = 784・位相 1/2：|倍精度 − 拡張精度| の内部の誤差の差 %.2e  %s" % (dd, "当たり" if ok["S1 感度"] else "外れ"))
    for r, name in ((10.0, "r10"), (1e3, "r1e3")):
        m = {n: case(n, 0.25, r) for n in (272, 400)}
        print("(M0) (%s) 位相 1/4：拡張精度の内部の誤差 n = 272・400：%.4e・%.4e（傾き %.2f）。倍精度との差 %.1e・%.1e"
              % (name, m[272]["ld"], m[400]["ld"], slope(m[272]["ld"], m[400]["ld"], 272, 400),
                 abs(m[272]["f64"] - m[272]["ld"]), abs(m[400]["f64"] - m[400]["ld"])))
    ok["M0"] = True
    return ok


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def main():
    res = {}
    hit = True
    for n in (272, 528):
        S = setup(n, 0.25, 1.0)
        z = float(np.abs(S["gam"]).max())
        c = case(n, 0.25, 1.0)
        d = abs(c["f64"] - c["ld"])
        hit = hit and z == 0.0 and d <= 1e-12
        print("Q0：比 1・n = %d：直しの項の最大 %.1e、|拡張精度 − 倍精度| %.1e" % (n, z, d))
    print("Q0  %s" % ("当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("Q0")][0]] = hit
    ns = (528, 656, 784)
    C = {(r, a, n): case(n, a, r, modes=("f64", "ld", "rounded") if (r == 1e3 and n == 784) else ("f64", "ld"))
         for r in (10.0, 1e3) for a in PHASES for n in ns}
    hit = True
    for r in (10.0, 1e3):
        for a in PHASES:
            e = [C[(r, a, n)]["ld"] for n in ns]
            sl = [slope(e[0], e[1], ns[0], ns[1]), slope(e[1], e[2], ns[1], ns[2])]
            hit = hit and all(3.8 <= v <= 4.2 for v in sl)
            print("Q1：比 %g・位相 %g：拡張精度の誤差 %s、傾き %.3f・%.3f" % (r, a, "・".join("%.4e" % v for v in e), sl[0], sl[1]))
    print("Q1  %s" % ("当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("Q1")][0]] = hit
    q = {(a, n): C[(1e3, a, n)]["ld"] / C[(10.0, a, n)]["ld"] for a in PHASES for n in ns}
    hit = all(0.95 <= v <= 1.03 for v in q.values())
    print("Q2：比 1e3 ÷ 比 10（拡張精度）最小 %.4f、最大 %.4f  %s" % (min(q.values()), max(q.values()), "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("Q2")][0]] = hit
    d = {k: abs(v["f64"] - v["ld"]) for k, v in C.items()}
    co = {k: d[k] / (k[0] * k[2] * 1.1e-16) for k in d}
    top = max(d[(1e3, a, 784)] for a in PHASES)
    hit = all(v <= 3.0 for v in co.values()) and top >= 1e-11
    for r in (10.0, 1e3):
        print("Q3：比 %g：|倍精度 − 拡張精度|（位相 × n = 528・656・784）%s" % (r, "｜".join("・".join("%.2e" % d[(r, a, n)] for n in ns) for a in PHASES)))
    print("Q3：÷ (r n 1.1e-16) の最大 %.2f（比 10）・%.2f（比 1e3）、比 1e3・n = 784 の最大 %.2e  %s"
          % (max(v for k, v in co.items() if k[0] == 10.0), max(v for k, v in co.items() if k[0] == 1e3), top, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("Q3")][0]] = hit
    dr = [abs(C[(1e3, a, 784)]["rounded"] - C[(1e3, a, 784)]["ld"]) for a in PHASES]
    hit = max(dr) >= 1e-11
    print("Q4：比 1e3・n = 784：|丸めた L の厳密な解 − 拡張精度| %s  %s" % ("・".join("%.2e" % v for v in dr), "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("Q4")][0]] = hit
    return res


# ----------------------------------------------------------- 測るだけの行（見込みは無い） -----------------------------------------------------------
def measure_table():
    """A の読む最後の 3 つの格子での、拡張精度（丸めの無い解）と倍精度（縁つき）の内部の誤差と傾き。比 1e3・1e-3・0.1。"""
    ns = (528, 656, 784)
    for r in (1e3, 1e-3, 0.1):
        for a in PHASES:
            c = [case(n, a, r) for n in ns]
            el, ef = [x["ld"] for x in c], [x["f64"] for x in c]
            print("比 %g・位相 %g：拡張精度 %s（傾き %.3f・%.3f）｜倍精度 %s（傾き %.3f・%.3f）"
                  % (r, a, "・".join("%.4e" % v for v in el), slope(el[0], el[1], 528, 656), slope(el[1], el[2], 656, 784),
                     "・".join("%.4e" % v for v in ef), slope(ef[0], ef[1], 528, 656), slope(ef[1], ef[2], 656, 784)))


def measure_floors():
    """床の作りの確かめ：真の丸めの乱れ（|倍精度 − 拡張精度|）を、行列の揺れで作る床が覆うか。n = 656・784、比 1e3・10・1e-3。
    揺れ (rel)：L の各要素 × (1 + 1e-16 ξ)（A・E の試しと同じ。倍精度では 1 + 1e-16 ξ は |ξ| > 1.1 の時だけ 1 から動く）。
    揺れ (row)：各行の max|L| × 1e-16 × ξ を、0 でない要素に足す（A の案 A2）。ξ は標準正規、種 0・1・2。"""
    for r in (1e3, 10.0, 1e-3):
        for a in PHASES:
            S = {n: setup(n, a, r) for n in (656, 784)}
            base = {n: inner_err(S[n], solve64(S[n])) for n in S}
            true = {}
            for n in S:
                apply, rhs = factored(S[n])
                true[n] = inner_err(S[n], refine(S[n], apply, rhs)[0])
            out = {}
            for kind in ("rel", "row"):
                ev = {n: [] for n in S}
                for seed in (0, 1, 2):
                    for n in S:
                        rng = np.random.default_rng(1000 * seed + n)
                        L = S[n]["L"]
                        xi = rng.standard_normal(L.shape)
                        Lp = L * (1.0 + 1e-16 * xi) if kind == "rel" else L + 1e-16 * np.abs(L).max(axis=1)[:, None] * xi * (L != 0)
                        ev[n].append(inner_err(S[n], solve64(S[n], L=Lp)))
                fl = max(abs(v - base[784]) for v in ev[784])
                sl = [slope(ev[656][k], ev[784][k], 656, 784) for k in range(3)] + [slope(base[656], base[784], 656, 784)]
                out[kind] = (fl, max(sl) - min(sl))
            tr = abs(base[784] - true[784])
            print("比 %g・位相 %g：n = 784 の誤差 倍精度 %.4e・拡張精度 %.4e、真の乱れ %.2e（誤差の %.1f %%）、傾き 656 → 784 倍精度 %.3f・拡張精度 %.3f"
                  "｜床 (rel) %.2e（真の乱れの %.2f 倍、誤差 ÷ 床 = %.0f）・傾きの幅 %.2f｜床 (row) %.2e（%.2f 倍、誤差 ÷ 床 = %.0f）・傾きの幅 %.2f"
                  % (r, a, base[784], true[784], tr, 100 * tr / true[784], slope(base[656], base[784], 656, 784), slope(true[656], true[784], 656, 784),
                     out["rel"][0], out["rel"][0] / tr, base[784] / out["rel"][0], out["rel"][1],
                     out["row"][0], out["row"][0] / tr, base[784] / out["row"][0], out["row"][1]))


if __name__ == "__main__":
    entry8(tools, main, {"table": measure_table, "floors": measure_floors}, PRED, TOOLS, __file__)
