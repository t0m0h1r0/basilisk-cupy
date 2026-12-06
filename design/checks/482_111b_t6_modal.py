"""#482 順 111 の直し（#518 の 75.2 節：周期の `T₆` の M2 の空間の誤差の見込み）。門つき（`_template.entry8`）。
方式：**CCD の結合の系から導いた対と粘性**（CCD そのものではない）。周期・一様・単相・Stokes（`prototypes/g1/periodic.py` の形：
      `(I − b ν L) q + b G φ = r`、`D₀ T q = 0`、`G = T G₀`）。`L` = ライブラリの周期の CCD の 2 階 `D₂` の記号の和。
      `T₄ = 1 + κ₂/24`（いまの形：CCD の 2 階の作用素から導いた `I − (h²/24) D₂`）、`T₆ = 15/8 − (7/16) κ₁ cot(θ/2) − κ₂/32`（1 回の結合の解きの
      `(f′, f″)` から作る面の勾配。75.2 節）。κ₁・κ₂ は、ライブラリの `ccd_matrices(n, h, periodic, periodic)` の巡回の行列の 1 列目の FFT。
何を計算するか（**時間の刻みは無い。流す実験ではない**）：モードごとの半離散の式の、時間について厳密な解。
      `q′ = Π(λ q + f̂ e^{−t})`、`Π = I − g cᵀ/(c·g)`（`g = (T G₀)`、`c = (D₀ T)`、`λ = ν L`：モードごとにスカラー）
      ⇒ `q(t) = e^{λt} Π q(0) + Π f̂ (e^{λt} − e^{−t})/(λ + 1)`。
      製造解・右辺・読むノルムは `prototypes/g1/formal.py` の `_fields`（26 行の `SOLUTIONS`、44〜68 行）と `run_P` 89 行（両成分の最大の誤差、
      厳密な双対の体積の平均に対して、t = T）。
なぜ台本にするか：75.2 節の初めの版は、係数を、符号を出さずに幅「9e-3（0.8〜1.0e-2）」で書いて A の本の見込みに写された（6.1a）。
      ほかの担当の本の見込みに写す数は、既知の答えの行を通った計算から出す。

型（見込みを当てる配置の型）
  (P6) 周期・一様・M2・`T₆` + CCD の `D₂`。
道具の行（`--tools`）
  (K1) 既知の答え：`T₄` + CCD の `D₂` の M2 が、main の記録 `docs/figures/g1_ccd_periodic.json` の `space_M2.errors`（N = 32・64・128・256、
       T/32768。C・E の確かめ済み）に、相対 2 % 以内（記録の時間の誤差は 1e-11 以下：N = 256 で 0.6 %）。
  (K2) 既知の答え：`T₄` + CCD の `D₂` の M1 が、main の記録 `docs/figures/g1_ccd_m1s.json` の `M1s.M1s-3.errors`（N = 16・24・32、16384 ステップ）
       に、相対 2 % 以内（記録の時間の誤差 1.9e-11：N = 32 で 0.2 %）。
  (S1 感度) 作用素を替えると値が動く：CD の G1（`periodic.symbols` のまま）の M2、N = 64 が、記録 `compare.M2_n64.cd`（3.0844e-6）に 2 % 以内で、
       CCD の値の 5 倍以上。
  (T3) 構造：拘束 `D₀ T q(T) = 0`（1e-12）。t = 0 で、解は `Π q(0)`。
  (M0) 型 (P6) の最小の組の値（印字。見込みの「最小」の欄に写す）：N = 32・48 の誤差、÷ θ⁶、成分ごとの最大。

見込み：下の PRED。**段 1（このコミット）は、恒等式の見込み P0 だけ。M0 を出した後、段 2 のコミットで、P1・P2 を足して固定する。**
注意（後付けの範囲）：式の値 `8.09e-3 θ⁶` は、C の独立の半離散の値（#566 の 7454424777：8.0e-3）を見た後に、符号を取り直した物。P1 は、
      「D の式（1 次の摂動）と、この台本（モードごとの厳密な解）が合うか」の読みで、C の値に対しては後付け。A の本（#566）は流れていない。

実行の記録
  段 1 の初めの版（03ea677。`--tools`）：道具の行 K1・K2・S1 が外れ（この台本 ÷ 記録 = 3e5〜1e9）。原因：特解の符号の誤り
    （`(e^{−t} − e^{λt})/(λ + 1)` と書いた。正しくは `(e^{λt} − e^{−t})/(λ + 1)`）。既知の答えの行が止めた。読む行は流していない。
"""
from __future__ import annotations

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

from prototypes.g1 import formal as F  # noqa: E402
from prototypes.g1 import periodic as P  # noqa: E402

NU, T_END = P.NU, P.T_END
TYPES = ["周期・一様・M2・T₆"]

# main の記録の値（C・E の確かめ済み。ファイルと鍵は頭の注）
REC_M2_T4 = {32: 6.232024670482783e-06, 64: 4.055118486556708e-07, 128: 2.5598284714156705e-08, 256: 1.6040450079302104e-09}
REC_M1_T4 = {16: 5.652482565343675e-07, 24: 5.022565285894842e-08, 32: 8.992474431757103e-09}
REC_M2_CD_64 = 3.0844499399051983e-06
COEF = 8.09e-3                                   # 75.2 節の式（符号つき。θ → 0）

TOOLS = {
    "K1": {"長さ": "N = 32・64・128・256（記録と同じ格子）"},
    "K2": {"長さ": "N = 16・24・32（記録と同じ格子）"},
    "S1 感度": {"長さ": "N = 64"},
    "T3": {"長さ": "N = 32・64"},
    "M0": {"長さ": "N = 32・48（印字だけ）"},
}

PRED = {
    "P0 M1（k_x = k_y）では、T を替えても誤差は変わらない（拘束が T に依らない）": {
        "線": "M1、N = 16・32：`T₄` と `T₆` の誤差の相対の差 ≤ 1e-6",
        "見積もり": "M1 のモードは (±K, ±K) だけ：`T_x = T_y` なので、`Π = I − g cᵀ/(c·g)` から T が約分される（60.2 節の E3 と同じ代数）",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5（式に入れる。刻みは無い）",
        "退化": "該当しない",
        "床": "該当しない：恒等式。誤差 9e-9 に対して丸め 1e-15（相対 1e-7）で、線 1e-6 はその 10 倍",
        "型": ["周期・一様・M2・T₆"],
        "最小": {"周期・一様・M2・T₆": "該当しない：見積もりではなく恒等式（代数）の値。この読む行そのものが最小の組"},
    },
}


# ----------------------------------------------------------- 記号と、半離散の厳密な解 -----------------------------------------------------------
def ccd_symbols(n):
    """ライブラリの周期の CCD の行列の記号：κ₁（1 階：i κ₁/h）、κ₂（2 階：−κ₂/h²）。numpy の FFT の順。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    h = 1.0 / n
    D1, D2 = ccd_matrices(n, h, "periodic", "periodic")[:2]
    D1 = np.asarray(D1.todense() if hasattr(D1, "todense") else D1)
    D2 = np.asarray(D2.todense() if hasattr(D2, "todense") else D2)
    k1 = np.fft.fft(D1[:, 0]).imag * h
    k2 = -np.fft.fft(D2[:, 0]).real * h * h
    return k1, k2


def symbols(n, tmode):
    """tmode: "CD"（G1 のまま）・"T4"・"T6"（どちらも粘性は CCD の D₂）。"""
    S = P.symbols(n)
    if tmode == "CD":
        return S
    h = 1.0 / n
    th = 2 * np.pi * np.fft.fftfreq(n)
    k1, k2 = ccd_symbols(n)
    if tmode == "T4":
        T1 = 1.0 + k2 / 24.0
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            T1 = 15.0 / 8.0 - (7.0 / 16.0) * k1 / np.tan(th / 2) - k2 / 32.0
        T1[0] = 1.0                                  # θ → 0 の極限（κ₁ cot(θ/2) → 2）
    X = lambda a: a[:, None] + 0 * th[None, :]      # noqa: E731
    Y = lambda a: a[None, :] + 0 * th[:, None]      # noqa: E731
    S.update({"Tx": X(T1), "Ty": Y(T1), "L": X(-k2 / h ** 2) + Y(-k2 / h ** 2)})
    return S


def modal(n, sol, tmode, t=T_END):
    """時間について厳密な半離散の解の、t での誤差（両成分の最大。`formal.run_P` と同じノルム）。"""
    terms = F.SOLUTIONS[sol]
    S = symbols(n, tmode)
    q0 = [np.fft.fft2(a) for a in F._fields(n, 0.0, terms, False, "q")]
    f0 = [np.fft.fft2(a) for a in F._fields(n, 0.0, terms, False, "f")]
    lam = NU * S["L"]
    gx, gy = S["Tx"] * S["Gx"], S["Ty"] * S["Gy"]
    cx, cy = S["Dx"] * S["Tx"], S["Dy"] * S["Ty"]
    den = cx * gx + cy * gy
    nz = np.abs(den) > 1e-300

    def proj(rx, ry):
        phi = np.where(nz, (cx * rx + cy * ry) / np.where(nz, den, 1.0), 0.0)
        return rx - gx * phi, ry - gy * phi

    a, b = proj(*q0), proj(*f0)
    el = np.exp(lam * t)
    w = (el - math.exp(-t)) / (lam + 1.0)       # q_p = −b e^{−t}/(1 + λ)：`q′ = λ q + b e^{−t}` の特解
    q = [el * a[c] + w * b[c] for c in (0, 1)]
    ex = F._fields(n, t, terms, False, "q")
    u = [np.fft.ifft2(q[c]).real for c in (0, 1)]
    eu, ev = float(np.abs(u[0] - ex[0]).max()), float(np.abs(u[1] - ex[1]).max())
    div = float(np.abs(np.fft.ifft2(cx * q[0] + cy * q[1])).max())
    return {"error": max(eu, ev), "u": eu, "v": ev, "div": div}


def theta6(n):
    return (2 * math.pi / n) ** 6


def slope(e0, e1, n0, n1):
    return math.log(e0 / e1) / math.log(n1 / n0)


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    r = {n: modal(n, "M2", "T4")["error"] / v for n, v in REC_M2_T4.items()}
    ok["K1"] = all(abs(x - 1) <= 0.02 for x in r.values())
    print("(K1) T₄・M2：この台本 ÷ 記録 = %s  %s" % ("・".join("%.4f" % r[n] for n in sorted(r)), "当たり" if ok["K1"] else "外れ"))
    r = {n: modal(n, "M1", "T4")["error"] / v for n, v in REC_M1_T4.items()}
    ok["K2"] = all(abs(x - 1) <= 0.02 for x in r.values())
    print("(K2) T₄・M1：この台本 ÷ 記録 = %s  %s" % ("・".join("%.4f" % r[n] for n in sorted(r)), "当たり" if ok["K2"] else "外れ"))
    cd, c4 = modal(64, "M2", "CD")["error"], modal(64, "M2", "T4")["error"]
    ok["S1 感度"] = abs(cd / REC_M2_CD_64 - 1) <= 0.02 and cd >= 5 * c4
    print("(S1 感度) CD の G1・M2・N = 64：%.4e（記録 %.4e、比 %.4f）、CCD の %.2f 倍  %s"
          % (cd, REC_M2_CD_64, cd / REC_M2_CD_64, cd / c4, "当たり" if ok["S1 感度"] else "外れ"))
    dv = max(modal(n, "M2", tm)["div"] for n in (32, 64) for tm in ("T4", "T6"))
    t0 = max(modal(n, "M2", "T6", t=0.0)["error"] for n in (32, 64))
    ok["T3"] = dv <= 1e-12 and t0 <= 1e-2
    print("(T3) 拘束の残差の最大 %.1e、t = 0 の `Π q(0) − q(0)` の最大 %.2e  %s" % (dv, t0, "当たり" if ok["T3"] else "外れ"))
    m = {n: modal(n, "M2", "T6") for n in (32, 48)}
    print("(M0) (P6) T₆・M2：N = 32・48 の誤差 %.4e・%.4e（÷ θ⁶ = %.4e・%.4e）、傾き %.2f。成分（u／v）÷ θ⁶：N = 32 %.3e／%.3e、N = 48 %.3e／%.3e"
          % (m[32]["error"], m[48]["error"], m[32]["error"] / theta6(32), m[48]["error"] / theta6(48),
             slope(m[32]["error"], m[48]["error"], 32, 48), m[32]["u"] / theta6(32), m[32]["v"] / theta6(32),
             m[48]["u"] / theta6(48), m[48]["v"] / theta6(48)))
    ok["M0"] = True
    return ok


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def main():
    res = {}
    d = [abs(modal(n, "M1", "T6")["error"] / modal(n, "M1", "T4")["error"] - 1) for n in (16, 32)]
    hit = all(x <= 1e-6 for x in d)
    print("P0：M1 の T₆ と T₄ の誤差の相対の差 %.1e・%.1e（N = 16・32）  %s" % (d[0], d[1], "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("P0")][0]] = hit
    return res


if __name__ == "__main__":
    entry8(tools, main, {}, PRED, TOOLS, __file__)
