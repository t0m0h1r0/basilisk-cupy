"""#482 順 93：CCD と、保存・安定との両立の条件 ―― 恒等式と、ライブラリの実際の作用素での確かめ。門つき（`_template.entry6`）。
**ライブラリ・試作のコードは、読む・呼ぶだけ。新しい方式の候補は出さない。未監修。**

読んだコード（本文は #518 の 50 節。条件の分岐を 1 行ずつ）
  `basilisk_cupy/discretization/ccd.py`：`ccd_matrices` 84〜123 行（周期の内部の式 98〜114 行。**分岐：周期でない時は 115〜117 行の壁の行**〔`_closure_rows` 55〜81 行、係数 `ccd_coefficients.py`〕）、
    `FCCDFaceComplex.grad_f_array` 379〜403 行（面の勾配。**分岐：周期でない軸は、壁の面を 0 にする** 399〜402 行）、`face_flux` 421〜449 行（面の流束の補正 `F − (h²/24) d_nn F`。2 階は面の線の CCD：
    `reconstruction.face_ccd_matrices`。**開いていない：周期では、セルの線の CCD と同じ式と見ている（未確認。下の B3 が、随伴の一致で間接に見る）**）、`div_f` 503〜523 行（補正した流束の差分 ÷ h）。
  `prototypes/g1/periodic.py` の `symbols` 82〜92 行（G1 の `T`・`D₀`・Padé の粘性の記号）。

式（50.1〜50.3 節。c = cos θ、s = sin θ、σ = sin(θ/2)、Q = 23 + 20c + 2c²）
  (a) 随伴の対：`D = D₀T`、`G = −M⁻¹DᵀW` と置けば、`T` が何であっても、射影は質量の内積で直交、圧力の作用素 `DM⁻¹Dᵀ` は対称・半正定値。CCD で `T_CCD = I − (h²/24)D₂^{CCD}` と置いた対が、ライブラリの `div_f`・`grad_f`。
  (b) **`D₂^{CCD} = (D₁^{CCD})² − R_h`、`R_h` の記号 `15(1 − c)⁴/(Q²h²) ≥ 0`**（代数：`3(1 − c)(19 + 11c)Q − 81s²(4 + c)² = 15(1 − c)⁴`）。`R_h = BᵀB`、`B = (√15/(4h)) Q_h⁻¹δ⁴`（`Q_h` = 5 重対角 `[½, 10, 24, 10, ½]`）。
      G1（CD）でも同じ形：Padé の粘性 `= −(D₀T)ᵀ(D₀T) − R`、`R` の記号 `12(1 − c)³/((5 + c)(11 + c)²h²) ≥ 0`。
  (c) 周期・一様では `D₁^{CCD}` は歪対称（記号が純虚数）。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 答えの分かっている行：ライブラリの周期の `D1` は歪対称、`D2` は対称（どちらも、最大の成分の 1e-10 倍以内）。
    (S1 感度) `R = D1·D1 − D2` の最小の固有値の物差し：わざと `D2` を 0.999 倍すると、最小の固有値が負（最大の固有値の −1e-6 倍より小さい）になる。物差しが、半正定値の破れを見分ける。
  `--read`：見込みは PRED。 `--measure walls`：壁の閉じ方での事実。 `--measure pair`：対の記号の値。

実行の記録
  `--tools` 1 回目（コミット 3aad202）：(T1) 4.9e-15 当たり、**(S1 感度) 外れ**（D2 を 1.001 倍：最小 ÷ 最大 1.5e-17。向きが逆で、破れを作っていなかった＝組み方の誤り）。0.999 倍に直した（見込みと線は同じ）。
  `--tools` 2 回目（コミット ee788ce）：(T1) 4.9e-15 ｜ (S1 感度) 0.999 倍：最小 ÷ 最大 −5.64e-05  全て当たり
  `--read`（コミット ee788ce。見込み 4 本とも当たり）
    B1 対称からの外れ 6.2e-15、最小の固有値 ÷ 最大 −5.83e-17、記号の差 ÷ 最大 3.1e-15（最大の記号 9.8304e+03 = 9.6/h²）｜ B2 4.3e-15 ｜ B3 2.2e-16 ｜ B4 差 ÷ 最大 5.6e-15、最小の値 ÷ 最大 0.0
  `--measure walls`（測るだけ。n = 32）
    dirichlet：|D1 + D1ᵀ| 行 0・1・2・4・8・15：4.9e-01・4.9e-01・3.4e-01・8.4e-02・3.6e-03・1.5e-05 ｜ D2 の対称な部分の最大の固有値 −9.845 ｜ D2 の固有値の実部の最大 −9.870 ｜ D1 の固有値の実部の最大 3.5e-14 ｜ (D1·D1 − D2) の最小 ÷ 最大 −2.00e-04
    neumann：1.3e+00・7.6e-01・4.7e-01・1.1e-01・4.8e-03・1.9e-05 ｜ 4.866 ｜ 7.3e-14 ｜ 8.3e-07 ｜ −4.49e-02
    extrapolate：1.1e+00・9.3e-01・7.4e-01・2.0e-01・8.6e-03・3.5e-05 ｜ 5.798e+03 ｜ 1.8e-04 ｜ 2.1e-02 ｜ −1.42e-01
  `--measure pair`（測るだけ。θ = π/4・π/2・3π/4・π）：−h²DG（CCD の対）0.6163・2.4344・5.2744・7.8400 ｜ −h²D₂（CCD）0.6169・2.4783・5.8299・9.6000 ｜ −h²DG（G1 の対）0.6155・2.3802・4.6406・5.7600 ｜ 厳密 0.6169・2.4674・5.5517・9.8696
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry6  # noqa: E402

N = 32

TOOLS = {
    "T1": {"長さ": "該当しない：行列の対称性"},
    "S1 感度": {"長さ": "該当しない：行列の固有値"},
}

PRED = {
    "B1 CCD の 2 階は、1 階の 2 乗から、半正定値の作用素を引いた物": {
        "線": "ライブラリの周期の `D1`・`D2`（n = 32）で `R = D1·D1 − D2`：対称（1e-9 相対）、最小の固有値 ≥ −1e-9 × 最大の固有値、Fourier のモードでの値が `15(1 − c)⁴/(Q²h²)` と、最大の値の 1e-9 倍以内（全ての波数）",
        "見積もり": "代数：`3(1 − c)(19 + 11c)Q − 81(1 − c²)(4 + c)² = 15(1 − c)⁴`（50.2 節）",
        "感度": "S1 感度",
        "時刻": "該当しない：作用素の恒等式",
        "退化": "θ = 0 では両辺 0：絶対の差で読む（比を作らない）",
        "床": 3e6,       # 最小の 0 でない記号（θ = 2π/32）1.0e-6 ÷ `D1·D1` の丸め 3e-13
    },
    "B2 その半正定値の作用素は BᵀB と書ける": {
        "線": "`B = (√15/(4h)) Q_h⁻¹ δ⁴`（`Q_h`：周期の 5 重対角 `[½, 10, 24, 10, ½]`、`δ⁴`：2 階の差分の 2 乗）で、`BᵀB` と B1 の `R` の差が、`R` の最大の成分の 1e-8 倍以内",
        "見積もり": "`δ⁴` の記号は `4(1 − c)²`。`Q_h` の記号は `24 + 20c + cos 2θ = 23 + 20c + 2c² = Q`。`BᵀB` の記号は `(15/(16h²))·16(1 − c)⁴/Q²`",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "該当しない：行列の差を、最大の成分で割る（最大の成分は 0 でない）",
        "床": 3e6,
    },
    "B3 ライブラリの FCCD の発散と面の勾配は、周期の一様な格子で、随伴の対": {
        "線": "n = 16 の 2 次元、乱数の面の場 F（x の面）とセルの場 p：`⟨D F, p⟩ + ⟨F, G p⟩` が `|⟨D F, p⟩|` の 1e-10 倍以内（3 組）。`D` = `face_flux` の差分 ÷ h、`G` = `grad_f_array`",
        "見積もり": "`D = D₀(I − (h²/24)D₂^{面})`、`G = G₀(I − (h²/24)D₂^{セル})`、`G₀ = −D₀ᵀ`。周期では 2 つの `D₂` は同じ対称な巡回の作用素：`G = −Dᵀ`",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "`⟨D F, p⟩` が 0 に近い（1e-6 以下）組は、乱数を替える（比を作らない）",
        "床": 1e4,       # 線 1e-10 ÷ 内積の丸め 1e-14
    },
    "B4 G1（CD）でも同じ形：Padé の粘性 = −(D₀T)ᵀ(D₀T) − R、R ≽ 0": {
        "線": "`prototypes/g1/periodic.symbols(32)` の `L`（x の向き）と `−|Dx·Tx|²` の差の符号を変えた物が、`12(1 − c)³/((5 + c)(11 + c)²h²)` と、最大の値の 1e-10 倍以内で、全ての波数で −1e-10 × 最大 以上",
        "見積もり": "代数：`12(1 − c)/(5 + c) − 288(1 − c)/(11 + c)² = 12(1 − c)³/((5 + c)(11 + c)²)`（`(11 + c)² − 24(5 + c) = (1 − c)²`）",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "θ = 0 では両辺 0：絶対の差で読む",
        "床": 1e9,       # 最小の 0 でない値 1e-4 ÷ 記号の丸め 1e-13
    },
}


def lib_periodic(n=N):
    from basilisk_cupy.discretization.ccd import ccd_matrices
    h = 1.0 / n
    D1, D2 = ccd_matrices(n, h, "periodic", "periodic")[:2]
    return D1, D2, h


def Qfun(th):
    c = math.cos(th)
    return 23.0 + 20.0 * c + 2.0 * c * c


def circ(n, stencil):
    """巡回の行列：stencil = {ずれ: 係数}。"""
    A = np.zeros((n, n))
    for i in range(n):
        for k, v in stencil.items():
            A[i, (i + k) % n] += v
    return A


def tools():
    ok = {}
    D1, D2, h = lib_periodic()
    t1 = max(float(np.abs(D1 + D1.T).max()) / float(np.abs(D1).max()), float(np.abs(D2 - D2.T).max()) / float(np.abs(D2).max()))
    ok["T1"] = t1 <= 1e-10
    print("(T1) 周期の D1 の歪対称・D2 の対称からの外れ（相対）%.1e  %s" % (t1, "当たり" if ok["T1"] else "外れ"))
    R = D1 @ D1 - 0.999 * D2        # 〔直し〕1 回目は 1.001 倍にしていた（−D2 は半正定値なので、1.001 倍は R を大きくする向きで、破れを作らない：組み方の誤り）
    ev = np.linalg.eigvalsh(0.5 * (R + R.T))
    ok["S1 感度"] = ev.min() < -1e-6 * ev.max()
    print("(S1 感度) D2 を 0.999 倍した時の、R の最小の固有値 ÷ 最大 %.2e  %s" % (ev.min() / ev.max(), "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    D1, D2, h = lib_periodic()
    n = N
    R = D1 @ D1 - D2
    sym = float(np.abs(R - R.T).max()) / float(np.abs(R).max())
    ev = np.linalg.eigvalsh(0.5 * (R + R.T))
    x = np.arange(n)
    wsym, mx = 0.0, 0.0
    for m in range(0, n // 2 + 1):
        th = 2 * math.pi * m / n
        e = np.exp(1j * th * x)
        val = ((R @ e)[0] / e[0]).real
        ref = 15.0 * (1.0 - math.cos(th)) ** 4 / (Qfun(th) ** 2 * h * h)
        wsym, mx = max(wsym, abs(val - ref)), max(mx, abs(ref))
    b1 = sym <= 1e-9 and ev.min() >= -1e-9 * ev.max() and wsym <= 1e-9 * mx
    print("    B1 R = D1·D1 − D2：対称からの外れ %.1e、最小の固有値 ÷ 最大 %.2e、記号と `15(1 − c)⁴/(Q²h²)` の差 ÷ 最大 %.1e（最大の記号 %.4e = 9.6/h²）  %s"
          % (sym, ev.min() / ev.max(), wsym / mx, mx, "○" if b1 else "×"))
    Qh = circ(n, {-2: 0.5, -1: 10.0, 0: 24.0, 1: 10.0, 2: 0.5})
    d2 = circ(n, {-1: 1.0, 0: -2.0, 1: 1.0})
    B = (math.sqrt(15.0) / (4.0 * h)) * np.linalg.solve(Qh, d2 @ d2)
    w2 = float(np.abs(B.T @ B - R).max()) / float(np.abs(R).max())
    b2 = w2 <= 1e-8
    print("    B2 BᵀB と R の差 ÷ R の最大の成分 %.1e  %s" % (w2, "○" if b2 else "×"))
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.discretization.ccd import FCCDFaceComplex
    n2 = 16
    grid = CartesianGrid((n2, n2))
    F = FCCDFaceComplex()
    hh = float(grid.h[0])
    worst = 0.0
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        p = rng.standard_normal((n2, n2))
        Ff = rng.standard_normal((n2 + 1, n2))
        Ff[n2] = Ff[0]
        fl = np.asarray(F.face_flux(Ff, 0, True), float)
        DF = (fl[1:n2 + 1] - fl[0:n2]) / hh
        Gp = np.asarray(F.grad_f_array(p, grid, 0, True), float)
        a = float((DF * p).sum())
        b_ = float((Ff[:n2] * Gp[:n2]).sum())
        worst = max(worst, abs(a + b_) / abs(a))
    b3 = worst <= 1e-10
    print("    B3 ⟨DF, p⟩ + ⟨F, Gp⟩ の相対の大きさ（3 組の最大）%.1e  %s" % (worst, "○" if b3 else "×"))
    from prototypes.g1.periodic import symbols as g1_symbols
    S = g1_symbols(n)
    th_all = 2 * np.pi * np.fft.fftfreq(n)
    w4, mx4, mn4 = 0.0, 0.0, 0.0
    for k, th in enumerate(th_all):
        c = math.cos(th)
        val = -(S["L"][k, 0].real) - abs(S["Dx"][k, 0] * S["Tx"][k, 0]) ** 2
        ref = 12.0 * (1.0 - c) ** 3 / ((5.0 + c) * (11.0 + c) ** 2 * h * h)
        w4, mx4, mn4 = max(w4, abs(val - ref)), max(mx4, abs(ref)), min(mn4, val)
    b4 = w4 <= 1e-10 * mx4 and mn4 >= -1e-10 * mx4
    print("    B4 G1：−L − |D₀T|² と `12(1 − c)³/((5 + c)(11 + c)²h²)` の差 ÷ 最大 %.1e、最小の値 ÷ 最大 %.1e  %s" % (w4 / mx4, mn4 / mx4, "○" if b4 else "×"))
    out = {"B1 CCD の 2 階は、1 階の 2 乗から、半正定値の作用素を引いた物": b1, "B2 その半正定値の作用素は BᵀB と書ける": b2,
           "B3 ライブラリの FCCD の発散と面の勾配は、周期の一様な格子で、随伴の対": b3, "B4 G1（CD）でも同じ形：Padé の粘性 = −(D₀T)ᵀ(D₀T) − R、R ≽ 0": b4}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


def main_walls():
    """測るだけ：ライブラリの壁の閉じ方（n = 32）での、D1 の歪対称・D2 の対称と半負定値・`D1·D1 − D2` の半正定値が、単位の内積で成り立つか。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    n, h = N, 1.0 / N
    for kind in ("dirichlet", "neumann", "extrapolate"):
        D1, D2 = ccd_matrices(n, h, kind, kind)[:2]
        a1 = np.abs(D1 + D1.T)
        prof = [float(a1[i].max()) / float(np.abs(D1).max()) for i in (0, 1, 2, 4, 8, 15)]
        s2 = 0.5 * (D2 + D2.T)
        ev2 = np.linalg.eigvalsh(s2)
        R = D1 @ D1 - D2
        evR = np.linalg.eigvalsh(0.5 * (R + R.T))
        lam1, lam2 = np.linalg.eigvals(D1), np.linalg.eigvals(D2)
        print("    %s：|D1 + D1ᵀ| の行ごとの最大 ÷ |D1| の最大（行 0・1・2・4・8・15）%s ｜ D2 の対称な部分の固有値の最大 %.3e（負なら半負定値）｜ D2 の固有値の実部の最大 %.3e ｜ D1 の固有値の実部の最大 %.3e ｜ (D1·D1 − D2) の対称な部分の最小の固有値 ÷ 最大 %.2e"
              % (kind, "・".join("%.1e" % v for v in prof), ev2.max(), lam2.real.max(), lam1.real.max(), evR.min() / evR.max()), flush=True)


def main_pair():
    """測るだけ：CCD の対（`T_CCD = I − (h²/24)D₂`）の圧力の作用素 `−DG` の記号と、CCD の 2 階・厳密の値。θ = π/4・π/2・3π/4・π。"""
    for th in (math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi):
        c, sg = math.cos(th), math.sin(th / 2)
        b = -3.0 * (1.0 - c) * (19.0 + 11.0 * c) / Qfun(th)
        dg = (2.0 * sg * (1.0 - b / 24.0)) ** 2
        g1 = (24.0 * sg / (11.0 + c)) ** 2
        print("    θ = %.4f：−h²DG（CCD の対）%.4f ｜ −h²D₂（CCD）%.4f ｜ −h²DG（G1 の対）%.4f ｜ 厳密 θ² %.4f" % (th, dg, -b, g1, th * th))


if __name__ == "__main__":
    entry6(tools, main, {"walls": main_walls, "pair": main_pair}, PRED, TOOLS, __file__)
