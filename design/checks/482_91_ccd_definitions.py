"""#482 順 91：CD・CCD・FCCD・PCCD の、未知数を消去した後の作用素（記号）と、G1 の作用素がどれに当たるか。門つき（`_template.entry5`）。
**ライブラリ・試作・事例のコードは、読む・呼ぶだけ。新しい方式の候補は出さない。未監修。**

読んだコード（本文は #518 の 49 節。条件の分岐を 1 行ずつ）
  `basilisk_cupy/discretization/ccd.py`：頭の注 5〜8 行と `ccd_matrices` 84〜123 行（Chu・Fan の CCD：未知数は `f′`・`f″` の 2 つ。98〜114 行が内部の式。係数は 46〜47 行
    `ALPHA1 = 7/16`、`A1 = 15/16`、`B1 = 1/16`、`BETA2 = −1/8`、`A2 = 3`、`B2 = −9/8`。分岐：周期でなければ 115〜117 行の壁の閉じ方〔この台本は周期だけ〕）。
    `FCCDFaceComplex.grad_f` 356〜360 行・`grad_f_array` 379〜403 行（FCCD の面の勾配 `(u_i − u_{i−1})/h − (h/24)(q_i − q_{i−1})`、`q` は CCD の `f″`。分岐：`order == 6` は別の式〔358〜359 行。既定は 4〕）。
  `cases/pccd.py`：`ccd_matrices` 41〜63 行・`face_symbol` 132〜139 行（PCCD：原始関数 F に Chu・Fan の CCD。未知数は面の値 `v = F′` と `g = hF″`。右辺はセル平均）。
  `prototypes/g1/periodic.py`：頭の注 5〜11 行と `symbols` 82〜92 行（G1：状態は双対の体積の平均 q、面の値 `u = Tq`、`T = (I + δ²/24)⁻¹`、発散 `D₀T`、粘性 `(δ²/h²)/(1 + δ²/12)`）。

式（49.1 節。θ = kh、c = cos θ、s = sin θ、σ = sin(θ/2)）
  CCD（f″ を消去）：1 階 `i·9s(4 + c)/(23 + 20c + 2c²)/h`、2 階 `−3(1 − c)(19 + 11c)/(23 + 20c + 2c²)/h²`。分母は c の 2 次で、分子と共通の因子を持たない（根は −1.326・−8.674）。
  FCCD の面の勾配：`D₀(I − (h²/24)D₂^{CCD})`：大きさ `2σ(203 + 152c + 5c²)/(8(23 + 20c + 2c²))/h`。
  PCCD の面の値（平均 → 面の値）：大きさ `9cos(θ/2)(4 + c)/(23 + 20c + 2c²)`（θ = π で 0）。
  G1：`T = 12/(11 + c)`（θ = π で 1.2）、発散 `D₀T`：大きさ `24σ/(11 + c)/h`、粘性 `−12(1 − c)/((5 + c)h²)`。分母は c の 1 次（未知数 1 つの 3 重対角）。
  FCCD と G1 の発散の差：`2σ·5(1 − c)²(5 + c)/(8(23 + 20c + 2c²)(11 + c))/h`（0 でない：別の作用素）。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 答えの分かっている行：ライブラリの `ccd_matrices(n, h, "periodic", "periodic")` の `D1`・`D2` を Fourier のモードに当てた記号が、上の閉じた式と 1e-10 で同じ（n = 32、全ての波数）。
    (T2) 次数の物差し：閉じた式の誤差の冪（θ = 0.1 と 0.05 の誤差の比の対数）が、CCD の 1 階・2 階で [5.9, 6.1]。
    (S1 感度) 記号の一致の物差し：G1 の発散の記号と FCCD の面の勾配の記号（閉じた式）は、θ = π/2 で相対 1e-3 以上違う（別の作用素を見分ける）。
  `--read`：見込みは PRED。

実行の記録（コミット e28d7f0〔`--measure wavenumber` は 78f28af〕。`--tools`・`--read`・`--ack`・`--measure` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）：(T1) 2.6e-14 ｜ (T2) 6.004・6.011 ｜ (S1 感度) 1.132e-02
  `--read`（見込み 4 本：当たり 3〔A1・A2・A3〕、**外れ 1〔A4：線の作り〕**）
    A1 T の差 1.9e-16、粘性の差 1.1e-15 ｜ A2 閉じた式との差 4.2e-16、差の式との差 5.9e-16、θ = π での相対の差 0.1667（FCCD 2.800000、G1 2.400000）｜ A3 差 6.7e-16、θ = π で 3.3e-16（G1 の T 1.2000）
    A4 誤差（θ = 2π/64・2π/128）と冪：CCD 1 階 −9.333e-12・−7.241e-14（線の「1e-13 以下は読めない」に掛かって外れ。比からは 6.0）、CCD 2 階 −2.169e-12・−7.342e-15（同）、
       PCCD の面の値 −9.511e-11・−1.482e-12（6.004）、G1 の T −2.743e-07・−1.714e-08（4.000）、G1 の発散 −2.692e-08・−8.412e-10（4.000）、G1 の粘性 3.732e-09・5.830e-11（4.000）、FCCD の面の勾配 −1.108e-08・−3.463e-10（4.000）
  `--measure wavenumber`（測るだけ。記号の値（÷ 厳密）。θ = π/4・π/2・3π/4・π）
    CCD 1 階 0.7854（1.0000）・1.5652（0.9964）・2.1258（0.9022）・0.0000（0）｜ G1 の発散 0.7845（0.9989）・1.5428（0.9822）・2.1542（0.9143）・2.4000（0.7639）｜ FCCD の面の勾配 0.7850（0.9995）・1.5602（0.9933）・2.2966（0.9747）・2.8000（0.8913）
    CCD 2 階 0.6169（1.0001）・2.4783（1.0044）・5.8299（1.0501）・9.6000（0.9727）｜ G1 の粘性 0.6158（0.9984）・2.4000（0.9727）・4.7719（0.8595）・6.0000（0.6079）
    PCCD の面の値 1.0261（1.0000）・1.1068（0.9964）・1.1505（0.9022）・0.0000（0）｜ G1 の T 1.0250（0.9989）・1.0909（0.9822）・1.1659（0.9143）・1.2000（0.7639）
    CCD の分母の根 −8.6742・−1.3258。c = −11・−5・−4 での値 45・−27・−25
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
from _template import entry5  # noqa: E402

TOOLS = {
    "T1": {"長さ": "該当しない：行列を Fourier のモードに当てるだけ"},
    "T2": {"長さ": "該当しない：閉じた式の値（θ = 0.1・0.05：6 次の誤差 1e-9〜1e-11 が、倍精度の丸め 1e-16 の上に出る大きさ）"},
    "S1 感度": {"長さ": "該当しない：閉じた式の値"},
}

PRED = {
    "A1 G1 の試作の記号は、未知数 1 つの 3 重対角の形（分母が c の 1 次）": {
        "線": "`prototypes/g1/periodic.symbols(32)` の `Tx`・`L`（x の向き）が、`12/(11 + c)`・`−12(1 − c)/((5 + c)h²)` と、全ての波数で 1e-10（相対）以内",
        "見積もり": "`T = (I + δ²/24)⁻¹`、`δ²` の記号は `−2(1 − c)`：`1/(1 − (1 − c)/12) = 12/(11 + c)`。粘性は `−2(1 − c)/(1 − (1 − c)/6)/h²`",
        "感度": "S1 感度",
        "時刻": "該当しない：作用素の記号",
        "退化": "θ = 0 の粘性は両方 0：その波数は絶対の差（1e-10）で読む",
    },
    "A2 ライブラリの FCCD の面の勾配は、G1 の発散と別の作用素（どちらも 4 次）": {
        "線": "`FCCDFaceComplex().grad_f_array`（周期、n = 32）を Fourier のモードに当てた記号の大きさが、`2σ(203 + 152c + 5c²)/(8(23 + 20c + 2c²))/h` と 1e-9（相対）以内。"
              "G1 の `24σ/(11 + c)/h` との差が、`2σ·5(1 − c)²(5 + c)/(8(23 + 20c + 2c²)(11 + c))/h` と 1e-9 以内で、θ = π で相対 1e-2 以上",
        "見積もり": "コードの式 `(u_i − u_{i−1})/h − (h/24)(q_i − q_{i−1})` に、CCD の 2 階の記号を入れた代数（49.1 節）",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "θ = 0 は両方 0：除く（比を作らない）",
    },
    "A3 PCCD の面の値の作用素は、G1 の T と別の作用素（最高の波数で 0 と 1.2）": {
        "線": "`cases/pccd.face_symbol(θ)` の面の値の大きさが、`9cos(θ/2)(4 + c)/(23 + 20c + 2c²)` と 1e-10 以内（θ = 0.1〜3.1 の 16 点）。θ = π で 1e-12 以下。G1 の T は θ = π で 1.2",
        "見積もり": "原始関数 F の CCD の 1 階の記号 ÷ `(e^{iθ} − 1)`（`F_{i+1} − F_i = h q_i`）",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "該当しない：比ではなく、差で読む",
    },
    "A4 次数：CCD の 1 階・2 階と PCCD の面の値は 6 次、G1 の T・発散・粘性と FCCD の面の勾配は 4 次": {
        "線": "記号の誤差の冪（θ = 0.1 と 0.05、実際のコードの記号で）：CCD 1 階・2 階、PCCD の面の値が [5.8, 6.2]。G1 の T・`D₀T`・粘性、FCCD の面の勾配が [3.8, 4.2]",
        "見積もり": "Chu・Fan は 6 次。G1 は 4 次（試作の頭の注）。FCCD の 4 次は `ccd.py` の頭の注",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "誤差が丸め（1e-13 以下）に落ちたら外れ（冪が読めない）",
    },
}


# 閉じた式（49.1 節）
def ccd1(th):
    c, s = math.cos(th), math.sin(th)
    return 9.0 * s * (4.0 + c) / (23.0 + 20.0 * c + 2.0 * c * c)


def ccd2(th):
    c = math.cos(th)
    return -3.0 * (1.0 - c) * (19.0 + 11.0 * c) / (23.0 + 20.0 * c + 2.0 * c * c)


def fccd_grad(th):
    c, sg = math.cos(th), math.sin(th / 2)
    return 2.0 * sg * (203.0 + 152.0 * c + 5.0 * c * c) / (8.0 * (23.0 + 20.0 * c + 2.0 * c * c))


def pccd_face(th):
    c = math.cos(th)
    return 9.0 * math.cos(th / 2) * (4.0 + c) / (23.0 + 20.0 * c + 2.0 * c * c)


def g1_T(th):
    return 12.0 / (11.0 + math.cos(th))


def g1_div(th):
    return 24.0 * math.sin(th / 2) / (11.0 + math.cos(th))


def g1_visc(th):
    c = math.cos(th)
    return -12.0 * (1.0 - c) / (5.0 + c)


def diff_formula(th):
    c, sg = math.cos(th), math.sin(th / 2)
    return 2.0 * sg * 5.0 * (1.0 - c) ** 2 * (5.0 + c) / (8.0 * (23.0 + 20.0 * c + 2.0 * c * c) * (11.0 + c))


def lib_ccd_symbols(n=32):
    """ライブラリの CCD の行列を Fourier のモードに当てた記号（h を掛けて無次元に）。戻り値：θ、h·D1 の記号 ÷ i、h²·D2 の記号。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    h = 1.0 / n
    D1, D2 = ccd_matrices(n, h, "periodic", "periodic")[:2]
    x = np.arange(n)
    out = []
    for m in range(1, n // 2 + 1):
        th = 2 * math.pi * m / n
        e = np.exp(1j * th * x)
        a = (D1 @ e)[0] / e[0] * h
        b = (D2 @ e)[0] / e[0] * h * h
        out.append((th, a, b))
    return out


def lib_fccd_symbol(n=32):
    """ライブラリの FCCD の面の勾配（周期）を Fourier のモードに当てた記号の大きさ × h。"""
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.discretization.ccd import FCCDFaceComplex
    grid = CartesianGrid((n, n))
    F = FCCDFaceComplex()
    h = float(grid.h[0])
    x = np.arange(n)[:, None] + 0 * np.arange(n)[None, :]
    out = []
    for m in range(1, n // 2 + 1):
        th = 2 * math.pi * m / n
        gc = np.asarray(F.grad_f_array(np.cos(th * x), grid, 0, True), float)
        gs = np.asarray(F.grad_f_array(np.sin(th * x), grid, 0, True), float)
        g = (gc + 1j * gs)[1, 0]                       # 面 1（セル 0 と 1 の間）
        out.append((th, abs(g) * h))
    return out


def order(e1, e2):
    return math.log(abs(e1) / abs(e2)) / math.log(2.0)


def tools():
    ok = {}
    w = 0.0
    for th, a, b in lib_ccd_symbols():
        w = max(w, abs(a - 1j * ccd1(th)), abs(b - ccd2(th)))
    ok["T1"] = w <= 1e-10
    print("(T1) ライブラリの CCD の行列の記号と、閉じた式の差の最大 %.1e  %s" % (w, "当たり" if ok["T1"] else "外れ"))
    o1 = order(ccd1(0.1) - 0.1, ccd1(0.05) - 0.05) - 1.0
    o2 = order(ccd2(0.1) + 0.01, ccd2(0.05) + 0.0025) - 2.0
    ok["T2"] = 5.9 <= o1 <= 6.1 and 5.9 <= o2 <= 6.1
    print("(T2) 閉じた式の誤差の冪：CCD 1 階 %.3f、2 階 %.3f  %s" % (o1, o2, "当たり" if ok["T2"] else "外れ"))
    s1 = abs(g1_div(math.pi / 2) - fccd_grad(math.pi / 2)) / g1_div(math.pi / 2)
    ok["S1 感度"] = s1 >= 1e-3
    print("(S1 感度) θ = π/2 での、G1 の発散と FCCD の面の勾配の記号の相対の差 %.3e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    from prototypes.g1.periodic import symbols as g1_symbols
    from cases.pccd import face_symbol
    n = 32
    h = 1.0 / n
    S = g1_symbols(n)
    th_all = 2 * np.pi * np.fft.fftfreq(n)
    wT = wL = 0.0
    for k, th in enumerate(th_all):
        wT = max(wT, abs(S["Tx"][k, 0] - g1_T(th)) / g1_T(th))
        ref = g1_visc(th) / h ** 2
        wL = max(wL, abs(S["L"][k, 0] - ref) / max(abs(ref), 1.0) if abs(ref) > 0 else abs(S["L"][k, 0]))
    a1 = wT <= 1e-10 and wL <= 1e-10
    print("    A1 G1 の試作の記号：T と `12/(11 + c)` の差 %.1e、粘性と `−12(1 − c)/((5 + c)h²)` の差 %.1e  %s" % (wT, wL, "○" if a1 else "×"))
    w2 = w2d = 0.0
    dpi = None
    for th, g in lib_fccd_symbol(n):
        w2 = max(w2, abs(g - fccd_grad(th)) / fccd_grad(th))
        w2d = max(w2d, abs((g - g1_div(th)) - diff_formula(th)) / g1_div(th))
        if abs(th - math.pi) < 1e-12:
            dpi = abs(g - g1_div(th)) / g1_div(th)
    a2 = w2 <= 1e-9 and w2d <= 1e-9 and dpi is not None and dpi >= 1e-2
    print("    A2 FCCD の面の勾配（ライブラリ）：閉じた式との差 %.1e、G1 との差の式との差 %.1e、θ = π での G1 との相対の差 %.4f（FCCD %.6f、G1 %.6f）  %s"
          % (w2, w2d, dpi, fccd_grad(math.pi), g1_div(math.pi), "○" if a2 else "×"))
    w3 = 0.0
    for th in np.linspace(0.1, 3.1, 16):
        w3 = max(w3, abs(abs(face_symbol(float(th))[0]) - pccd_face(float(th))))
    vpi = abs(face_symbol(math.pi)[0])
    a3 = w3 <= 1e-10 and vpi <= 1e-12 and abs(g1_T(math.pi) - 1.2) <= 1e-12
    print("    A3 PCCD の面の値（事例）：閉じた式との差 %.1e、θ = π での値 %.1e（G1 の T は %.4f）  %s" % (w3, vpi, g1_T(math.pi), "○" if a3 else "×"))
    # A4：実際のコードの記号で、誤差の冪
    def lib_at(n_):
        d = dict((round(th, 12), (a, b)) for th, a, b in lib_ccd_symbols(n_))
        return d
    rows = {}
    for nm, fun, exact in (("CCD 1 階", None, None), ("CCD 2 階", None, None)):
        pass
    e = {}
    for n_ in (64, 128):
        th = 2 * math.pi / n_ * 1                       # 波数 1：θ = 0.098・0.049
        la = [x for x in lib_ccd_symbols(n_) if abs(x[0] - th) < 1e-12][0]
        fg = [x for x in lib_fccd_symbol(n_) if abs(x[0] - th) < 1e-12][0][1]
        Sg = g1_symbols(n_)
        hh = 1.0 / n_
        e[n_] = {"CCD 1 階": la[1].imag - th, "CCD 2 階": la[2].real + th * th,
                 "PCCD の面の値": abs(face_symbol(th)[0]) - (th / 2) / math.sin(th / 2),
                 "G1 の T": Sg["Tx"][1, 0].real - (th / 2) / math.sin(th / 2),
                 "G1 の発散 D₀T": abs(Sg["Dx"][1, 0] * Sg["Tx"][1, 0]) * hh - th,
                 "G1 の粘性": Sg["L"][1, 0].real * hh * hh + th * th,
                 "FCCD の面の勾配": fg - th}
    sub = {"CCD 1 階": 1, "CCD 2 階": 2, "PCCD の面の値": 0, "G1 の T": 0, "G1 の発散 D₀T": 1, "G1 の粘性": 2, "FCCD の面の勾配": 1}
    a4 = True
    for nm in e[64]:
        e1, e2 = e[64][nm], e[128][nm]
        if min(abs(e1), abs(e2)) <= 1e-13:
            o, hit = float("nan"), False
        else:
            o = order(e1, e2) - sub[nm]
            lo, hi = (5.8, 6.2) if nm in ("CCD 1 階", "CCD 2 階", "PCCD の面の値") else (3.8, 4.2)
            hit = lo <= o <= hi
        a4 &= hit
        print("    A4 %s：誤差（θ = 2π/64・2π/128）%.3e・%.3e、冪 %.3f  %s" % (nm, e1, e2, o, "○" if hit else "×"))
    out = {"A1 G1 の試作の記号は、未知数 1 つの 3 重対角の形（分母が c の 1 次）": a1,
           "A2 ライブラリの FCCD の面の勾配は、G1 の発散と別の作用素（どちらも 4 次）": a2,
           "A3 PCCD の面の値の作用素は、G1 の T と別の作用素（最高の波数で 0 と 1.2）": a3,
           "A4 次数：CCD の 1 階・2 階と PCCD の面の値は 6 次、G1 の T・発散・粘性と FCCD の面の勾配は 4 次": a4}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


def main_wavenumber():
    """測るだけ：消去した後の記号の値（閉じた式。厳密な値との比）。θ = π/4・π/2・3π/4・π。"""
    print("    θ：CCD 1 階（同じ点）｜ G1 の発散 D₀T（スタガード）｜ FCCD の面の勾配（スタガード）｜ 厳密 θ ‖ CCD 2 階 ｜ G1 の粘性（Padé）｜ 厳密 θ² ‖ PCCD の面の値 ｜ G1 の T ｜ 厳密 (θ/2)/sin(θ/2)")
    for th in (math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi):
        ex = (th / 2) / math.sin(th / 2)
        print("    %.4f：%.4f（%.4f）｜ %.4f（%.4f）｜ %.4f（%.4f）｜ %.4f ‖ %.4f（%.4f）｜ %.4f（%.4f）｜ %.4f ‖ %.4f（%.4f）｜ %.4f（%.4f）｜ %.4f"
              % (th, ccd1(th), ccd1(th) / th, g1_div(th), g1_div(th) / th, fccd_grad(th), fccd_grad(th) / th, th,
                 -ccd2(th), -ccd2(th) / th ** 2, -g1_visc(th), -g1_visc(th) / th ** 2, th * th,
                 pccd_face(th), pccd_face(th) / ex, g1_T(th), g1_T(th) / ex, ex))
    r = np.roots([2.0, 20.0, 23.0])
    print("    CCD の分母 23 + 20c + 2c² の根：%.4f・%.4f。c = −11・−5・−4 での値：%.1f・%.1f・%.1f（0 でない：`11 + c`・`5 + c`・`4 + c` は因子でない）"
          % (r[0], r[1], 23 - 220 + 242, 23 - 100 + 50, 23 - 80 + 32))


if __name__ == "__main__":
    entry5(tools, main, {"wavenumber": main_wavenumber}, PRED, TOOLS, __file__)
