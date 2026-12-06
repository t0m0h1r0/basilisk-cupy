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

足し（#566 の E 7455176955 の軽微 1 を受けて。**時間の刻みつきの値**）：SDIRK2 の 1 ステップは、モードごとに `q_{n+1} = R q_n + S Π f̂ e^{−t_n}`
      （`A = 1/(1 − γΔt λ)`、`R = A(1 + (1 − γ)Δt λ A)`、`S = A((1 − γ)Δt A e^{−γΔt} + γΔt e^{−Δt})`：`periodic.run` の 111〜119 行の代数）
      ⇒ `q_n = Rⁿ Π q(0) + S Π f̂ (e^{−T} − Rⁿ)/(e^{−Δt} − R)`（閉じた式。**ステップを回さない：丸めの積もりは入らない**。
      `R − 1` を式で作り、`Rⁿ = exp(n log1p(R − 1))`）。型 (P6t) 周期・一様・M2・`T₆`・時間の刻みつき。
  (K3) 既知の答え：`T₄`・N = 64・ステップ数 16・32・64・128 の場の差の最大が、main の記録 `g1_ccd_periodic.json` の
       `time_M1.differences`・`time_M2.differences` に、相対 0.1 % 以内。
  (K4) 既知の答え：`T₄`・M1・N = 48 の「8192 と 16384 の誤差の差 ÷ 16384 の誤差」が、記録 `g1_ccd_m1s.json` の `M1s.M1s-1.value`（0.07014）に
       相対 3 % 以内（記録は丸めの積もりを含む：読む差 5.7e-11 に対して 1e-12 の桁）。
  (M0t) 型 (P6t) の最小の組：N = 32・32768 ステップの誤差と、半離散の値との差。

見込み：下の PRED。**段 1（このコミット）は、恒等式の見込み P0 だけ。M0 を出した後、段 2 のコミットで、P1・P2 を足して固定する。**
注意（後付けの範囲）：式の値 `8.09e-3 θ⁶` は、C の独立の半離散の値（#566 の 7454424777：8.0e-3）を見た後に、符号を取り直した物。P1 は、
      「D の式（1 次の摂動）と、この台本（モードごとの厳密な解）が合うか」の読みで、C の値に対しては後付け。A の本（#566）は流れていない。

実行の記録
  段 1 の初めの版（03ea677。`--tools`）：道具の行 K1・K2・S1 が外れ（この台本 ÷ 記録 = 3e5〜1e9）。原因：特解の符号の誤り
    （`(e^{−t} − e^{λt})/(λ + 1)` と書いた。正しくは `(e^{λt} − e^{−t})/(λ + 1)`）。既知の答えの行が止めた。読む行は流していない。
  段 1（2abdc11。`--tools`、数秒）：道具の行は全て当たり。
    (K1) T₄・M2：この台本 ÷ 記録 = 1.0000・1.0000・0.9998・1.0000（N = 32・64・128・256）
    (K2) T₄・M1：1.0000・0.9996・0.9977（N = 16・24・32）
    (S1) CD の G1・M2・N = 64：3.0845e-06（記録 3.0844e-06）、CCD の 7.61 倍
    (T3) 拘束の残差 1.8e-15、t = 0 の `Π q(0) − q(0)` の最大 1.30e-07
    (M0) T₆・M2：N = 32・48 の誤差 4.5572e-07・4.0389e-08（÷ θ⁶ = 7.9527e-03・8.0284e-03）、傾き 5.98。
         成分（u／v）÷ θ⁶：N = 32 5.792e-03／7.953e-03、N = 48 5.789e-03／8.028e-03
  段 2（052d9cc。見込み P1・P2 を、M0 の値を「最小」に入れて固定）→ 読む行（`--read`、数秒）：見込み 3 本、外れ 0 本。`--ack … 0`。
    P0 当たり：M1 の T₆ と T₄ の誤差の相対の差 0.0e+00・1.2e-08（N = 16・32）
    P1 当たり：誤差 4.5572e-07・4.0389e-08・7.2118e-09・6.3477e-10・1.1260e-10（N = 32・48・64・96・128）、
              ÷ θ⁶ = 7.9527e-03・8.0284e-03・8.0546e-03・8.0754e-03・8.0488e-03。u の成分 ÷ θ⁶ = 5.792e-03〜5.767e-03（最大は v）
    P2 当たり：傾き 5.994・6.011（64 → 96、96 → 128）
    読み：C の独立の値（#566 の 7454424777：7.95e-3・8.03e-3・8.05e-3・8.07e-3・8.05e-3、誤差 4.56e-7 … 1.13e-10）と 3 桁まで同じ。
          N = 128 の ÷ θ⁶（8.049e-3）は、式の倍率つきの値（8.083e-3）より 0.4 % 小さい（原因は確かめていない）。
  段 3（時間の刻みつきの値の足し。道具の行 K3・K4・M0t を足したコミット。見込みは足していない：M0t の後に足す）
    道具の行（b340d17。`--tools`、数秒）：全て当たり。
    (K3) T₄・N = 64 の場の差：M1 1.506082e-05・3.764104e-06・9.409857e-07、M2 3.002672e-05・7.535140e-06・1.887642e-06（記録との相対の差 2.1e-08）
    (K4) T₄・M1・N = 48 の前提の値 0.07088（記録 0.07014、比 1.0104）
    (M0t) T₆・M2・N = 32・32768 ステップ：誤差 4.557271e-07、半離散との差 9.494e-12（÷ Δt² = 0.04078）。成分（u／v）÷ Δt²：0.02477／0.04078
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
TYPES = ["周期・一様・M2・T₆", "周期・一様・M2・T₆・時間の刻みつき"]

# main の記録の値（C・E の確かめ済み。ファイルと鍵は頭の注）
REC_M2_T4 = {32: 6.232024670482783e-06, 64: 4.055118486556708e-07, 128: 2.5598284714156705e-08, 256: 1.6040450079302104e-09}
REC_M1_T4 = {16: 5.652482565343675e-07, 24: 5.022565285894842e-08, 32: 8.992474431757103e-09}
REC_M2_CD_64 = 3.0844499399051983e-06
REC_TIME = {"M1": [1.5060821869972152e-05, 3.764104233305865e-06, 9.409856916997583e-07],
            "M2": [3.0026723699227986e-05, 7.535140063241741e-06, 1.8876418019786456e-06]}
REC_M1S_1 = 0.07014467218682727
GAM = P.GAM
COEF = 8.09e-3                                   # 75.2 節の式（符号つき。θ → 0）

TOOLS = {
    "K1": {"長さ": "N = 32・64・128・256（記録と同じ格子）"},
    "K2": {"長さ": "N = 16・24・32（記録と同じ格子）"},
    "S1 感度": {"長さ": "N = 64"},
    "T3": {"長さ": "N = 32・64"},
    "M0": {"長さ": "N = 32・48（印字だけ）"},
    "K3": {"長さ": "N = 64、ステップ数 16・32・64・128（記録と同じ）"},
    "K4": {"長さ": "N = 48、ステップ数 8192・16384（記録と同じ）"},
    "M0t": {"長さ": "N = 32、32768 ステップ（印字だけ）"},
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
    # ---- 段 2（道具の行 M0〔版 2abdc11〕の後に足して固定。P0 は変えていない）
    "P1 T₆・M2 の空間の誤差の係数は 8.09e-3 θ⁶（符号つきの式）で、最大は v の成分": {
        "線": "N = 32・48・64・96・128 の全てで、誤差 ÷ θ⁶ が [0.9, 1.1] × 8.09e-3 = [7.28e-3, 8.90e-3]、かつ v の成分の最大 ≥ u の成分の最大",
        "見積もり": "75.2 節の符号つきの式（1 次の摂動）：v に、粘性 +8.615e-3、T₆ の向きごとの差 −6.8e-4、項 (1, K, K) の粘性 +1.57e-4。"
                  "格子の点の倍率（cos θ）で N = 32 は 2 % 小さい（7.94e-3）。u は −5.67e-3（(i) + (ii)）",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5（式に入れる。刻みは無い）",
        "退化": "誤差が 1e-13 より小さい格子は読まない（最小の見込み：N = 128 で 1.13e-10）",
        "床": 1000,
        "型": ["周期・一様・M2・T₆"],
        "最小": {"周期・一様・M2・T₆": {"組": "この台本の M0：N = 32・48 の誤差 ÷ θ⁶ = 7.9527e-3・8.0284e-3（成分 u／v：5.792e-3／7.953e-3、5.789e-3／8.028e-3）", "値": 7.9527e-3, "式": 8.09e-3}},
    },
    "P2 T₆・M2 の空間の誤差は 6 次": {
        "線": "傾き 64 → 96、96 → 128 の両方が [5.7, 6.3]",
        "見積もり": "T₆ の誤差も、CCD の D₂ の誤差も θ⁶ が先頭（75.2 節）。格子の点の倍率 cos θ は、傾きを 0.01 だけ上げる",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5（式に入れる。刻みは無い）",
        "退化": "誤差が 1e-13 より小さい格子は読まない",
        "床": 1000,
        "型": ["周期・一様・M2・T₆"],
        "最小": {"周期・一様・M2・T₆": {"組": "この台本の M0：N = 32 → 48 の傾き 5.98（誤差 4.5572e-7・4.0389e-8）", "値": 5.98, "式": 6.0}},
    },
    # ---- 段 3（道具の行 K3・K4・M0t〔版 b340d17〕の後に足して固定。P0〜P2 は変えていない）
    "P3 時間の刻みの分は、空間の誤差と同じ符号で、0.04151 Δt²（60.4 節の上限の式）の 0.9〜1.0 倍": {
        "線": "T₆・M2、(N, ステップ数) = (32, 32768)・(48, 32768)・(64, 32768)・(96, 32768)・(96, 16384)・(128, 32768)・(128, 65536) の全てで、"
              "（閉じた式の誤差 − 半離散の誤差）÷ Δt² が [0.0374, 0.0416]（正）",
        "見積もり": "60.4 節：時間の誤差の係数は、項 (1, K, K) で 0.020598、項 (0.5, 2K, K) で 0.020911 × 振幅。v の成分で足し合って 0.04151。"
                  "空間の誤差が最大の点（x ≈ 0、y = 1/4）と同じ模様。格子の点の倍率で 2 % まで小さい",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5（Δt = T ÷ ステップ数で厳密）",
        "退化": "該当しない：差は 2.4e-12〜3.9e-11 で、式の丸め 1e-16 の 1e4 倍以上",
        "床": 1000,
        "型": ["周期・一様・M2・T₆・時間の刻みつき"],
        "最小": {"周期・一様・M2・T₆・時間の刻みつき": {"組": "この台本の M0t：N = 32・32768 ステップで、差 9.494e-12、÷ Δt² = 0.04078（成分 u／v：0.02477／0.04078）", "値": 0.04078, "式": 0.04151}},
    },
    "P4 前提の値（丸めの積もりの無い値）：N = 128 の 32768 と 65536 で 0.063、N = 96 の 16384 と 32768 で 0.045": {
        "線": "T₆・M2、|e(128, 32768) − e(128, 65536)| ÷ e(128, 65536) が [0.058, 0.068]、|e(96, 16384) − e(96, 32768)| ÷ e(96, 32768) が [0.040, 0.050]",
        "見積もり": "差 = 0.0415 × (Δt₁² − Δt₂²)：N = 128 で 7.2e-12、N = 96 で 2.9e-11。割る数は、半離散の誤差（1.1260e-10・6.3477e-10）+ 時間の分",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5（Δt = T ÷ ステップ数で厳密）",
        "退化": "該当しない",
        "床": 1000,
        "型": ["周期・一様・M2・T₆・時間の刻みつき"],
        "最小": {"周期・一様・M2・T₆・時間の刻みつき": {"組": "この台本の M0t：N = 32・32768 ステップで、時間の分の係数 0.04078（式 0.04151 の 0.98 倍）。前提の値は、この係数 × Δt² の差 ÷ 誤差", "値": 0.04078, "式": 0.04151}},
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


def modal(n, sol, tmode, t=T_END, steps=None):
    """t での誤差（両成分の最大。`formal.run_P` と同じノルム）。steps = None：時間について厳密な半離散の解。
    steps = 整数：SDIRK2（`periodic.run` の段）の、t = T_END での閉じた式の解（ステップを回さない）。"""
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
    if steps is None:
        el = np.exp(lam * t)
        w = (el - math.exp(-t)) / (lam + 1.0)   # q_p = −b e^{−t}/(1 + λ)：`q′ = λ q + b e^{−t}` の特解
    else:
        assert t == T_END
        dt = T_END / steps
        gd = GAM * dt
        A = 1.0 / (1.0 - gd * lam)
        Rm1 = gd * lam * A + (1 - GAM) * dt * lam * A * A            # R − 1（式で。1 + … の丸めを避ける）
        Sc = A * ((1 - GAM) * dt * A * math.exp(-gd) + gd * math.exp(-dt))
        pos = Rm1 > -1.0
        el = np.where(pos, np.exp(steps * np.log1p(np.where(pos, Rm1, 0.0))), np.power(1.0 + Rm1, steps))   # Rⁿ
        w = Sc * (math.exp(-T_END) - el) / (math.expm1(-dt) - Rm1)
    q = [el * a[c] + w * b[c] for c in (0, 1)]
    ex = F._fields(n, t, terms, False, "q")
    u = [np.fft.ifft2(q[c]).real for c in (0, 1)]
    eu, ev = float(np.abs(u[0] - ex[0]).max()), float(np.abs(u[1] - ex[1]).max())
    div = float(np.abs(np.fft.ifft2(cx * q[0] + cy * q[1])).max())
    return {"error": max(eu, ev), "u": eu, "v": ev, "div": div, "field": u}


def dif(a, b):
    """`ccd_periodic.read` の 305 行と同じ：2 つの場の差の最大（両成分）。"""
    return float(max(np.abs(a[c] - b[c]).max() for c in (0, 1)))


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
    worst = 0.0
    for sol in ("M1", "M2"):
        fl = [modal(64, sol, "T4", steps=x)["field"] for x in (16, 32, 64, 128)]
        d = [dif(fl[i], fl[i + 1]) for i in range(3)]
        worst = max(worst, max(abs(x / y - 1) for x, y in zip(d, REC_TIME[sol])))
        print("(K3) T₄・%s・N = 64 の場の差 %s（記録 %s）" % (sol, "・".join("%.6e" % x for x in d), "・".join("%.6e" % x for x in REC_TIME[sol])))
    ok["K3"] = worst <= 1e-3
    print("(K3) 相対の差の最大 %.1e  %s" % (worst, "当たり" if ok["K3"] else "外れ"))
    e1, e2 = modal(48, "M1", "T4", steps=8192)["error"], modal(48, "M1", "T4", steps=16384)["error"]
    v = abs(e1 - e2) / e2
    ok["K4"] = abs(v / REC_M1S_1 - 1) <= 0.03
    print("(K4) T₄・M1・N = 48 の前提の値 %.5f（記録 %.5f、比 %.4f）  %s" % (v, REC_M1S_1, v / REC_M1S_1, "当たり" if ok["K4"] else "外れ"))
    mt, ms = modal(32, "M2", "T6", steps=32768), modal(32, "M2", "T6")
    dtq = (T_END / 32768) ** 2
    print("(M0t) (P6t) T₆・M2・N = 32・32768 ステップ：誤差 %.6e、半離散との差 %.3e（÷ Δt² = %.5f）。成分（u／v）の差 ÷ Δt²：%.5f／%.5f"
          % (mt["error"], mt["error"] - ms["error"], (mt["error"] - ms["error"]) / dtq, (mt["u"] - ms["u"]) / dtq, (mt["v"] - ms["v"]) / dtq))
    ok["M0t"] = True
    return ok


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def main():
    res = {}
    d = [abs(modal(n, "M1", "T6")["error"] / modal(n, "M1", "T4")["error"] - 1) for n in (16, 32)]
    hit = all(x <= 1e-6 for x in d)
    print("P0：M1 の T₆ と T₄ の誤差の相対の差 %.1e・%.1e（N = 16・32）  %s" % (d[0], d[1], "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("P0")][0]] = hit
    ns = (32, 48, 64, 96, 128)
    m = {n: modal(n, "M2", "T6") for n in ns}
    co = {n: m[n]["error"] / theta6(n) for n in ns}
    live = all(m[n]["error"] >= 1e-13 for n in ns)
    hit = live and all(0.9 * COEF <= co[n] <= 1.1 * COEF and m[n]["v"] >= m[n]["u"] for n in ns)
    print("P1：誤差 %s、÷ θ⁶ = %s、u の成分 ÷ θ⁶ = %s  %s"
          % ("・".join("%.4e" % m[n]["error"] for n in ns), "・".join("%.4e" % co[n] for n in ns),
             "・".join("%.3e" % (m[n]["u"] / theta6(n)) for n in ns), ("当たり" if hit else "外れ") if live else "読めない（退化）"))
    res[[k for k in PRED if k.startswith("P1")][0]] = hit
    sl = [slope(m[64]["error"], m[96]["error"], 64, 96), slope(m[96]["error"], m[128]["error"], 96, 128)]
    hit = live and all(5.7 <= x <= 6.3 for x in sl)
    print("P2：傾き %.3f・%.3f  %s" % (sl[0], sl[1], ("当たり" if hit else "外れ") if live else "読めない（退化）"))
    res[[k for k in PRED if k.startswith("P2")][0]] = hit
    runs = [(32, 32768), (48, 32768), (64, 32768), (96, 32768), (96, 16384), (128, 32768), (128, 65536)]
    d = {k: modal(k[0], "M2", "T6", steps=k[1]) for k in runs}
    cf = {k: (d[k]["error"] - m[k[0]]["error"]) / (T_END / k[1]) ** 2 for k in runs}
    hit = all(0.0374 <= cf[k] <= 0.0416 for k in runs)
    print("P3：閉じた式の誤差 %s" % "、".join("(%d, %d) %.6e" % (k[0], k[1], d[k]["error"]) for k in runs))
    print("    （閉じた式 − 半離散）÷ Δt² = %s  %s" % ("・".join("%.5f" % cf[k] for k in runs), "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("P3")][0]] = hit
    p128 = abs(d[(128, 32768)]["error"] - d[(128, 65536)]["error"]) / d[(128, 65536)]["error"]
    p96 = abs(d[(96, 16384)]["error"] - d[(96, 32768)]["error"]) / d[(96, 32768)]["error"]
    hit = 0.058 <= p128 <= 0.068 and 0.040 <= p96 <= 0.050
    print("P4：前提の値 N = 128：%.5f、N = 96：%.5f  %s" % (p128, p96, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("P4")][0]] = hit
    e = {n: d[(n, 32768)]["error"] for n in (32, 48, 64, 96, 128)}
    print("    傾き（閉じた式。印字だけ）：32768 ステップで 48 → 64 %.3f、64 → 96 %.3f、96 → 128 %.3f。96（32768）→ 128（65536）%.3f"
          % (slope(e[48], e[64], 48, 64), slope(e[64], e[96], 64, 96), slope(e[96], e[128], 96, 128),
             slope(e[96], d[(128, 65536)]["error"], 96, 128)))
    return res


if __name__ == "__main__":
    entry8(tools, main, {}, PRED, TOOLS, __file__)
