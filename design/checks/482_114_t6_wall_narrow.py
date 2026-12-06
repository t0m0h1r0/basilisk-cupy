"""#482 順 114（B：#145 7456588449・#482 7456588681。行：G1。壁）：`T₆` の壁の端の行の、係数の質。#518 の 78 節。門つき（`_template.entry9`）。
方式の名：**CCD から導いた `T₆`（閉じ方：CCD の組の端の数点で作り替えた端の行）**。CCD そのものではない。
  順 113（77 節）と同じ対 `D = H_c⁻¹ 𝔻`、`G = −H_v⁻¹ 𝔻ᵀ`、同じ内部の行 `𝔻 = (15/8) Δ − (7h/16) M D₁ + (h²/32) Δ D₂`、同じ端 3 次の条件
  （発散・勾配・壁の頂点の応力・`H_c` の求積）。**替えるのは、端の行の補正の形だけ**：
  順 113（型 V）：頂点の値だけの補正 `E v`（K 行 × 列 0..W。W = 51）。
  **この台本（型 C）：CCD の 1 回の結合の解きの組 `(v, p, q) = (v, D₁v, D₂v)` の、端の R + 1 点の線形結合**
      `(𝔻 v)_i = (𝔻_ライブラリ v)_i + Σ_{r ≤ R} [α_ir v_r + β_ir p_r + γ_ir q_r]`（行 i < K）。
  ねらい：ライブラリの形の「列（勾配）の条件の外れ」は、壁から 1 列あたり約 1/2 でしか減らない（77.2 節）。この尾は、CCD の結合の系の逆を通った
      壁の閉じ方の影響で、`D₁ᵀ`・`D₂ᵀ` を端の数点の量に当てた物の尾と同じ形をしている筈：β・γ の項（`D₁ᵀβ`・`D₂ᵀγ`）で尾ごと打ち消せば、
      未知数は端の数点だけで済む（**見込み。M0 で、式が解けるか〔残差〕を先に見る**）。
  条件は α・β・γ・`H_v` について線形。式は、k 次のモーメントの行を長さの k 乗で割って解く（順 113 の教訓）。列の条件は j = 0..WC（= 70）の全てに課す。
選び方：min（最小ノルム）、accp（`H_v` を min の値に固定し、端の行・列の 4 次のモーメントの二乗和を最小に）。順 113 と同じ決まり。
模型：順 113 と同じ（射影：壁の文書の 5 節。Stokes の段：壁の文書の 6.3 節の模型、粘着壁、対から作る粘性）。

道具の行（`--tools`）
  (T1) 既知の答え：順 113 の主の形（型 V・accp・K = 5・W = 51）を、この台本の作り（`build`）に通した射影の模型の誤差が、順 113 の記録
       （N = 128・256：4.0338e-05・7.0140e-07）に相対 1e-3。Stokes の段（N = 128・4096 ステップ）が 2.4901e-05 に相対 1e-3。
  (T2) 既知の答え（比べの基準）：壁の文書の 6.3 節の CD のコンパクトな対（S-acc）の Stokes の段の誤差（N = 64・128：2.64e-6・1.61e-7）を相対 1 % で再現。
  (T3) ライブラリの CCD の `D₁`・`D₂` は、端の行でも 3 次式に厳密（外れ ≤ 1e-10）：発散の条件の式の前提。
  (S1 感度) 射影の模型が端の次数を見分ける：順 111 の (L)（全体 2 次）の傾きが 2.0 ± 0.1 で、順 113 の最小ノルムの解（3.83）と 1 以上違う。
  (M0) 型 C の (K, R) の表（印字）：式の残差、階数、重みの正、4 次のモーメントの残差、射影の模型の N = 32・64 の誤差。

見込み：下の PRED。**段 1（このコミット）は、作りの見込み P0 だけ。M0（式が解けるか、最小の組）を出した後、段 2 で見込みを足して固定する。**

実行の記録
  段 1 の初めの版（c951b06。`--tools`、数秒）：道具の行 T1〜T3・S1 は当たり。M0（見込みは、まだ固定していない）：
    **型 C の式は、R = 5（端の 6 点）から解ける**：K = 5 で、R = 3・4 は残差 4.5e-4・1.1e-5（解けない）、R = 5・6・8 は 1.7e-15。重みは全て正
    （R = 5：H_v 0.3488・1.2263・0.9558・0.9123・1.0758・0.9811・1.0000）。係数の大きさは α 0.06・β 0.04・γ 0.04。
    射影の模型（N = 32・64）：K = 5・R = 5 の min 1.764e-04・1.121e-05、accp 1.652e-04・1.050e-05（傾き 3.98）。K = 8・R = 8 の accp 1.030e-04・6.207e-06。
    端のモーメントの外れ（行／列。N = 64）：K = 5・R = 5・accp で k = 4：3.4／0.59、5：17／3.1、6：1.0e2／34。
    比べ：順 113 の主の形（型 V・幅 51）は k = 4：3.6／1.7、**5：1.4e5／7.3、6：1.8e7／41**（発散の側の 5 次・6 次が大きい）。
    この版の accp は、目的の式（4 次のモーメント）を長さの 4 乗で割っていて、罰の項（1e-3）に負けていた（min とほとんど同じ値）：
    目的の式は割らない形に直す。M0 に Stokes の段（N = 32・64）を足す。
  段 1 の 2 つ目の版（f88d60f。`--tools`）：道具の行は当たり。M0（射影 N = 32・64／Stokes の段 N = 32・64、4096 ステップ）：
    K = 5・R = 5：min 1.764e-04・1.121e-05／7.156e-05・4.789e-06、accp 1.657e-04・1.053e-05／6.735e-05・4.504e-06（傾き 3.98／3.90）
    K = 6・R = 6・accp：1.387e-04・8.763e-06／5.801e-05・3.811e-06。K = 8・R = 8・accp：9.281e-05・5.517e-06／4.466e-05・2.665e-06（4.07／4.07）
    比べ：CD のコンパクトな対（壁の文書の 6.3 節）の Stokes の段は、S-acc で 4.37e-5・2.64e-6・1.61e-7、S-min で 2.27e-4・1.72e-5・1.18e-6（N = 32・64・128）。
    4 次のモーメントの残差は、accp でも 2.5〜5 で下げ止まる（対角の重みでは端 4 次にできない：端の次数は内部の次数の半分まで）。
    → 決まりを足す（3 つ目の版を流す前に固定）：主の形＝Stokes の段の N = 64 の誤差が最小の (K, R)・accp（1.1 倍以内なら幅の小さい方）。
      最小の幅の形＝R が最小の物。表に (8, 6)・(10, 10)・(12, 12) を足す。
  段 1（f7c0bd5。`--tools`、約 10 秒）：道具の行は全て当たり。足した行（accp。射影 N = 32・64／Stokes の段 N = 32・64）：
    (8, 6) 1.101e-04・6.908e-06／4.746e-05・3.059e-06、(10, 10) 7.586e-05・3.791e-06（傾き 4.32）／4.346e-05・2.247e-06（4.27）、
    (12, 12) 6.955e-05・2.861e-06（4.60）／4.386e-05・2.057e-06（4.41）。重みは全て正、式の残差 1.7e-15。
    端のモーメントの外れ（行／列）：(10, 10) k = 4：0.83／0.24、5：1.4e2／51、6：2.8e3／9.6e2。(12, 12) k = 4：0.56／0.17、5：2.5e2／87、6：5.7e3／1.9e3。
    決まりで：Stokes の段の N = 64 の最小は (12, 12) の 2.057e-06。1.1 倍以内（≤ 2.263e-06）に (10, 10) の 2.247e-06 → **主の形は K = R = 10**。
    最小の幅の形は K = R = 5。
  段 2（e2bd420。見込み X1〜X4 を固定）→ 読む行（`--read`、後ろで約 1 分）：**見込み 5 本、外れ 0 本**。`--ack … 0`。
    P0 当たり：主の形（K = R = 10・accp）N = 64・128：重みは正、発散 ≤ 4.1e-13、冪等 ≤ 2.7e-13、ノルムの比 0.8098
    X1 当たり：主の形の Stokes の段 N = 64・128・256：2.2474e-06・1.2123e-07・6.8941e-09（CD の S-acc との比 0.851・0.753）
    X2 当たり：主の形の射影の模型 3.7909e-06・2.2028e-07・1.3538e-08・8.4637e-10（N = 64〜512。傾き 4.105・4.024・4.000）、Stokes の段の傾き 4.212・4.136。
              ノルムの比の最大 0.99975589、発散 ≤ 1.3e-13、対称からの外れ 2.2e-16、固有値 −2.03e+03〜−2.92
    X3 当たり：最小の幅の形の Stokes の段 4.5035e-06・2.9131e-07・1.8526e-08（傾き 3.950・3.975）。N = 128 は CD の 1.81 倍
    X4 当たり：N = 128 の 型 C・主の形 ÷ 型 V：射影 0.00546、Stokes の段 0.00487
  測るだけの行 `--measure coeffs`（09f5718）：主の形（K = R = 10）と最小の幅の形（K = R = 5）の照らし用の数。値は #518 の 78.5 節。
    主の形：H_v 0.348416024943・1.228417478813・0.950422231788・0.919426896965・1.070437422765・0.983238659365・0.999641285361、
            フロベニウスのノルム α 0.111050654125・β 0.085119561831・γ 0.064217522001。端の 4 次式の誤差 ÷ h³：0.72／0.25。
    最小の幅の形：H_v 0.348774739583・1.226265190972・0.955802951389・0.912252604166・1.075818142361・0.981086371528・1.000000000000、
            α 0.125913625553・β 0.107941069265・γ 0.103129981602。端の 4 次式の誤差 ÷ h³：5.5／0.67。
  測るだけの行 `--measure dump`（8de663c）：主の形の係数の表を `482_114_wall_t6_K10R10.json` に（SHA-256 8d972221…d85e3）。表から作り直した 𝔻 は設計の 𝔻 と同じ（差 0）。
  測るだけの行 `--measure gate`（39811c4。G の門の仕様 #145 7456753279 の 2・3 を、N = 128 で）：
    名札される：型 C の主の形（3 の残差 6.4e-16）・最小の幅の形（2.1e-16）、**ライブラリの閉じ方のまま（L6：補正なし。残差 0）**、**乱数の係数の型 C（8.5e-16）**。
    止まる：順 113 の型 V（3 の残差 8.3e-03）、順 111 の (L)（2 の外れ 5.6e-02）、CD のコンパクトな壁の対（2 の外れ 8.9e-02）。
    張る組の階数は 13（R = 10）・8（R = 5）＝ R + 3（G の数と同じ）。
    足しの案（端 3 次の条件を、返された H_c・H_v で照らす + 重みが正）：L6 の外れ 3.4e-01、乱数の型 C 2.9 で止まり、主の形 1.8e-15・最小の幅の形 1.6e-15 は通る。
  測るだけの行 `--measure sens`（ee0b53d。A の #145 7457116095 の 1 への材料）：主の形の accp の係数が、作り方の細部でどれだけ動くか。
    基準：未知数 337、式 331、階数 83、4 次のモーメントの残差 1.595561、Stokes の段 N = 64 の誤差 2.2474e-06。
    |Δα|・|Δβ|・|Δγ| の最大：LAM = 1e-2 で 1.3e-04・9.4e-05・1.2e-04、LAM = 1e-4 で 1.3e-02・9.4e-03・1.2e-02、LAM = 1e-6 で 1.3e+02・9.5e+01・1.2e+02
    （Stokes の段の誤差 2.2473e-06・2.2558e-06・**2.7641e-05**：罰が弱すぎると、係数が大きくなり、誤差が 10 倍）。
    特異値の打ち切り 1e-10・1e-8：差 0。列 j = 0..60：6.3e-07〜9.6e-07、**列 j = 0..90：2.1e-04・1.2e-04・1.3e-04、n = 128 の行列：2.1e-04・7.7e-05・1.1e-04**、
    n = 512 の行列：差 0。どの行も、H_v の差 ≤ 3e-12、式の残差 ≤ 2.5e-12、4 次のモーメントの残差 1.595561（7 桁まで同じ）、
    Stokes の段の誤差は LAM ≥ 1e-2・列・n の行で 2.2473e-06〜2.2475e-06。
    ＝ **係数は、条件の式の丸めの桁の違い（遠い列、行列の大きさ）で 1e-4 の桁まで動く（最小の点が平ら）。性質と模型の誤差は動かない。**
    D が 78.5 節に書いた「D の数と 1e-8 で一致」は、成り立たない線だった（D の誤り：別の作りでの再現を確かめずに線を置いた）。
  測るだけの行 `--measure lib4w`（ee0b53d）：対照 (L) の重み。H_c/h = 1。H_v/h（壁の頂点・1..7）＝ 0.4636788231・1.0228870682・1.0255327716・
    0.9820464766・1.0085407751・0.9960899447・1.0017815983・0.9991887100（N = 64・128 で同じ。内部の最小・最大 0.982046・1.025533）。
  測るだけの行 `--measure sliptools`（ee0b53d。滑る壁の Stokes の段の模型の既知の答え）：全て当たり。
    sbp21 5.3192e-04・1.3298e-04（傾き 2.00）、sbp42 6.1480e-05・7.6185e-06（3.01）、対照 (L) 3.8595e-04・1.0154e-04（1.93）。
    主の形・N = 64・M2：2048 と 4096 ステップの誤差 6.4907e-06・6.4911e-06、対称からの外れ 3.1e-16、発散 8.7e-14。
  測るだけの行 `--measure slip`（ee0b53d。滑る壁の模型。N = 32・64・128・256、4096 ステップ。誤差と傾き）：
    M1：主の形 6.6222e-05・3.2259e-06・1.1089e-07・4.0046e-09（4.360・4.862・4.791）、最小の幅の形 4.6056e-05・1.9316e-06・1.2142e-07・7.8717e-09
        （4.576・3.992・3.947）、対照 (L) 9.8181e-04・2.6499e-04・6.8698e-05・1.7481e-05（1.889・1.948・1.974）
    M2：主の形 1.3480e-04・6.4911e-06・2.2216e-07・7.0697e-09（4.376・4.869・4.974）、最小の幅の形 8.7975e-05・2.9733e-06・1.8005e-07・1.1773e-08
        （4.887・4.046・3.935）、対照 (L) 1.3893e-03・3.8595e-04・1.0154e-04・2.6030e-05（1.848・1.926・1.964）。発散 ≤ 4.5e-13。
    読み：滑る壁の模型では、主の形（K = R = 10）は N ≤ 128 で最小の幅の形より誤差が大きく（N = 64 で 2.2 倍）、N = 256 で逆転する。
          粘着壁の模型（X1〜X3）では、主の形が全ての格子で小さい。主の形の傾きは、読む格子で 4.8〜5.0（4 へ上から）。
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
from _template import entry9  # noqa: E402


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P113 = _load("p113", "482_113_t6_wall.py")
P111, SEL = P113.P111, P113.SEL
NREF, WC, NHV = 256, 70, 7
LAM, RC = 1e-3, None                                       # accp の罰の掛け数（零空間の座標に LAM：二乗和では LAM²）、特異値の打ち切り（None：既定）
TYPES = ["型 C：CCD の組の端の数点で作り替えた端の行", "型 V：頂点の値だけの補正（順 113）", "型 C・主の形（K = R = 10）", "型 C・最小の幅（K = R = 5）"]
CD_ACC = {32: 4.37e-5, 64: 2.64e-6, 128: 1.61e-7}             # 壁の文書の 6.3 節：CD のコンパクトな対（S-acc）の Stokes の段の誤差
TM, TN = "型 C・主の形（K = R = 10）", "型 C・最小の幅（K = R = 5）"

TOOLS = {
    "T1": {"長さ": "N = 128・256（順 113 の記録と同じ格子）。Stokes の段は N = 128・4096 ステップ"},
    "T2": {"長さ": "N = 64・128、4096 ステップ（壁の文書の 6.3 節と同じ）"},
    "T3": {"長さ": "N = 256（添字の単位。端の 12 行）"},
    "S1 感度": {"長さ": "N = 128・256"},
    "M0": {"長さ": "N = 32・64（印字だけ。射影と、Stokes の段 4096 ステップ）。係数は n = 256 の行列から"},
}

PRED = {
    "P0 随伴と厳密な射影は、端の行の形に依らず作りで成り立つ（型 C でも）": {
        "線": "型 C（M0 の決まりで選んだ (K, R)・accp）、N = 64・128：重みが全て正、射影の後の発散 ≤ 1e-9、冪等 ≤ 1e-9、`H` のノルムの比 ≤ 1 + 1e-10",
        "見積もり": "壁の文書の定理 1（どの 𝔻・どの正の対角の重みでも随伴）。重みが正でなければ「外れ」（存在しない）。式が解けなければ、この行は流れない（M0 で止まる）",
        "感度": "S1 感度",
        "時刻": "該当しない：定常の射影 1 回",
        "退化": "重みに正でない成分が在れば「外れ」",
        "床": "該当しない：丸めの量を読む行（線 1e-9 は、解きの丸め 1e-12 の 1000 倍）",
        "型": ["型 C：CCD の組の端の数点で作り替えた端の行"],
        "軸": {"格子": [64, 128]},
        "最小": {"型 C：CCD の組の端の数点で作り替えた端の行": "該当しない：見積もりではなく、証明済みの定理（壁の文書の定理 1）の値。重みの正と式の残差は、M0 で先に出す"},
    },
    # ---- 段 2（道具の行 M0〔版 f7c0bd5〕の後に足して固定。P0 は変えていない。型 C の N ≥ 128 の値は、まだ見ていない）
    "X1 主の形は、Stokes の段の誤差が、CD のコンパクトな壁の対（壁の文書の S-acc）以下（B の狙い。合否の線ではない）": {
        "線": "型 C・主の形（決まりで K = R = 10・accp）、Stokes の段・4096 ステップ：N = 128 の最大の誤差 ≤ 1.61e-7。N = 64 は 2.64e-6 以下（M0 で 2.247e-6）",
        "見積もり": "M0：N = 32・64 で 4.346e-05・2.247e-06（傾き 4.27：h⁴ の項に、h⁵ か h⁶ の項が 26 %・7 % 混ざる形）。次の倍で、"
                  "h⁵ なら 1.26e-7、h⁶ なら 1.33e-7。線 1.61e-7 に対して 2 割の余白",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5、4096 ステップ（Δt = T/4096 で厳密）。時間の誤差は 3e-13 の桁（順 113 の W5 で測った値）",
        "退化": "該当しない",
        "床": 1000,
        "型": [TM],
        "軸": {"格子": [64, 128]},
        "最小": {TM: {"組": "この台本の M0：K = R = 10・accp、Stokes の段 N = 32・64 の最大の誤差 4.346e-05・2.247e-06（傾き 4.27）", "値": 2.247e-06, "式": 2.64e-06,
                      "軸の値": {"格子": [32, 64]}}},
    },
    "X2 主の形は、射影の模型と Stokes の段で、4 次（上から近づく）。質量のノルムは増えない": {
        "線": "型 C・主の形：射影の模型の傾き 64 → 128 → 256 → 512 の 3 つ、Stokes の段の傾き 64 → 128 → 256 の 2 つが、全て [3.7, 4.6]。"
              "Stokes の段の全ての本で、ステップごとの質量のノルムの比 ≤ 1 + 1e-10、発散 ≤ 1e-9。N = 64 で、質量 × 粘性の対称からの外れ ≤ 1e-10、発散 0 の部分空間の固有値の最大 ≤ 0",
        "見積もり": "端 3 次 → 全体 4 次（順 113 の W2：最小ノルムの解で 3.96・3.99）。M0：傾き 4.32（射影）・4.27（Stokes の段）で、4 へ上から近づく",
        "感度": "S1 感度",
        "時刻": "Stokes の段は t = T = 0.5、4096 ステップ",
        "退化": "重みに正でない成分が在れば「外れ」",
        "床": 1000,
        "型": [TM],
        "軸": {"格子": [64, 128, 256, 512], "模型": ["射影", "Stokes"]},
        "最小": {TM: {"組": "この台本の M0：K = R = 10・accp、N = 32・64：射影 7.586e-05・3.791e-06（傾き 4.32）、Stokes の段 4.346e-05・2.247e-06（傾き 4.27）", "値": 4.27, "式": 4.0,
                      "軸の値": {"格子": [32, 64], "模型": ["射影", "Stokes"]}}},
    },
    "X3 最小の幅の形（端の 6 点）は、4 次（下から近づく）で、Stokes の段の誤差は CD のコンパクトな対の 2.2 倍以内": {
        "線": "型 C・最小の幅（決まりで K = R = 5・accp）：Stokes の段の傾き 64 → 128 → 256 の 2 つが [3.7, 4.3]。N = 128 の最大の誤差 ≤ 2.2 × 1.61e-7 = 3.54e-7。質量のノルムの比 ≤ 1 + 1e-10",
        "見積もり": "M0：N = 32・64 で 6.735e-05・4.504e-06（傾き 3.90）。次の倍で 4.504e-6 ÷ 2^3.95 = 2.9e-7（CD の 1.8 倍）",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5、4096 ステップ",
        "退化": "該当しない",
        "床": 1000,
        "型": [TN],
        "軸": {"格子": [64, 128, 256]},
        "最小": {TN: {"組": "この台本の M0：K = R = 5・accp、Stokes の段 N = 32・64 の最大の誤差 6.735e-05・4.504e-06（傾き 3.90）", "値": 3.90, "式": 4.0,
                      "軸の値": {"格子": [32, 64]}}},
    },
    "X4 主の形の誤差は、順 113 の主の形（型 V・幅 51 列）の 1/50 以下（N = 128）": {
        "線": "N = 128：射影の模型と Stokes の段の両方で、型 C・主の形の最大の誤差 ÷ 型 V・accp の最大の誤差 ≤ 0.02",
        "見積もり": "型 V：4.0338e-05（射影）・2.4901e-05（Stokes の段）。型 C・主の形：射影は 3.791e-6 ÷ 2^4.2 = 2.1e-7、Stokes は X1 の 1.3e-7：比は 0.005",
        "感度": "S1 感度",
        "時刻": "Stokes の段は t = T = 0.5、4096 ステップ",
        "退化": "該当しない",
        "床": 1000,
        "型": [TM],
        "軸": {"格子": [128], "模型": ["射影", "Stokes"]},
        "最小": {TM: {"組": "この台本の M0：K = R = 10・accp、N = 32・64 の射影 7.586e-05・3.791e-06、Stokes の段 4.346e-05・2.247e-06。"
                            "型 V は N = 128 が最小の格子（道具の行 T1：4.0338e-05・2.4901e-05）", "値": 2.247e-06, "式": 2.4901e-05,
                      "軸の値": {"格子": [32, 64], "模型": ["射影", "Stokes"]}}},
    },
}


# ----------------------------------------------------------- 型 C の設計 -----------------------------------------------------------
def ccd(n):
    from basilisk_cupy.discretization.ccd import ccd_matrices
    D1, D2 = ccd_matrices(n + 1, 1.0, "extrapolate", "extrapolate")[:2]
    D1 = np.asarray(D1.todense() if hasattr(D1, "todense") else D1)
    D2 = np.asarray(D2.todense() if hasattr(D2, "todense") else D2)
    return D1, D2


_CACHE = {}


def design(K, R, kind):
    """型 C の係数。返す：alpha・beta・gamma（K × (R+1)）、hc（K 点。先頭 5 点が求積の値）、hv（7 点。壁の頂点が先頭）、残差など。添字の単位。"""
    key = (K, R, kind)
    if key in _CACHE:
        return _CACHE[key]
    n = NREF
    B = P113.bbd_lib(n)
    D1, D2 = ccd(n)
    hc = np.ones(K)
    hc[:5] = P113.hc_ends()
    nb = K * (R + 1)
    nun = 3 * nb + NHV
    idx = lambda t, i, r: t * nb + i * (R + 1) + r                         # noqa: E731  t = 0（α）・1（β）・2（γ）
    jj = np.arange(n + 1)
    cc = np.arange(n) + 0.5
    A, b, Ao, bo = [], [], [], []
    L = float(R + K)
    for i in range(K):
        for k in range(5):
            row = np.zeros(nun)
            w = (jj - (i + 0.5)) ** k
            for r in range(R + 1):
                row[idx(0, i, r)] = w[r]
                row[idx(1, i, r)] = float(D1[r, :] @ w)
                row[idx(2, i, r)] = float(D2[r, :] @ w)
            tgt = (hc[i] if k == 1 else 0.0) - P113.row_mom(B, i, k)
            s = L ** (-k) if k < 4 else 1.0                                # 条件の式は割る。目的の式（4 次のモーメント）は割らない
            (A if k < 4 else Ao).append(row * s)
            (b if k < 4 else bo).append(tgt * s)
    for j in range(WC + 1):
        for k in range(5):
            row = np.zeros(nun)
            for i in range(K):
                w = ((i + 0.5) - j) ** k
                if j <= R:
                    row[idx(0, i, j)] = w
                for r in range(R + 1):
                    row[idx(1, i, r)] = D1[r, j] * w
                    row[idx(2, i, r)] = D2[r, j] * w
            tgt = -P113.col_mom(B, j, k) - (1.0 if (k == 0 and j == 0) else 0.0)
            if k == 1:
                if j < NHV:
                    row[3 * nb + j] = 1.0
                else:
                    tgt -= 1.0
            s = max(L, float(j)) ** (-k) if k < 4 else (1.0 if j <= R + K else 0.0)   # 目的は、端の R + K 列までの 4 次のモーメント
            (A if k < 4 else Ao).append(row * s)
            (b if k < 4 else bo).append(tgt * s)
    if kind == "accp":
        hv_fix = design(K, R, "min")["hv"]
        for j in range(NHV):
            row = np.zeros(nun)
            row[3 * nb + j] = 1.0
            A.append(row); b.append(float(hv_fix[j]))
    A, b, Ao, bo = np.array(A), np.array(b), np.array(Ao), np.array(bo)
    x0 = np.zeros(nun)
    x0[3 * nb:] = 1.0
    dx, *_ = np.linalg.lstsq(A, b - A @ x0, rcond=RC)
    xp = x0 + dx
    if kind == "accp":
        Z = null_space(A, rcond=RC)
        if Z.shape[1]:
            Aq = np.vstack([Ao @ Z, LAM * Z])
            bq = np.concatenate([bo - Ao @ xp, LAM * (x0 - xp)])
            z, *_ = np.linalg.lstsq(Aq, bq, rcond=None)
            xp = xp + Z @ z
    out = {"alpha": xp[:nb].reshape(K, R + 1), "beta": xp[nb:2 * nb].reshape(K, R + 1), "gamma": xp[2 * nb:3 * nb].reshape(K, R + 1),
           "hc": hc, "hv": xp[3 * nb:], "K": K, "R": R, "residual": float(np.abs(A @ xp - b).max()),
           "obj": float(np.linalg.norm(Ao @ xp - bo)), "rank": int(np.linalg.matrix_rank(A)), "shape": A.shape, "nullity": int(A.shape[1] - np.linalg.matrix_rank(A))}
    _CACHE[key] = out
    return out


def build(n, sol):
    """sol：型 C の設計（`design` の戻り）か、("V", 順 113 の kind)。返す：順 113 の `pair` と同じ鍵。"""
    if isinstance(sol, tuple) and sol[0] == "V":
        return P113.pair(n, sol[1])
    h = 1.0 / n
    B = P113.bbd_lib(n)
    D1, D2 = ccd(n)
    K, R = sol["K"], sol["R"]
    assert n >= 2 * (max(K, R) + 2), "格子が、端の行の幅の 2 倍より小さい"
    hc, hv = np.ones(n), np.ones(n + 1)
    for i in range(K):
        for r in range(R + 1):
            a, be, g = sol["alpha"][i, r], sol["beta"][i, r], sol["gamma"][i, r]
            B[i, r] += a
            B[i, :] += be * D1[r, :] + g * D2[r, :]
            B[n - 1 - i, n - r] -= a                                      # 鏡像：x → n − x で、v は同じ、p は符号が返る、q は同じ。作用素の出力は符号が返る
            B[n - 1 - i, :] += be * D1[n - r, :] - g * D2[n - r, :]
        hc[i] = hc[n - 1 - i] = sol["hc"][i]
    for j in range(NHV):
        hv[j] = hv[n - j] = sol["hv"][j]
    Dfull = B / (hc[:, None] * h)
    Hc, Hv = hc * h, hv * h
    Gfull = -(Dfull.T * Hc) / Hv[:, None]
    return {"D": Dfull, "G": Gfull, "Hc": Hc, "Hv": Hv, "Dy": Dfull[:, 1:n], "Gy": Gfull[1:n, :],
            "Lu": Dfull @ Gfull, "Lv": (Gfull @ Dfull)[1:n, 1:n], "pos": bool(hc.min() > 0 and hv.min() > 0)}


def proj(n, sol):
    O = build(n, sol)
    r = P111.project(n, O["Dy"], O["Gy"], O["Hc"], O["Hv"][1:n])
    r["pos"] = O["pos"]
    return r


def stokes(n, sol, steps):
    saved = SEL.build
    try:
        SEL.build = lambda nn, s: build(nn, s)
        u, ue, emax, dmax = SEL.march(n, sol, steps)
    finally:
        SEL.build = saved
    return float(np.abs(u - ue).max()), emax, dmax


def stokes_structure(n, sol):
    saved = SEL.build
    try:
        SEL.build = lambda nn, s: build(nn, s)
        return SEL.structure(n, sol)
    finally:
        SEL.build = saved


def slope(e1, e2, r=2.0):
    return math.log(e1 / e2) / math.log(r)


def end_moments(n, O, ks=(3, 4, 5, 6), rows=9):
    """端の rows 行・列の、k 次のモーメントの外れの最大（添字の単位。自分の点のまわり。左の壁）。"""
    h = 1.0 / n
    B = O["D"] * (O["Hc"][:, None])                                       # 添字の単位の 𝔻
    out = {}
    for k in ks:
        rd = max(abs(P113.row_mom(B, i, k) - (O["Hc"][i] / h if k == 1 else 0.0)) for i in range(rows))
        cd = max(abs(P113.col_mom(B, j, k) + (O["Hv"][j] / h if k == 1 else 0.0)) for j in range(1, rows + 1))
        out[k] = (rd, cd)
    return out


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
GRID_KR = [(5, 3), (5, 4), (5, 5), (5, 6), (5, 8), (6, 5), (6, 6), (8, 6), (8, 8), (10, 10), (12, 12)]


def tools():
    ok = {}
    e = {n: proj(n, ("V", "accp"))["max"] for n in (128, 256)}
    es = stokes(128, ("V", "accp"), 4096)[0]
    ok["T1"] = abs(e[128] / 4.0338e-05 - 1) <= 1e-3 and abs(e[256] / 7.0140e-07 - 1) <= 1e-3 and abs(es / 2.4901e-05 - 1) <= 1e-3
    print("(T1) 順 113 の主の形を、この台本の作りで：射影 %.4e・%.4e（記録 4.0338e-05・7.0140e-07）、Stokes の段 %.4e（記録 2.4901e-05）  %s"
          % (e[128], e[256], es, "当たり" if ok["T1"] else "外れ"))
    cd = P113._stokes_cd()
    ok["T2"] = cd is not None and abs(cd[0] / 2.64e-6 - 1) <= 0.01 and abs(cd[1] / 1.61e-7 - 1) <= 0.01
    print("(T2) CD のコンパクトな対（壁の文書の S-acc）の Stokes の段：%s（壁の文書 2.64e-6・1.61e-7）  %s"
          % ("・".join("%.3e" % v for v in cd) if cd else "流せない", "当たり" if ok["T2"] else "外れ"))
    D1, D2 = ccd(NREF)
    jj = np.arange(NREF + 1)
    d3 = 0.0
    for r in range(12):
        for k in range(4):
            w = (jj - r) ** k
            d3 = max(d3, abs(float(D1[r, :] @ w) - (1.0 if k == 1 else 0.0)), abs(float(D2[r, :] @ w) - (2.0 if k == 2 else 0.0)))
    ok["T3"] = d3 <= 1e-10
    print("(T3) ライブラリの D₁・D₂ の、端の 12 行の 3 次式までの外れ %.1e  %s" % (d3, "当たり" if ok["T3"] else "外れ"))
    e2 = {n: proj(n, ("V", "lib4"))["max"] for n in (128, 256)}
    e3 = {n: proj(n, ("V", "min"))["max"] for n in (128, 256)}
    s2, s3 = slope(e2[128], e2[256]), slope(e3[128], e3[256])
    ok["S1 感度"] = abs(s2 - 2.0) <= 0.1 and s3 - s2 >= 1.0
    print("(S1 感度) 順 111 の (L) %.2f、順 113 の最小ノルムの解 %.2f  %s" % (s2, s3, "当たり" if ok["S1 感度"] else "外れ"))
    m0()
    ok["M0"] = True
    return ok


def m0():
    print("(M0) 型 C の (K, R) の表（係数は n = %d の行列から。列の条件は j = 0..%d）" % (NREF, WC))
    for K, R in GRID_KR:
        for kind in ("min", "accp"):
            S = design(K, R, kind)
            line = "     K = %d・R = %d・%s：式 %d × 未知数 %d、階数 %d、式の残差 %.1e、4 次のモーメントの残差 %.3e、H_v（壁・1..6）%s" % (
                K, R, kind, S["shape"][0], S["shape"][1], S["rank"], S["residual"], S["obj"], "・".join("%.4f" % v for v in S["hv"]))
            if S["residual"] <= 1e-9:
                r = {n: proj(n, S) for n in (32, 64)}
                st = {n: stokes(n, S, 4096)[0] for n in (32, 64)}
                mm = end_moments(64, build(64, S))
                line += "｜射影 N = 32・64：%.3e・%.3e（傾き %.2f）、Stokes の段 %.3e・%.3e（傾き %.2f）、重みは正 %s、係数の最大 α %.2f・β %.2f・γ %.2f、端のモーメントの外れ（行／列）k = 4：%.1e／%.1e、5：%.1e／%.1e、6：%.1e／%.1e" % (
                    r[32]["max"], r[64]["max"], slope(r[32]["max"], r[64]["max"]), st[32], st[64], slope(st[32], st[64]), r[64]["pos"],
                    float(np.abs(S["alpha"]).max()), float(np.abs(S["beta"]).max()), float(np.abs(S["gamma"]).max()),
                    mm[4][0], mm[4][1], mm[5][0], mm[5][1], mm[6][0], mm[6][1])
            else:
                line += "｜解けない（残差が 1e-9 より大きい）"
            print(line)
    O = build(128, ("V", "accp"))
    mm = end_moments(128, O, rows=9)
    print("(M0) 比べ：順 113 の主の形（型 V・accp）の端のモーメントの外れ（行／列）k = 4：%.1e／%.1e、5：%.1e／%.1e、6：%.1e／%.1e"
          % (mm[4][0], mm[4][1], mm[5][0], mm[5][1], mm[6][0], mm[6][1]))


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def feasible():
    out = []
    for K, R in GRID_KR:
        S = design(K, R, "accp")
        if S["residual"] <= 1e-9 and S["hv"].min() > 0 and S["hc"].min() > 0:
            out.append(S)
    return out


def chosen(which="main"):
    """決まり（M0 の 2 つ目の版の後、3 つ目の版を流す前に固定）：式の残差 ≤ 1e-9・重みが全て正の (K, R)・accp のうち、
    "narrow"：R が最小（同じ R なら K が最小）＝最小の幅の形。
    "main"：Stokes の段の最小の組（N = 64・4096 ステップ）の誤差が最小の物。ただし、それの 1.1 倍以内の物が在れば、その中で max(K, R) が最小の物＝主の形。"""
    F = feasible()
    if not F:
        return None
    if which == "narrow":
        return sorted(F, key=lambda S: (S["R"], S["K"]))[0]
    e = [(stokes(64, S, 4096)[0], S) for S in F]
    best = min(v for v, _ in e)
    return sorted([S for v, S in e if v <= 1.1 * best], key=lambda S: (max(S["K"], S["R"]), S["R"], S["K"]))[0]


def main():
    res = {}
    S = chosen()
    hit = S is not None
    if hit:
        for n in (64, 128):
            r = proj(n, S)
            good = r["pos"] and r["div"] <= 1e-9 and r["idem"] <= 1e-9 and r["norm_ratio"] <= 1 + 1e-10
            hit = hit and good
            print("P0：型 C（K = %d・R = %d・accp）N = %d：重みは正 %s、発散 %.1e、冪等 %.1e、ノルムの比 %.6f" % (S["K"], S["R"], n, r["pos"], r["div"], r["idem"], r["norm_ratio"]))
    else:
        print("P0：決まりを満たす (K, R) が無い")
    print("P0  %s" % ("当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("P0")][0]] = hit
    key = lambda p: [k for k in PRED if k.startswith(p)][0]                # noqa: E731
    N_ = chosen("narrow")
    print("    決まりで選んだ形：主 K = %d・R = %d、最小の幅 K = %d・R = %d" % (S["K"], S["R"], N_["K"], N_["R"]))
    same = (S["K"], S["R"]) == (10, 10) and (N_["K"], N_["R"]) == (5, 5)
    st = {(nm, n): stokes(n, sol, 4096) for nm, sol in (("main", S), ("narrow", N_)) for n in (64, 128, 256)}
    pr = {n: proj(n, S) for n in (64, 128, 256, 512)}
    for nm in ("main", "narrow"):
        print("    Stokes の段 (%s)：最大の誤差 %s、ノルムの比の最大 %.8f、発散 %.1e"
              % (nm, "・".join("%.4e" % st[(nm, n)][0] for n in (64, 128, 256)), max(st[(nm, n)][1] for n in (64, 128, 256)), max(st[(nm, n)][2] for n in (64, 128, 256))))
    e128 = st[("main", 128)][0]
    hit = same and e128 <= CD_ACC[128] and st[("main", 64)][0] <= CD_ACC[64]
    print("X1：主の形の Stokes の段 N = 64・128：%.4e・%.4e（CD の S-acc 2.64e-6・1.61e-7。比 %.3f・%.3f）  %s"
          % (st[("main", 64)][0], e128, st[("main", 64)][0] / CD_ACC[64], e128 / CD_ACC[128], "当たり" if hit else "外れ"))
    res[key("X1")] = hit
    ep = [pr[n]["max"] for n in (64, 128, 256, 512)]
    sp = [slope(ep[i], ep[i + 1]) for i in range(3)]
    es = [st[("main", n)][0] for n in (64, 128, 256)]
    ss = [slope(es[i], es[i + 1]) for i in range(2)]
    sym, evmax, evmin = stokes_structure(64, S)
    safe = all(st[("main", n)][1] <= 1 + 1e-10 and st[("main", n)][2] <= 1e-9 for n in (64, 128, 256)) and all(pr[n]["pos"] for n in pr)
    hit = same and all(3.7 <= v <= 4.6 for v in sp + ss) and safe and sym <= 1e-10 and evmax <= 0
    print("X2：主の形：射影の模型 %s（傾き %s）、Stokes の段の傾き %s。ノルム・発散・重みの線 %s、対称からの外れ %.1e、固有値 %.3g〜%.3g  %s"
          % ("・".join("%.4e" % v for v in ep), "・".join("%.3f" % v for v in sp), "・".join("%.3f" % v for v in ss), "内" if safe else "外", sym, evmin, evmax, "当たり" if hit else "外れ"))
    res[key("X2")] = hit
    en = [st[("narrow", n)][0] for n in (64, 128, 256)]
    sn = [slope(en[i], en[i + 1]) for i in range(2)]
    hit = same and all(3.7 <= v <= 4.3 for v in sn) and en[1] <= 2.2 * CD_ACC[128] and all(st[("narrow", n)][1] <= 1 + 1e-10 for n in (64, 128, 256))
    print("X3：最小の幅の形：Stokes の段の傾き %s、N = 128 の誤差 %.4e（CD の %.2f 倍）  %s" % ("・".join("%.3f" % v for v in sn), en[1], en[1] / CD_ACC[128], "当たり" if hit else "外れ"))
    res[key("X3")] = hit
    vp, vs = proj(128, ("V", "accp"))["max"], stokes(128, ("V", "accp"), 4096)[0]
    rp, rs = pr[128]["max"] / vp, e128 / vs
    hit = same and rp <= 0.02 and rs <= 0.02
    print("X4：N = 128 の 型 C・主の形 ÷ 型 V：射影 %.5f、Stokes の段 %.5f  %s" % (rp, rs, "当たり" if hit else "外れ"))
    res[key("X4")] = hit
    return res


# ----------------------------------------------------------- 測るだけの行（見込みは無い） -----------------------------------------------------------
def measure_coeffs():
    """主の形（K = R = 10）と最小の幅の形（K = R = 5）の係数の、照らし用の数（A が同じ式から作った係数を照らす為）。"""
    for nm, S in (("主の形", chosen("main")), ("最小の幅の形", chosen("narrow"))):
        print("%s：K = %d、R = %d、式の残差 %.1e、未知数の数 %d、解の族の次元 %d" % (nm, S["K"], S["R"], S["residual"], S["shape"][1], S["nullity"]))
        print("  H_v（壁の頂点・1..6）：%s" % "・".join("%.12f" % v for v in S["hv"]))
        for t, A in (("α", S["alpha"]), ("β", S["beta"]), ("γ", S["gamma"])):
            print("  %s：フロベニウスのノルム %.12f、絶対値の最大 %.12f、[0, 0..3] = %s"
                  % (t, float(np.linalg.norm(A)), float(np.abs(A).max()), "・".join("%+.10f" % v for v in A[0, :4])))
        for n in (32, 64):
            O = build(n, S)
            pe = P113.poly_err(n, O)
            print("  N = %d：端の 9 行の k 次式への誤差 ÷ h^{k−1}（D／G）：k = 3：%.1e／%.1e、k = 4：%.1e／%.1e。H_c/h %.4f〜%.4f、H_v/h %.4f〜%.4f"
                  % (n, pe[3][0], pe[3][1], pe[4][0], pe[4][1], O["Hc"].min() * n, O["Hc"].max() * n, O["Hv"].min() * n, O["Hv"].max() * n))


def measure_dump():
    """主の形（K = R = 10・accp）の係数の表を、全桁で `design/checks/482_114_wall_t6_K10R10.json` に書く（A の門の写し・実験の台本の照らし用）。
    添字の単位（h = 1）。`(𝔻 v)_i = (𝔻_ライブラリ v)_i + Σ_r [alpha[i][r] v_r + beta[i][r] (D₁v)_r + gamma[i][r] (D₂v)_r]`、i < K、r ≤ R。"""
    import json
    S = chosen("main")
    out = {"what": "CCD から導いた T6（閉じ方：CCD の組の端の数点で作り替えた端の行）。#518 の 78 節の主の形",
           "units": "添字の単位（h = 1）。D1・D2 は ccd_matrices(N + 1, 1.0, 'extrapolate', 'extrapolate') の 1 階・2 階",
           "K": S["K"], "R": S["R"], "selection": "accp", "n_ref": NREF, "columns_checked": WC,
           "hc": [float(v) for v in S["hc"]], "hv": [float(v) for v in S["hv"]],
           "alpha": [[float(v) for v in r] for r in S["alpha"]], "beta": [[float(v) for v in r] for r in S["beta"]],
           "gamma": [[float(v) for v in r] for r in S["gamma"]], "residual": S["residual"]}
    path = os.path.join(_here, "482_114_wall_t6_K10R10.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    import hashlib
    print("書いた：design/checks/482_114_wall_t6_K10R10.json（SHA-256 %s）。K = %d、R = %d、式の残差 %.1e" % (hashlib.sha256(open(path, "rb").read()).hexdigest(), S["K"], S["R"], S["residual"]))
    # 書いた表から作り直した 𝔻 が、設計の 𝔻 と同じ事（N = 64・128）
    back = json.load(open(path, encoding="utf-8"))
    S2 = dict(S, alpha=np.array(back["alpha"]), beta=np.array(back["beta"]), gamma=np.array(back["gamma"]), hc=np.array(back["hc"]), hv=np.array(back["hv"]))
    for n in (64, 128):
        d = float(np.abs(build(n, S2)["D"] - build(n, S)["D"]).max() / np.abs(build(n, S)["D"]).max())
        print("  表から作り直した 𝔻 と設計の 𝔻 の相対の差（N = %d）：%.1e" % (n, d))


def _gate_checks(n, B, hc, hv, K, R):
    """G の仕様（#145 の 7456753279）の 2・3 と、D の足しの案（端 3 次の条件）を、添字の単位の 𝔻（= B）に当てる。返す：
    (2 の外れ〔端の K 行を除く行の max|B − B_lib| ÷ max|B_lib|〕、3 の残差〔端の K 行が span{e_r, D₁[r,:], D₂[r,:] : r ≤ R} に入るか。左右の大きい方〕、
     張る組の階数、端 3 次の条件の外れ〔行 i < K・列 j ≤ n/2、k = 0..3。長さの k 乗で割った最大〕、重みが全て正か)。"""
    Bl = P113.bbd_lib(n)
    D1, D2 = ccd(n)
    sc = float(np.abs(Bl).max())
    E = B - Bl
    c2 = float(np.abs(E[K:n - K]).max() / sc)
    c3, rank = 0.0, 0
    for side in (0, 1):
        rows = [np.eye(n + 1)[r if side == 0 else n - r] for r in range(R + 1)]
        rows += [D1[r if side == 0 else n - r] for r in range(R + 1)] + [D2[r if side == 0 else n - r] for r in range(R + 1)]
        S_ = np.array(rows).T
        sv = np.linalg.svd(S_, compute_uv=False)
        rank = int((sv > sv[0] * 1e-12).sum())
        for i in range(K):
            e = E[i if side == 0 else n - 1 - i]
            x, *_ = np.linalg.lstsq(S_, e, rcond=1e-12)
            c3 = max(c3, float(np.abs(S_ @ x - e).max() / sc))
    L = float(R + K)
    c5 = 0.0
    for i in range(K):
        for k in range(4):
            c5 = max(c5, abs(P113.row_mom(B, i, k) - (hc[i] if k == 1 else 0.0)) / L ** k)
    for j in range(n // 2 + 1):
        for k in range(4):
            t = -(hv[j] if k == 1 else 0.0) - (1.0 if (k == 0 and j == 0) else 0.0)
            c5 = max(c5, abs(P113.col_mom(B, j, k) - t) / max(L, float(j)) ** k)
    return c2, c3, rank, c5, bool(min(hc.min(), hv.min()) > 0)


def measure_gate():
    """G の門の仕様（作りの照合：2＝内部の行、3＝端の行が CCD の組の端の R + 1 点の張る空間に入る）が、既知の違反の行を止めるかの確かめ。N = 128。
    見込みは無い（測るだけ）。線は G の TOL = 1e-9。"""
    n = 128
    h = 1.0 / n
    cases = []
    for nm, sol, K, R in (("型 C・主の形（K = R = 10）", chosen("main"), 10, 10), ("型 C・最小の幅（K = R = 5）", chosen("narrow"), 5, 5),
                          ("違反：ライブラリの閉じ方のまま（L6。補正なし）", ("V", "lib"), 10, 10),
                          ("違反：順 113 の型 V（頂点の値だけ・幅 51 列）", ("V", "accp"), 10, 10),
                          ("違反：順 111 の (L)（T₄・ライブラリの閉じ方のまま）", ("V", "lib4"), 10, 10)):
        O = build(n, sol)
        cases.append((nm, O["D"] * O["Hc"][:, None], O["Hc"] / h, O["Hv"] / h, K, R))
    cd = SEL.build(n, SEL.select(SEL.C6.hc_block(5), "acc"))               # 壁の文書の CD のコンパクトな対（S-acc）
    cases.append(("違反：CD のコンパクトな壁の対（壁の文書の S-acc）", cd["D"] * cd["Hc"][:, None], cd["Hc"] / h, cd["Hv"] / h, 10, 10))
    rng = np.random.default_rng(7)
    Sr = dict(chosen("main"))
    Sr.update(alpha=0.05 * rng.standard_normal((10, 11)), beta=0.05 * rng.standard_normal((10, 11)), gamma=0.05 * rng.standard_normal((10, 11)),
              hc=np.ones(10), hv=np.ones(NHV))
    O = build(n, Sr)
    cases.append(("違反：乱数の係数の型 C（端 3 次の条件を満たさない）", O["D"] * O["Hc"][:, None], O["Hc"] / h, O["Hv"] / h, 10, 10))
    for nm, B, hc, hv, K, R in cases:
        c2, c3, rank, c5, pos = _gate_checks(n, B, hc, hv, K, R)
        g = c2 <= 1e-9 and c3 <= 1e-9
        print("%s：2 の外れ %.1e、3 の残差 %.1e（張る組の階数 %d）→ G の仕様で %s｜端 3 次の条件の外れ %.1e、重みは正 %s → 足しの案で %s"
              % (nm, c2, c3, rank, "名札される" if g else "止まる", c5, pos, "名札される" if (g and c5 <= 1e-9 and pos) else "止まる"))


def measure_sens():
    """A の問い（#145 7457116095 の 1）：accp の係数が、作り方の細部でどれだけ動くか。主の形（K = R = 10）。基準＝この台本の既定
    （n = 256 の行列、列 j = 0..70、LAM = 1e-3〔二乗和では 1e-6〕、特異値の打ち切りは既定＝ε × max(式の数, 未知数の数) × 最大の特異値）。"""
    global NREF, WC, LAM, RC
    base = design(10, 10, "accp")
    n = NREF
    # 条件の式の行列の特異値（階数の切れ目が、はっきりしているか）
    key = [k for k in _CACHE if k == (10, 10, "accp")][0]
    print("基準：未知数 %d、式 %d、階数 %d、4 次のモーメントの残差 %.6f、式の残差 %.1e" % (base["shape"][1], base["shape"][0], base["rank"], base["obj"], base["residual"]))
    st0 = stokes(64, base, 4096)[0]
    saved = (NREF, WC, LAM, RC)
    for nm, kw in (("LAM = 1e-2", dict(LAM=1e-2)), ("LAM = 1e-4", dict(LAM=1e-4)), ("LAM = 1e-6", dict(LAM=1e-6)),
                   ("特異値の打ち切り 1e-10", dict(RC=1e-10)), ("特異値の打ち切り 1e-8", dict(RC=1e-8)),
                   ("列 j = 0..60", dict(WC=60)), ("列 j = 0..90", dict(WC=90)), ("n = 128 の行列", dict(NREF=128)), ("n = 512 の行列", dict(NREF=512))):
        NREF, WC, LAM, RC = saved
        for k_, v_ in kw.items():
            globals()[k_] = v_
        _CACHE.clear()
        S = design(10, 10, "accp")
        d = [float(np.abs(S[t] - base[t]).max()) for t in ("alpha", "beta", "gamma")]
        dh = float(np.abs(S["hv"] - base["hv"]).max())
        st = stokes(64, S, 4096)[0]
        print("%s：|Δα|・|Δβ|・|Δγ| の最大 %.1e・%.1e・%.1e、|ΔH_v| %.1e、階数 %d、4 次のモーメントの残差 %.6f、式の残差 %.1e、Stokes の段 N = 64 の誤差 %.4e（基準 %.4e）"
              % (nm, d[0], d[1], d[2], dh, S["rank"], S["obj"], S["residual"], st, st0))
    NREF, WC, LAM, RC = saved
    _CACHE.clear()


def measure_lib4w():
    """対照 (L)（順 111：T₄・ライブラリの閉じ方のまま）の重み：H_c = h（一様）、H_v,j = h × Σ_{i=1}^{N−1} T_ij（内部の頂点 j。T の内部の行の、列の和）、
    壁の頂点は H_v,0 = h × (1/2 + Σ_{i=1}^{N−1} T_i0)。T = I − (h²/24) D₂（壁の行は単位の行）。"""
    for n in (64, 128):
        T = P111.T_lib(n)
        hv = np.array([T[1:n, j].sum() + (0.5 if j in (0, n) else 0.0) for j in range(n + 1)])
        O = P113.pair(n, "lib4")
        print("N = %d：H_v/h（壁の頂点・1..7）%s、内部の最小・最大 %.6f・%.6f。この台本の作り（列の 1 次のモーメント）との差 %.1e。H_c/h は 1（差 %.1e）"
              % (n, "・".join("%.10f" % v for v in hv[:8]), hv[1:n].min(), hv[1:n].max(), float(np.abs(hv - O["Hv"] * n).max()), float(np.abs(O["Hc"] * n - 1).max())))


# ----- 滑る壁の Stokes の段の模型（F の #145 の決め：A の本は #469 の W＝滑る壁。x は 1 モード、y に滑る壁：v = 0、壁の応力 τ = 0） -----
def _generic(n, sol):
    """sol：型 C の設計・("V", kind)・("sbp", 名)。返す：Dy（N × (N−1)）、Gy（(N−1) × N）、H_c（N）、H_v（内部の N−1）。"""
    if isinstance(sol, tuple) and sol[0] == "sbp":
        Dy, Gy, Hc, Hv = P111.sbp_ops(n, sol[1])
        return Dy, Gy, Hc, Hv
    O = build(n, sol)
    return O["Dy"], O["Gy"], O["Hc"], O["Hv"][1:n]


def slip_march(n, sol, a, b, amp, steps, pressure):
    """1 つの項 (amp, a, b)（`prototypes/g1/formal.py` の `_fields`：u = A sin(ax) cos(by) e^{−t}、v = −A (a/b) cos(ax) sin(by) e^{−t}、
    p = 0.5 A sin(ax) sin(by) e^{−t}）の、y の向きの 1 モードの模型。滑る壁：壁の頂点の応力 τ_0 = τ_N = 0 → `L_u = Dy Gy`（内部の頂点だけ）、`L_v = Gy Dy`。
    pressure = False：速度の組（u ∝ sin ax、v ∝ cos ax）。右辺は c (U, V) e^{−t}、c = −1 + ν(a² + b²)。返す：数値解 − 厳密解（u・v の成分）。
    pressure = True：製造解の圧力の勾配だけを右辺に置いた、x の位相がずれた組（u ∝ cos ax、v ∝ sin ax）。厳密解は 0。返す：数値解。"""
    from scipy.linalg import lu_factor, lu_solve
    NU_, GAM_, T_ = SEL.NU, SEL.GAM, SEL.T
    h = 1.0 / n
    Dy, Gy, Hc, Hv = _generic(n, sol)
    m = n - 1
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    aa = -a if pressure else a
    Nm = np.zeros((n + m, n + m))
    Nm[:n, :n] = NU_ * (Dy @ Gy - a * a * np.eye(n))
    Nm[n:, n:] = NU_ * (Gy @ Dy - a * a * np.eye(m))
    Gm = np.vstack([-aa * np.eye(n), Gy])
    Dm = np.hstack([aa * np.eye(n), Dy])
    if pressure:
        ue = np.zeros(n + m)
        fs = np.concatenate([0.5 * amp * a * np.sin(b * yc), 0.5 * amp * b * np.cos(b * yv)])
    else:
        ue = np.concatenate([amp * np.cos(b * yc), -amp * (a / b) * np.sin(b * yv)])
        fs = (-1.0 + NU_ * (a * a + b * b)) * ue
    tau = T_ / steps
    S = np.zeros((2 * n + m, 2 * n + m))
    S[:n + m, :n + m] = np.eye(n + m) - GAM_ * tau * Nm
    S[:n + m, n + m:] = GAM_ * tau * Gm
    S[n + m:, :n + m] = Dm
    lu = lu_factor(S)
    M = np.concatenate([Hc, Hv])
    u = ue.copy()
    t, dmax, emax, e_prev = 0.0, 0.0, 0.0, None
    for _ in range(steps):
        s1 = lu_solve(lu, np.concatenate([u + GAM_ * tau * fs * math.exp(-(t + GAM_ * tau)), np.zeros(n)]))[:n + m]
        k1 = (s1 - u) / (GAM_ * tau)
        u = lu_solve(lu, np.concatenate([u + (1 - GAM_) * tau * k1 + GAM_ * tau * fs * math.exp(-(t + tau)), np.zeros(n)]))[:n + m]
        t += tau
        dmax = max(dmax, float(np.abs(Dm @ u).max()))
    err = u - ue * math.exp(-T_)
    Ssym = M[:, None] * Nm
    return err[:n], err[n:], dmax, float(np.abs(Ssym - Ssym.T).max() / np.abs(Ssym).max())


def slip_error(n, sol, name, steps=4096):
    """製造解 M1・M2（`formal.SOLUTIONS`）の、滑る壁の模型の誤差：項ごとに、速度の組と、圧力の勾配の組（x の位相が 90° ずれる）を解き、
    y の各点で二乗和の平方根 → y の最大 → 項の和（上限）。u・v の大きい方。"""
    Kw = 2 * math.pi
    terms = {"M1": [(1.0, Kw, Kw)], "M2": [(1.0, Kw, Kw), (0.5, 2 * Kw, Kw)]}[name]
    eu = ev = 0.0
    dmax = sym = 0.0
    for amp, a, b in terms:
        u1, v1, d1, s1 = slip_march(n, sol, a, b, amp, steps, False)
        u2, v2, d2, s2 = slip_march(n, sol, a, b, amp, steps, True)
        eu += float(np.sqrt(u1 ** 2 + u2 ** 2).max())
        ev += float(np.sqrt(v1 ** 2 + v2 ** 2).max())
        dmax, sym = max(dmax, d1, d2), max(sym, s1, s2)
    return max(eu, ev), dmax, sym


def measure_sliptools():
    """滑る壁の模型の、既知の答えの行（見込みの数を出す前に、別の命令で読む）。
    (a) 次数の既知の答え：壁の文書の陽的な対 sbp21（端 1・内部 2）→ 傾き 2 ± 0.15、sbp42（端 2・内部 4）→ 傾き 3 ± 0.35（射影の模型で 2.00・2.97）。
    (b) 対照 (L)（T₄・ライブラリの閉じ方のまま）→ 傾き 2 ± 0.15（粘着壁の模型で 1.97・1.99）。
    (c) 時間の誤差：N = 64・主の形で、2048 と 4096 ステップの誤差の差 ÷ 4096 の誤差 ≤ 0.01。
    (d) 構造：質量 × 粘性の対称からの外れ ≤ 1e-10、発散 ≤ 1e-9（主の形）。"""
    ok = True
    for nm, sol, lo, hi in (("sbp21", ("sbp", "sbp21"), 1.85, 2.15), ("sbp42", ("sbp", "sbp42"), 2.65, 3.35), ("対照 (L)", ("V", "lib4"), 1.85, 2.15)):
        e = [slip_error(n, sol, "M2")[0] for n in (64, 128)]
        sl = slope(e[0], e[1])
        good = lo <= sl <= hi
        ok = ok and good
        print("(%s) 滑る壁の模型・M2：誤差 %.4e・%.4e（N = 64・128）、傾き %.2f（線 [%.2f, %.2f]）  %s" % (nm, e[0], e[1], sl, lo, hi, "当たり" if good else "外れ"))
    S = chosen("main")
    e1, e2 = slip_error(64, S, "M2", 2048)[0], slip_error(64, S, "M2", 4096)
    good = abs(e1 - e2[0]) / e2[0] <= 0.01 and e2[2] <= 1e-10 and e2[1] <= 1e-9
    ok = ok and good
    print("(時間・構造) 主の形・N = 64・M2：2048 と 4096 ステップの誤差 %.4e・%.4e（差の比 %.1e）、対称からの外れ %.1e、発散 %.1e  %s"
          % (e1, e2[0], abs(e1 - e2[0]) / e2[0], e2[2], e2[1], "当たり" if good else "外れ"))
    print("滑る壁の模型の既知の答えの行：%s" % ("全て当たり" if ok else "外れが在る（見込みの数に使わない）"))


def measure_slip():
    """滑る壁の模型での値（A の本〔#469 の W の組：滑る壁、製造解 M1・M2〕への、D の見込みの数の材料）。主の形・最小の幅の形・対照 (L)。"""
    S, Nn = chosen("main"), chosen("narrow")
    for name in ("M1", "M2"):
        for nm, sol in (("主の形（K = R = 10）", S), ("最小の幅の形（K = R = 5）", Nn), ("対照 (L)", ("V", "lib4"))):
            ns = (32, 64, 128, 256)
            r = [slip_error(n, sol, name) for n in ns]
            e = [x[0] for x in r]
            print("%s・%s：誤差 %s（N = 32・64・128・256）、傾き %s、発散 ≤ %.1e"
                  % (name, nm, "・".join("%.4e" % v for v in e), "・".join("%.3f" % slope(e[i], e[i + 1]) for i in range(3)), max(x[1] for x in r)))


if __name__ == "__main__":
    entry9(tools, main, {"coeffs": measure_coeffs, "dump": measure_dump, "gate": measure_gate, "sens": measure_sens, "lib4w": measure_lib4w,
                         "sliptools": measure_sliptools, "slip": measure_slip}, PRED, TOOLS, __file__)
