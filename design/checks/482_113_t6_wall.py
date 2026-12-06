"""#482 順 113（B 7456418706。行：G1。壁）：`T₆` の壁の端の行の設計（道 W-c：内部 6 次 + 端 3 次 → 全体 4 次の見込み）。#518 の 77 節。
門つき（`_template.entry9`）。
方式の名：**CCD から導いた `T₆`（閉じ方：作り替えた端の行）**。CCD そのものではない。
  壁の向き（y）：頂点 x_j = j h（j = 0..N、壁は 0・N）、セルの中心 c_i = (i + ½) h。固定の差分 Δ（N × (N+1)）、和 M（(M v)_i = v_i + v_{i+1}）。
  **差分の形の `T₆`**：`𝔻 = Δ T₆ = (15/8) Δ − (7h/16) M D₁ + (h²/32) Δ D₂`。D₁・D₂ は、ライブラリの CCD の 1 回の結合の解きの組
      （`ccd_matrices(N + 1, h, extrapolate, extrapolate)` の 1 階・2 階。頂点 N + 1 個）。ライブラリの FCCD の 6 次の面の勾配
      `ccd.py` の `grad_f`：`(15/8)(u_r − u_l)/h − (7/16)(p_l + p_r) + (h/32)(q_r − q_l)` を、頂点の点の値に当てた物。周期では、記号が
      `2i sin(θ/2) × T₆(θ)`、`T₆ = 15/8 − (7/16) κ₁ cot(θ/2) − κ₂/32`（75.2 節。A の周期の本 #566 で M2 の空間 6 次）。
  対：`D = H_c⁻¹ 𝔻`、`G = −H_v⁻¹ 𝔻ᵀ`（H_c・H_v は正の対角）。随伴・厳密な射影は、𝔻 に依らず作りで成り立つ（壁の文書の定理 1）。
型（見込みを当てる配置の型）
  (L6) **ライブラリの閉じ方のまま**：𝔻 = 上の式そのまま。H_c = h（一様）、H_v = 1 次式に厳密になる値（列の 1 次のモーメント）。
  (R6) **端の行を作り替えた形**：壁の側の K 行（列 0..W）に補正 E を足す。条件（端 3 次。添字の単位 h = 1、モーメントは自分の点のまわり）：
      発散（行 i < K、k = 0..3）：`Σ_j 𝔻_ij (j − c_i)^k = H_c,i [k = 1]`。
      勾配（列 j ≤ W、k = 0..3）：`Σ_i 𝔻_ij (c_i − j)^k = −H_v,j [k = 1]`（内部の頂点）。壁の頂点 j = 0 は、粘着壁の応力の条件
          （壁の文書の 6.3・8.1 節）：k = 0 で −1、k = 1 で −H_v,0、k = 2・3 で 0。
      H_c：端の 5 点は、4 次式までの求積の条件で一意（壁の文書の 6.2 節：`Σd ξ^m = 0, −1/24, 0, 7/960, 0`、d = H_c − 1、ξ = i + ½）。
      H_v：端の 7 点（壁の頂点を含む）は未知数。E・H_v について線形。
      選び方 2 つ（壁の文書の 6.3 節と同じ）：S-min（最小ノルムの E）、S-acc（同じ式の解の中で、端の行・列の 4 次のモーメントの二乗和を最小に）。
      K・W は決まりで選ぶ：K = 5（H_c が 1 でない行）。W = ライブラリの形の列の条件の外れが、それより先の全ての列で 1e-12 未満になる最小の列。
      E は、添字の単位で、n = 256 の行列から 1 回だけ解く（h に依らない数の表）。右の壁は鏡像（符号を返す）。
模型：射影（壁の文書の 5 節。`482_111_ccd_wall.project`）。Stokes の段（壁の文書の 6.3 節の模型：`268_g1_compact_selection.march`。x は 1 モード、
      y に粘着壁、ν = 0.05、非定常の製造解、拘束つきの SDIRK2、T = 0.5。**壁の向きの粘性は、対から作る形** `L_u = D G`（壁の頂点を含む G）、
      `L_v = G D`：その台本の `build` を、この台本の対に差し替えて呼ぶ）。

道具の行（`--tools`）
  (T1) 射影の模型の既知の答え：陽的な 4 次の SBP の対（`sbp42`）の最大の誤差が、壁の文書の値（N = 128・256：8.9824e-06・1.1435e-06）に相対 1e-4。
  (T2) 差分の形の `T₆` の既知の答え：(L6) の中央の行の記号 ÷ (2i sin(θ/2)) が、周期の `T₆`（`482_111_ccd_wall.T_symbols`）に 1e-9 以内
       （θ = 2πm/128、m = 1〜60）。中央の行は 6 次式まで正確（1e-9）。
  (T3) H_c の既知の答え：求積の条件から解いた端の 5 点が、壁の文書の 6.2 節の値（1.1578・0.6158・1.3724・0.8182・1.0358）に 6e-5 以内。
  (T4) Stokes の段の模型の既知の答え：壁の文書の 6.3 節の S-acc（CD のコンパクトな対）を、その台本のまま流して、誤差（N = 64・128、
       Δt = T/4096）2.64e-6・1.61e-7 を相対 1 % で再現。
  (T5) この台本の作り（`pair`）の既知の答え：順 111 の (L)（T₄・ライブラリの閉じ方のまま）を `pair(n, "lib4")` で作った射影の模型の誤差が、
       順 111 の記録（N = 128・256：3.086e-04・7.826e-05）に相対 1e-3。
  (S1 感度) 射影の模型が端の次数を見分ける：2 次の対（`sbp21`）の傾きが 2.0 ± 0.1 で、4 次の対（2.97）と 0.5 以上違う。
  (M0) 型ごとの最小の組（印字。見込みの「最小」に写す）：(L6)・(R6) の、行・列の条件の外れ、K・W、式の残差、H_c・H_v、端の k 次式の誤差、
       射影の模型の N = 128・256 の誤差。

見込み：下の PRED。**段 1（このコミット）は、作りの見込み P0（随伴・厳密な射影は 𝔻 に依らない）だけ。M0 を出した後、段 2 で次数の見込みを足して固定する。**

実行の記録
  段 1 の初めの版（f8792aa。`--tools`、数秒）：道具の行 T1〜T4・S1 は全て当たり。M0 で 3 つの事が出た（見込みは、まだ固定していない）。
    (i) ライブラリの形は、行（発散）は全ての行で 3 次式まで正確（外れ 1e-14）。列（勾配）の条件の外れは j = 0..11 で 0.3〜4.5、
        j = 20・30・40・50 で 2.5e-3・3.3e-6・3.0e-9・2.3e-12：1 列あたり約 1/2 でしか減らない。W = 51（決まりで）。
    (ii) (L6)（ライブラリの閉じ方のまま随伴の対に）は、勾配が定数に対して 0 にならず（列の和が 0 でない）、射影の模型の誤差は 1.58（N に依らない）：
        整合しない。順 111 の (L)（T₄：壁の行を単位の行にして T x = x）と違い、対照の行にならない。
    (iii) (R6・S-min)：重みは全て正（H_v 0.3643・1.1579・1.0622・0.8603・1.0443・1.0233・0.9878）、射影の模型 1.0161e-3・7.1598e-5（傾き 3.83）。
        (R6・S-acc、H_v も動かす形)：**H_v に負の成分**（−1.0091・−0.9847）：重みが正でないので、対として成立しない（射影の模型の値 5.5e-5・8.7e-7、
        傾き 6.00 は、読まない）。→ 選び方に「H_v を S-min の値に固定して、E だけで 4 次のモーメントを最小にする」(accp) と、補正の行の数 K = 8 を足し、
        式を (W/2)^k で割って解く（初めの版の式の残差 2.7e-9 は、割らずに解いた丸め）。M0 の格子を N = 128 に（N = 64 は補正の幅 2(W + 1) より小さい）。
  段 1 の 2 つ目の版（2e6a64a。`--tools`）：式を割って解くと、残差は 7e-15。**(R6・acc) の負の重みは、割らずに解いた丸めの産物だった**
    （割った後は、acc の H_v は min・accp と 4 桁まで同じで、全て正）。M0：
    min（K = 5）：H_v（壁・1..6）0.3482・1.2295・0.9476・0.9232・1.0676・0.9844・0.9995、4 次のモーメントの残差 1.312e+04、
        端の 4 次式の誤差（D／G）1.0e+04／1.4、射影の模型 9.9363e-04・6.9932e-05（傾き 3.83）
    accp（K = 5）：同じ H_v、4 次のモーメントの残差 5.668、端の 4 次式の誤差 5.8／1.4、射影の模型 4.0338e-05・7.0140e-07（傾き 5.85）
    min:8・accp:8（K = 8）：4 次のモーメントの残差 1.445e+04・9.457、射影の模型 1.5931e-03・1.1183e-04（3.83）、7.0706e-05・1.2157e-06（5.86）
    → 決まり（重みが正の中で、4 次のモーメントの残差が最小）で、**主の形は accp・K = 5**。K = 8 は良くならない。
    (L6)：N = 128・256 で 1.5752・1.5769（傾き 0.00）。勾配の端の誤差は k = 0 で 58（÷ h^{-1}… 定数の勾配が 0 でない）。
    Stokes の段の最小の組（N = 128）を M0 に足す（見込みは、その後）。
  段 1 の 3 つ目の版（088c6c3。`--tools`）：Stokes の段・N = 128：min 3.0212e-04、accp 2.4901e-05（2048 と 4096 ステップで 5 桁まで同じ）、
    ノルムの比の最大 0.999756、発散 6e-14、質量 × 粘性の対称からの外れ 3e-16、発散 0 の部分空間の固有値 −8.12e+03〜−2.92。
    格子 1 つでは傾きの最小の組にならない（門 `entry9` の「動かした軸」）：N = 192 を足す。対照の行（順 111 の (L)＝T₄・ライブラリの閉じ方のまま）を
    `lib4` として足し、既知の答えの行 T5（順 111 の記録の再現）を足す。
  段 1（723f58e。`--tools`、約 5 秒）：道具の行は全て当たり（T5：3.0862e-04・7.8258e-05）。Stokes の段の最小の組（N = 128・192、4096 ステップ）：
    min 3.0212e-04・7.2329e-05（傾き 3.53）、accp 2.4901e-05・3.8107e-06（4.63）、lib4 1.5755e-04・7.0937e-05（1.97）。
    ノルムの比の最大 0.999756、発散 ≤ 1e-13、対称からの外れ ≤ 3.3e-16、固有値は全て負（3 つとも）。
  段 2（b6752fa。見込み W1〜W6 を固定）→ 読む行（`--read`、後ろで約 3 分）：**見込み 7 本、外れ 0 本**。`--ack … 0`。
    P0 当たり：(L6)・min・acc、N = 128・256：重みは正、発散 ≤ 2.8e-12、冪等 ≤ 1.3e-12、ノルムの比 0.8097〜0.8100
    W1 当たり：(accp) 射影の模型 7.0140e-07・1.2089e-08・2.5698e-10（N = 256・512・1024）、傾き 5.858・5.556。式の残差 3.8e-15
    W2 当たり：(min) 6.9932e-05・4.4990e-06・2.8298e-07、傾き 3.958・3.991
    W3 当たり：accp ÷ min：射影 0.0100・0.0027・0.0009、Stokes 0.0387・0.0187
    W4 当たり：(L6) 1.5772・1.5772（N = 512・1024）
    W5 当たり：(accp) Stokes の段 2.4901e-05・9.7323e-07・3.3773e-08（N = 128・256・512）、傾き 4.677・4.849。ノルムの比の最大 0.99975589、
              発散 ≤ 2.6e-13、時間の誤差 E_t 2.9e-13
    W6 当たり：対照（T₄・ライブラリの閉じ方のまま）1.5755e-04・4.0157e-05・1.0134e-05、傾き 1.972・1.986
    印字だけ：(min) Stokes の段 3.0212e-04・2.5146e-05・1.8063e-06、傾き 3.587・3.799
  測るだけの行 `--measure coeffs`（9a119f3）：主の形（accp・K = 5・W = 51）の照らし用の数。値は #518 の 77.6 節。
    H_v（壁の頂点・1..6）0.348229429871・1.229537075900・0.947623169588・0.923159076568・1.067638212352・0.984358375178・0.999454660542。
    E のフロベニウスのノルム 0.695420006067、|E| の最大 0.424842052034（行 0・列 1）。E の列ごとの最大は j = 30・40・51 で 4.5e-3・2.7e-3・7.5e-3
    （遠い列でも減っていない）。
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


P111 = _load("p111", "482_111_ccd_wall.py")
SEL = _load("sel", "268_g1_compact_selection.py")

TYPES = ["ライブラリの閉じ方のまま", "端の行を作り替えた形", "T₄・ライブラリの閉じ方のまま（順 111 の (L)）"]
KROWS, NREF, WMAX, NHV = 5, 256, 90, 7
HC_DOC = (1.1578, 0.6158, 1.3724, 0.8182, 1.0358)            # 壁の文書の 6.2 節
MOM = (0.0, -1.0 / 24.0, 0.0, 7.0 / 960.0, 0.0)

TOOLS = {
    "T1": {"長さ": "N = 128・256（壁の文書の 5 節と同じ格子）"},
    "T2": {"長さ": "N = 128（中央の行。格子の波数 2πm/128）"},
    "T3": {"長さ": "該当しない：5 × 5 の連立の式"},
    "T4": {"長さ": "N = 64・128、4096 ステップ（壁の文書の 6.3 節と同じ）"},
    "T5": {"長さ": "N = 128・256（順 111 の M0 と同じ格子）"},
    "S1 感度": {"長さ": "N = 128・256"},
    "M0": {"長さ": "N = 128・256（印字だけ）。E は n = 256 の行列から。Stokes の段は N = 128・192、2048・4096 ステップ"},
}

PRED = {
    "P0 随伴と厳密な射影は、𝔻 に依らず作りで成り立つ（(L6)・(R6) の 2 つの選び方とも）": {
        "線": "(L6)・(R6：S-min・S-acc)、N = 128・256：射影の後の発散 ≤ 1e-9、冪等 ≤ 1e-9、`H` のノルムの比 ≤ 1 + 1e-10",
        "見積もり": "壁の文書の定理 1（`D = H_c⁻¹ 𝔻`、`G = −H_v⁻¹ 𝔻ᵀ` は、どの 𝔻・どの正の対角の重みでも随伴）。重みが正である事が前提："
                  "重みが正でなければ、この行は「外れ」（存在しない）",
        "感度": "S1 感度",
        "時刻": "該当しない：定常の射影 1 回",
        "退化": "重みに正でない成分が在れば「外れ」",
        "床": "該当しない：丸めの量を読む行（線 1e-9 は、N = 256 の解きの丸め 1e-12 の 1000 倍）",
        "型": ["ライブラリの閉じ方のまま", "端の行を作り替えた形"],
        "軸": {"格子": [128, 256]},
        "最小": {"ライブラリの閉じ方のまま": "該当しない：見積もりではなく、証明済みの定理（壁の文書の定理 1）の値。この読む行そのものが最小の組",
                 "端の行を作り替えた形": "該当しない：同じ（定理 1 は T の中身に依らない）。重みの正は、M0 で先に値を出す"},
    },
    # ---- 段 2（道具の行 M0〔版 723f58e〕の後に足して固定。P0 は変えていない。N ≥ 512 の値・Stokes の N ≥ 256 の値は、まだ見ていない）
    "W1 (R6・accp) 射影の模型で、全体 4 次以上": {
        "線": "(R6：accp・K = 5)、射影の模型：傾き 256 → 512、512 → 1024 が共に [3.6, 6.5]。重みは全て正、式の残差 ≤ 1e-10",
        "見積もり": "端 3 次（発散・勾配とも 3 次式まで正確）＋ 内部 6 次 → 全体は「端の次数 + 1」＝ 4（壁の文書の 5 節）。補正の行は幅 W = 51 で、"
                  "W h が小さくない格子では、端の 5 次・6 次のモーメントの項が先に見える（M0：128 → 256 で 5.85）：傾きは 4 へ上から近づく",
        "感度": "S1 感度",
        "時刻": "該当しない：定常の射影 1 回",
        "退化": "重みに正でない成分が在れば「外れ」",
        "床": 1000,
        "型": ["端の行を作り替えた形"],
        "軸": {"格子": [256, 512, 1024]},
        "最小": {"端の行を作り替えた形": {"組": "この台本の M0：accp、N = 128・256 の最大の誤差 4.0338e-05・7.0140e-07（傾き 5.85）", "値": 5.85, "式": 4.0,
                                        "軸の値": {"格子": [128, 256]}}},
    },
    "W2 (R6・min) 射影の模型で、傾き 4（端の 4 次の項が先頭）": {
        "線": "(R6：min・K = 5)、射影の模型：傾き 256 → 512、512 → 1024 が共に [3.6, 4.4]",
        "見積もり": "最小ノルムの解は、端の 4 次のモーメントが大きい（M0：1.3e4）：h⁴ の項が、読む格子で先頭。M0：128 → 256 で 3.83",
        "感度": "S1 感度",
        "時刻": "該当しない：定常の射影 1 回",
        "退化": "該当しない",
        "床": 1000,
        "型": ["端の行を作り替えた形"],
        "軸": {"格子": [256, 512, 1024]},
        "最小": {"端の行を作り替えた形": {"組": "この台本の M0：min、N = 128・256 の最大の誤差 9.9363e-04・6.9932e-05（傾き 3.83）", "値": 3.83, "式": 4.0,
                                        "軸の値": {"格子": [128, 256]}}},
    },
    "W3 選び方 accp の誤差は、min の 1/10 以下": {
        "線": "射影の模型（N = 256・512・1024）と Stokes の段（N = 256・512）の 5 つの組の全てで、accp の最大の誤差 ÷ min の最大の誤差 ≤ 0.1",
        "見積もり": "端の 4 次のモーメントの残差が 1.3e4 → 5.7（発散の側の端の 4 次式の誤差 1.0e4 → 5.8）。M0 の比：射影 0.041（128）・0.010（256）、"
                  "Stokes 0.082（128）・0.053（192）：格子と共に下がる",
        "感度": "S1 感度",
        "時刻": "Stokes の段は t = T = 0.5、4096 ステップ（Δt = T/4096 で厳密）",
        "退化": "該当しない",
        "床": 1000,
        "型": ["端の行を作り替えた形"],
        "軸": {"格子": [256, 512, 1024], "模型": ["射影", "Stokes"]},
        "最小": {"端の行を作り替えた形": {"組": "この台本の M0：射影 N = 128・256 の比 0.041・0.010、Stokes N = 128・192 の比 0.082・0.053", "値": 0.082, "式": 0.1,
                                        "軸の値": {"格子": [128, 192, 256], "模型": ["射影", "Stokes"]}}},
    },
    "W4 (L6) T₆ をライブラリの閉じ方のまま随伴の対に入れると、整合しない（誤差は格子で減らない）": {
        "線": "(L6)、射影の模型：N = 512・1024 の最大の誤差が共に [1.0, 2.2]",
        "見積もり": "列の和（定数の勾配）が、壁の近くの頂点で 0 でない（M0：列の条件の外れ 0.3〜4.5）：勾配の誤差が O(1/h)。M0：N = 128・256 で 1.5752・1.5769",
        "感度": "S1 感度",
        "時刻": "該当しない：定常の射影 1 回",
        "退化": "該当しない",
        "床": 1000,
        "型": ["ライブラリの閉じ方のまま"],
        "軸": {"格子": [512, 1024]},
        "最小": {"ライブラリの閉じ方のまま": {"組": "この台本の M0：(L6)、N = 128・256 の最大の誤差 1.5752・1.5769", "値": 1.5769, "式": 1.58,
                                          "軸の値": {"格子": [128, 256]}}},
    },
    "W5 (R6・accp) Stokes の段（粘着壁・対から作る粘性）で、空間 4 次以上、質量のノルムは増えない": {
        "線": "(R6：accp)、Stokes の段、4096 ステップ：傾き 128 → 256、256 → 512 が共に [3.6, 6.5]。全ての本で、ステップごとの質量のノルムの比 ≤ 1 + 1e-10、"
              "発散 ≤ 1e-9。前提：時間の誤差 E_t =（N = 256 の 2048 と 4096 ステップの誤差の差）÷ 3 が、N = 512 の誤差の 0.05 倍以下（外れたら、256 → 512 は読まない）",
        "見積もり": "射影の模型の傾き（W1）が、Stokes の段でも出る（壁の文書の 6.3 節：CD のコンパクトな対で、射影 4.00・Stokes 4.04）。"
                  "粘性は対から作る形（`L_u = D G`、`L_v = G D`）：質量の内積で対称・負（M0：外れ 3e-16、固有値 −8.1e3〜−2.9）→ A 安定な段でノルムは増えない。"
                  "M0：128 → 192 の傾き 4.63",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5、4096 ステップ（Δt = T/4096 で厳密）。M0：N = 128 で 2048 と 4096 の誤差は 5 桁まで同じ",
        "退化": "前提が外れた対は読まない",
        "床": 1000,
        "型": ["端の行を作り替えた形"],
        "軸": {"格子": [128, 256, 512]},
        "最小": {"端の行を作り替えた形": {"組": "この台本の M0：accp、Stokes の段、N = 128・192 の最大の誤差 2.4901e-05・3.8107e-06（傾き 4.63）、ノルムの比 0.999756", "値": 4.63, "式": 4.0,
                                        "軸の値": {"格子": [128, 192]}}},
    },
    "W6 対照（T₄・ライブラリの閉じ方のまま）は、Stokes の段で 2 次": {
        "線": "順 111 の (L)、Stokes の段、4096 ステップ：傾き 128 → 256、256 → 512 が共に [1.7, 2.3]。質量のノルムの比 ≤ 1 + 1e-10",
        "見積もり": "端 1 次 → 全体 2 次（75.3 節：射影の模型で 1.99）。M0：Stokes の段の 128 → 192 の傾き 1.97",
        "感度": "S1 感度",
        "時刻": "t = T = 0.5、4096 ステップ",
        "退化": "該当しない",
        "床": 1000,
        "型": ["T₄・ライブラリの閉じ方のまま（順 111 の (L)）"],
        "軸": {"格子": [128, 256, 512]},
        "最小": {"T₄・ライブラリの閉じ方のまま（順 111 の (L)）": {"組": "この台本の M0：lib4、Stokes の段、N = 128・192 の最大の誤差 1.5755e-04・7.0937e-05（傾き 1.97）", "値": 1.97, "式": 2.0,
                                                           "軸の値": {"格子": [128, 192]}}},
    },
}


# ----------------------------------------------------------- 差分の形の T₆ と、端の行 -----------------------------------------------------------
def bbd_lib(n):
    """添字の単位（h = 1）の 𝔻 = (15/8) Δ − (7/16) M D₁ + (1/32) Δ D₂。N × (N + 1)。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    D1, D2 = ccd_matrices(n + 1, 1.0, "extrapolate", "extrapolate")[:2]
    D1 = np.asarray(D1.todense() if hasattr(D1, "todense") else D1)
    D2 = np.asarray(D2.todense() if hasattr(D2, "todense") else D2)
    Dl = P111.delta(n)
    return (15.0 / 8.0) * Dl - (7.0 / 16.0) * (np.abs(Dl) @ D1) + (1.0 / 32.0) * (Dl @ D2)


def row_mom(B, i, k):
    j = np.arange(B.shape[1])
    return float(B[i, :] @ (j - (i + 0.5)) ** k)


def col_mom(B, j, k):
    c = np.arange(B.shape[0]) + 0.5
    return float(B[:, j] @ (c - j) ** k)


def hc_ends():
    xi = np.arange(5) + 0.5
    V = np.array([xi ** m for m in range(5)])
    return 1.0 + np.linalg.solve(V, np.array(MOM))


def lib_defects(B, upto):
    """ライブラリの形の、条件の外れ（H_c = H_v = 1 として）。行 i・列 j ごとの、k = 0..3 の最大。"""
    rd = np.array([max(abs(row_mom(B, i, k) - (1.0 if k == 1 else 0.0)) for k in range(4)) for i in range(upto)])
    cd = np.array([max(abs(col_mom(B, j, k) + (1.0 if k == 1 else 0.0) + (1.0 if (k == 0 and j == 0) else 0.0)) for k in range(4))
                   for j in range(upto)])
    return rd, cd


def choose_w(cd):
    for w in range(8, WMAX):
        if cd[w + 1:].max() < 1e-12:
            return w
    return None


_CACHE = {}


def design(kind):
    """(R6) の E（K × (W+1)）と H_c（5 点）・H_v（7 点。壁の頂点が先頭）。添字の単位、n = NREF の行列から。
    kind："min"（最小ノルム）・"acc"（H_v も動かして 4 次のモーメントを最小に）・"accp"（H_v を "min" の値に固定して、E だけで 4 次のモーメントを最小に）。
    "名:K" で、補正する行の数 K を替える（既定 5。K > 5 の行の H_c は 1）。式は、k 次のモーメントの行を (W/2)^k で割って解く（条件数の為）。"""
    if kind in _CACHE:
        return _CACHE[kind]
    name, _, kk = kind.partition(":")
    K = int(kk) if kk else KROWS
    B = bbd_lib(NREF)
    rd, cd = lib_defects(B, NREF // 2)
    W = choose_w(cd)
    hc = np.ones(K)
    hc[:5] = hc_ends()
    nE = K * (W + 1)
    nun = nE + NHV
    col = lambda i, j: i * (W + 1) + j                                     # noqa: E731
    A, b, Ao, bo = [], [], [], []
    sc = lambda k: (W / 2.0) ** (-k)                                       # noqa: E731
    for i in range(K):
        for k in range(5):
            r = np.zeros(nun)
            for j in range(W + 1):
                r[col(i, j)] = (j - (i + 0.5)) ** k
            tgt = (hc[i] if k == 1 else 0.0) - row_mom(B, i, k)
            (A if k < 4 else Ao).append(r * sc(k))
            (b if k < 4 else bo).append(tgt * sc(k))
    for j in range(W + 1):
        for k in range(5):
            r = np.zeros(nun)
            for i in range(K):
                r[col(i, j)] = ((i + 0.5) - j) ** k
            tgt = -col_mom(B, j, k) - (1.0 if (k == 0 and j == 0) else 0.0)
            if k == 1:
                if j < NHV:
                    r[nE + j] = 1.0
                else:
                    tgt -= 1.0
            (A if k < 4 else Ao).append(r * sc(k))
            (b if k < 4 else bo).append(tgt * sc(k))
    if name == "accp":                                                    # H_v を "min" の値に固定（式として足す）
        hv_fix = design("min" + (":%d" % K if kk else ""))["hv"]
        for j in range(NHV):
            r = np.zeros(nun)
            r[nE + j] = 1.0
            A.append(r); b.append(float(hv_fix[j]))
    A, b, Ao, bo = np.array(A), np.array(b), np.array(Ao), np.array(bo)
    x0 = np.zeros(nun)
    x0[nE:] = 1.0                                                          # E = 0、H_v = 1 からの最小ノルム
    dx, *_ = np.linalg.lstsq(A, b - A @ x0, rcond=None)
    xp = x0 + dx
    if name in ("acc", "accp"):
        Z = null_space(A)
        Aq = np.vstack([Ao @ Z, 1e-3 * Z])
        bq = np.concatenate([bo - Ao @ xp, 1e-3 * (x0 - xp)])
        z, *_ = np.linalg.lstsq(Aq, bq, rcond=None)
        xp = xp + Z @ z
    out = {"E": xp[:nE].reshape(K, W + 1), "hc": hc, "hv": xp[nE:], "W": W, "K": K,
           "residual": float(np.abs(A @ xp - b).max()), "obj": float(np.linalg.norm(Ao @ xp - bo)),
           "rank": int(np.linalg.matrix_rank(A)), "shape": A.shape, "rd": rd, "cd": cd}
    _CACHE[kind] = out
    return out


def pair(n, kind):
    """kind："lib"（L6）・"min"・"acc"（R6）。返す：Dfull（N × (N+1)、1/h つき）、Gfull（(N+1) × N、壁の頂点の行を含む）、H_c、H_v（N + 1 個）。"""
    h = 1.0 / n
    B = P111.delta(n) @ P111.T_lib(n) if kind == "lib4" else bbd_lib(n)   # lib4：順 111 の (L)（T₄・ライブラリの閉じ方のまま。対照の行 W-a）
    hc, hv = np.ones(n), np.ones(n + 1)
    if kind in ("lib", "lib4"):
        for j in range(n + 1):
            hv[j] = -col_mom(B, j, 1) if j <= n // 2 else hv[n - j]
    else:
        S = design(kind)
        K, W = S["K"], S["W"]
        assert n >= 2 * (W + 1), "格子が、補正の列の幅の 2 倍より小さい"
        for i in range(K):
            B[i, :W + 1] += S["E"][i]
            B[n - 1 - i, n - W:][::-1] -= S["E"][i]
            hc[i] = hc[n - 1 - i] = S["hc"][i]
        for j in range(NHV):
            hv[j] = hv[n - j] = S["hv"][j]
    Dfull = B / (hc[:, None] * h)
    Hc, Hv = hc * h, hv * h
    Gfull = -(Dfull.T * Hc) / Hv[:, None]
    return {"D": Dfull, "G": Gfull, "Hc": Hc, "Hv": Hv, "Dy": Dfull[:, 1:n], "Gy": Gfull[1:n, :],
            "Lu": Dfull @ Gfull, "Lv": (Gfull @ Dfull)[1:n, 1:n], "pos": bool(hc.min() > 0 and hv.min() > 0)}


def poly_err(n, O, kmax=4, rows=9):
    """両端の rows 行の、k 次式への誤差（D：頂点 → 中心、G：中心 → 内部の頂点）÷ h^{k−1}。左右の大きい方。"""
    h = 1.0 / n
    xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    out = {}
    for k in range(kmax + 1):
        ed = np.abs(O["D"] @ xv ** k - (k * xc ** (k - 1) if k else 0 * xc))
        eg = np.abs(O["Gy"] @ xc ** k - (k * xv[1:n] ** (k - 1) if k else 0 * xv[1:n]))
        sc = h ** max(k - 1, 0)
        out[k] = (float(max(ed[:rows].max(), ed[-rows:].max()) / sc), float(max(eg[:rows].max(), eg[-rows:].max()) / sc))
    return out


def proj(n, kind):
    O = pair(n, kind)
    r = P111.project(n, O["Dy"], O["Gy"], O["Hc"], O["Hv"][1:n])
    r["pos"] = O["pos"]
    return r


def stokes(n, kind, steps):
    """壁の文書の 6.3 節の模型を、この台本の対で。返す：最大の誤差、ステップごとの質量のノルムの比の最大、発散。"""
    saved = SEL.build
    try:
        SEL.build = lambda nn, sol: pair(nn, sol)
        u, ue, emax, dmax = SEL.march(n, kind, steps)
    finally:
        SEL.build = saved
    return float(np.abs(u - ue).max()), emax, dmax


def stokes_structure(n, kind):
    """質量 × 粘性の作用素の対称からの外れ、発散 0 の部分空間の固有値の最大・最小（壁の文書の 6.3 節の K2 と同じ関数）。"""
    saved = SEL.build
    try:
        SEL.build = lambda nn, sol: pair(nn, sol)
        return SEL.structure(n, kind)
    finally:
        SEL.build = saved


def slope(e1, e2):
    return math.log(e1 / e2) / math.log(2.0)


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    e = {n: P111.project(n, *P111.sbp_ops(n, "sbp42"))["max"] for n in (128, 256)}
    ok["T1"] = abs(e[128] / 8.9824e-06 - 1) <= 1e-4 and abs(e[256] / 1.1435e-06 - 1) <= 1e-4
    print("(T1) 陽的な 4 次の対：%.4e・%.4e（壁の文書 8.9824e-06・1.1435e-06）、傾き %.2f  %s" % (e[128], e[256], slope(e[128], e[256]), "当たり" if ok["T1"] else "外れ"))
    n = 128
    B = bbd_lib(n)
    i = n // 2
    ms = np.arange(1, 61)
    th, ex, t4, t6 = P111.T_symbols(ms)
    j = np.arange(n + 1)
    sym = np.array([(B[i, :] @ np.exp(1j * t * (j - (i + 0.5)))) / (2j * math.sin(t / 2)) for t in th])
    d_sym = float(np.abs(sym - t6).max())
    d_pol = max(abs(row_mom(B, i, k) - (1.0 if k == 1 else 0.0)) / max(1.0, 3.0 ** k) for k in range(7))
    ok["T2"] = d_sym <= 1e-9 and d_pol <= 1e-9
    print("(T2) 中央の行：記号 ÷ (2i sin(θ/2)) と周期の T₆ の差の最大 %.1e、6 次式までのモーメントの外れ %.1e（7 次：%.3e）  %s"
          % (d_sym, d_pol, row_mom(B, i, 7), "当たり" if ok["T2"] else "外れ"))
    hc = hc_ends()
    ok["T3"] = float(np.abs(hc - np.array(HC_DOC)).max()) <= 6e-5
    print("(T3) H_c の端の 5 点：%s（壁の文書 %s）  %s" % ("・".join("%.4f" % v for v in hc), "・".join("%.4f" % v for v in HC_DOC), "当たり" if ok["T3"] else "外れ"))
    es = _stokes_cd()
    ok["T4"] = es is not None and abs(es[0] / 2.64e-6 - 1) <= 0.01 and abs(es[1] / 1.61e-7 - 1) <= 0.01
    print("(T4) Stokes の段の模型・壁の文書の S-acc（CD）：誤差 %s（壁の文書 2.64e-6・1.61e-7）  %s"
          % ("・".join("%.3e" % v for v in es) if es else "流せない", "当たり" if ok["T4"] else "外れ"))
    e4 = {n: proj(n, "lib4")["max"] for n in (128, 256)}
    ok["T5"] = abs(e4[128] / 3.086e-04 - 1) <= 1e-3 and abs(e4[256] / 7.826e-05 - 1) <= 1e-3
    print("(T5) 順 111 の (L)（T₄・ライブラリの閉じ方のまま）を、この台本の作りで：%.4e・%.4e（順 111 の記録 3.086e-04・7.826e-05）  %s"
          % (e4[128], e4[256], "当たり" if ok["T5"] else "外れ"))
    e2 = {n: P111.project(n, *P111.sbp_ops(n, "sbp21"))["max"] for n in (128, 256)}
    s21, s42 = slope(e2[128], e2[256]), slope(e[128], e[256])
    ok["S1 感度"] = abs(s21 - 2.0) <= 0.1 and s42 - s21 >= 0.5
    print("(S1 感度) 2 次の対 %.2f、4 次の対 %.2f  %s" % (s21, s42, "当たり" if ok["S1 感度"] else "外れ"))
    m0()
    ok["M0"] = True
    return ok


def _stokes_cd():
    """壁の文書の 6.3 節の S-acc を、その台本の関数のまま（`main` 216〜228 行と同じ呼び方：`C6.hc_block(5)`、`select(hc, "acc")`、`march(n, sol, 4096)`）。"""
    try:
        sol = SEL.select(SEL.C6.hc_block(5), "acc")
        out = []
        for n in (64, 128):
            u, ue, emax, dmax = SEL.march(n, sol, 4096)
            out.append(float(np.abs(u - ue).max()))
        return out
    except Exception as ex:                                               # 道具の行は「流せない」を外れとして出す
        print("    (T4) 例外：%r" % (ex,))
        return None


def m0():
    KINDS = ("min", "acc", "accp", "min:8", "accp:8")
    S = {k: design(k) for k in KINDS}
    d = S["min"]
    print("(M0) ライブラリの形の条件の外れ（k = 0..3 の最大。H_c = H_v = 1 として）：行 i = 0..9：%s" % "・".join("%.1e" % v for v in d["rd"][:10]))
    print("     列 j = 0..11：%s、j = 20・30・40・50・60：%s" % ("・".join("%.1e" % v for v in d["cd"][:12]), "・".join("%.1e" % d["cd"][j] for j in (20, 30, 40, 50, 60))))
    print("     K = %d、W = %d（決まりで）。式 %d × 未知数 %d、階数 %d" % (d["K"], d["W"], d["shape"][0], d["shape"][1], d["rank"]))
    for k in KINDS:
        s = S[k]
        print("(M0) (R6・%s) 式の残差（割った後）%.1e、4 次のモーメントの残差のノルム（× (W/2)⁴）%.3e、|E| の最大 %.3f、H_v（壁・1..6）%s"
              % (k, s["residual"], s["obj"] * (s["W"] / 2.0) ** 4, float(np.abs(s["E"]).max()), "・".join("%.4f" % v for v in s["hv"])))
    for kind, name in (("lib", "L6"),) + tuple((k, "R6・" + k) for k in KINDS):
        O = pair(128, kind)
        pe = poly_err(128, O)
        r = {n: proj(n, kind) for n in (128, 256)}
        print("(M0) (%s) N = 128 の端の k 次式の誤差 ÷ h^{k−1}（D／G）：%s。重み：H_c/h %.4f〜%.4f、H_v/h %.4f〜%.4f（正：%s）"
              % (name, "、".join("k = %d：%.1e／%.1e" % (k, pe[k][0], pe[k][1]) for k in (0, 1, 2, 3, 4)),
                 O["Hc"].min() * 128, O["Hc"].max() * 128, O["Hv"].min() * 128, O["Hv"].max() * 128, O["pos"]))
        print("     射影の模型：最大の誤差 N = 128・256：%.4e・%.4e（傾き %.2f）、発散 %.1e、冪等 %.1e、ノルムの比 %.4f"
              % (r[128]["max"], r[256]["max"], slope(r[128]["max"], r[256]["max"]), r[256]["div"], r[256]["idem"], r[256]["norm_ratio"]))
    for kind in ("min", "accp", "lib4"):                                  # Stokes の段の最小の組（N = 128・192。補正の幅より大きい最小の格子 2 つ）
        e1, em1, dv1 = stokes(128, kind, 2048)
        e2, em2, dv2 = stokes(128, kind, 4096)
        e3, em3, dv3 = stokes(192, kind, 4096)
        sym, evmax, evmin = stokes_structure(128, kind)
        print("(M0) (%s) Stokes の段：最大の誤差 N = 128 %.4e（2048 ステップ）・%.4e（4096）、N = 192 %.4e（4096）：傾き %.2f。ノルムの比の最大 %.6f、発散 %.1e。"
              "質量 × 粘性の対称からの外れ %.1e、発散 0 の部分空間の固有値 %.3g〜%.3g"
              % (kind, e1, e2, e3, math.log(e2 / e3) / math.log(1.5), max(em1, em2, em3), max(dv1, dv2, dv3), sym, evmin, evmax))


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def main():
    res = {}
    hit = True
    for kind in ("lib", "min", "acc"):
        for n in (128, 256):
            r = proj(n, kind)
            good = r["pos"] and r["div"] <= 1e-9 and r["idem"] <= 1e-9 and r["norm_ratio"] <= 1 + 1e-10
            hit = hit and good
            print("P0：%s・N = %d：重みは正 %s、発散 %.1e、冪等 %.1e、ノルムの比 %.6f" % (kind, n, r["pos"], r["div"], r["idem"], r["norm_ratio"]))
    print("P0  %s" % ("当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("P0")][0]] = hit
    key = lambda p: [k for k in PRED if k.startswith(p)][0]                # noqa: E731
    ns = (256, 512, 1024)
    pr = {(kind, n): proj(n, kind) for kind in ("accp", "min") for n in ns}
    for kind, name, lo, hi in (("accp", "W1", 3.6, 6.5), ("min", "W2", 3.6, 4.4)):
        e = [pr[(kind, n)]["max"] for n in ns]
        sl = [slope(e[0], e[1]), slope(e[1], e[2])]
        S = design(kind)
        hit = all(lo <= v <= hi for v in sl) and all(pr[(kind, n)]["pos"] for n in ns) and S["residual"] <= 1e-10
        print("%s：(%s) 射影の模型の最大の誤差 %s、傾き %.3f・%.3f、重みは正 %s、式の残差 %.1e  %s"
              % (name, kind, "・".join("%.4e" % v for v in e), sl[0], sl[1], pr[(kind, 256)]["pos"], S["residual"], "当たり" if hit else "外れ"))
        res[key(name)] = hit
    st = {}
    for kind in ("accp", "min", "lib4"):
        for n in (128, 256, 512):
            st[(kind, n)] = stokes(n, kind, 4096)
            print("    Stokes の段 (%s) N = %d：最大の誤差 %.4e、ノルムの比の最大 %.8f、発散 %.1e" % ((kind, n) + st[(kind, n)]))
    ratios = [pr[("accp", n)]["max"] / pr[("min", n)]["max"] for n in ns] + [st[("accp", n)][0] / st[("min", n)][0] for n in (256, 512)]
    hit = all(v <= 0.1 for v in ratios)
    print("W3：accp ÷ min：射影（256・512・1024）%s、Stokes（256・512）%s  %s"
          % ("・".join("%.4f" % v for v in ratios[:3]), "・".join("%.4f" % v for v in ratios[3:]), "当たり" if hit else "外れ"))
    res[key("W3")] = hit
    el = [proj(n, "lib")["max"] for n in (512, 1024)]
    hit = all(1.0 <= v <= 2.2 for v in el)
    print("W4：(L6) 射影の模型の最大の誤差 N = 512・1024：%.4f・%.4f  %s" % (el[0], el[1], "当たり" if hit else "外れ"))
    res[key("W4")] = hit
    e_half = stokes(256, "accp", 2048)[0]
    et = abs(e_half - st[("accp", 256)][0]) / 3.0
    prem = et <= 0.05 * st[("accp", 512)][0]
    e = [st[("accp", n)][0] for n in (128, 256, 512)]
    sl = [slope(e[0], e[1]), slope(e[1], e[2])]
    safe = all(st[("accp", n)][1] <= 1 + 1e-10 and st[("accp", n)][2] <= 1e-9 for n in (128, 256, 512))
    hit = prem and safe and all(3.6 <= v <= 6.5 for v in sl)
    print("W5：(R6・accp) Stokes の段：傾き %.3f・%.3f、時間の誤差 E_t %.2e（N = 512 の誤差の %.3f 倍。前提 %s）、ノルム・発散の線 %s  %s"
          % (sl[0], sl[1], et, et / st[("accp", 512)][0], "成立" if prem else "不成立", "内" if safe else "外",
             ("当たり" if hit else "外れ") if prem else ("読めない（256 → 512。前提）" if safe and 3.6 <= sl[0] <= 6.5 else "外れ")))
    res[key("W5")] = hit
    e = [st[("lib4", n)][0] for n in (128, 256, 512)]
    sl = [slope(e[0], e[1]), slope(e[1], e[2])]
    hit = all(1.7 <= v <= 2.3 for v in sl) and all(st[("lib4", n)][1] <= 1 + 1e-10 for n in (128, 256, 512))
    print("W6：対照（T₄・ライブラリの閉じ方のまま）Stokes の段：傾き %.3f・%.3f  %s" % (sl[0], sl[1], "当たり" if hit else "外れ"))
    res[key("W6")] = hit
    e = [st[("min", n)][0] for n in (128, 256, 512)]
    print("    （印字だけ）(R6・min) Stokes の段の傾き %.3f・%.3f" % (slope(e[0], e[1]), slope(e[1], e[2])))
    return res


# ----------------------------------------------------------- 測るだけの行（見込みは無い） -----------------------------------------------------------
def measure_coeffs():
    """主の形（accp・K = 5）の係数の、照らし用の数（A が同じ式から作った係数を照らす為）。"""
    S = design("accp")
    E = S["E"]
    print("K = %d、W = %d、E の形 %s。式の残差 %.1e" % (S["K"], S["W"], E.shape, S["residual"]))
    print("H_c（端の 5 点）：%s" % "・".join("%.12f" % v for v in S["hc"]))
    print("H_v（壁の頂点・1..6）：%s" % "・".join("%.12f" % v for v in S["hv"]))
    print("E のフロベニウスのノルム %.12f、|E| の最大 %.12f（行 %d・列 %d）、行ごとの和 %s"
          % (float(np.linalg.norm(E)), float(np.abs(E).max()), *np.unravel_index(np.abs(E).argmax(), E.shape), "・".join("%.3e" % v for v in E.sum(axis=1))))
    for i in range(S["K"]):
        print("E[%d, 0..7] = %s" % (i, "・".join("%+.10f" % v for v in E[i, :8])))
    print("E の列ごとの最大（j = 10・20・30・40・51）：%s" % "・".join("%.2e" % float(np.abs(E[:, j]).max()) for j in (10, 20, 30, 40, S["W"])))
    for n in (128, 256):
        O = pair(n, "accp")
        print("N = %d：𝔻（1/h つき）の端の 9 行の、k 次式への誤差 ÷ h^{k−1}（D／G）：%s" % (n, "、".join("k = %d：%.1e／%.1e" % (k, *poly_err(n, O)[k]) for k in (3, 4))))


if __name__ == "__main__":
    entry9(tools, main, {"coeffs": measure_coeffs}, PRED, TOOLS, __file__)
