"""#482 順 129（B 7466417291、#145 の B 7466416969 の「D の順 129」。行：G2。1 項目）：小区間の圧力の解きの費用と、局所で足りるか。#518 の 93 節。門つき（`_template.entry10`）。
**模型まで。新しい方式の採用の提案ではない。凍結した形には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物（`482_125_source.py` の `BandF`）：**CCD ではない**。
模型：90・91 節と同じ、拘束つきの帯の並進（Y7 の型・N = 32・a = 0・提供側の値・波数 4）。縁の近くの擾乱 L。
読む物（B の 3 点）
  (1) 同じ精度での費用：誤差 ＝ 帯が 1 セル進んだ時刻の解 − 参照の解（質量のノルム、÷ 始めのノルム）。参照 ＝ 形 P の、細かい刻み（C = 1/2048）の解。
      費用の数え方（1 セル進む間）：**圧力の解き**＝ 形 P：1 ステップに 2 回（拘束つきの段の解き + 終わりの射影）→ `2/C`。形 Pπ(q)：1 ステップに `2q` 回 → `2q/C`
      （入る値の自己無撞着の解きは数えていない：形 Pπ に有利な数え方）。輸送の段：どちらも `1/C`（形 Pπ は、局所の閉じた解の評価が q 回）。
      **同じ圧力の解きの回数での比べ**：形 Pπ(q)・刻み C と、形 P・刻み C/q（どちらも `2q/C` 回）。
      基準（P1c × K-A：`482_74_p1c_specific_term.py` の `Mode(…, carry="KA").build().Lc`）：1 ステップに圧力の解き 2 回（予測の段の射影 P₀・終わりの射影 P₂）。運ぶ値が違うので、
      時間について連続な極限が形 P とは違う：誤差は、自分の細かい刻み（C = 1/128）の解との差で読む（測るだけの行）。
  (2) 局所で足りるか：形 Pπ の「小区間ごとの圧力と拘束」を、界面の近くの帯 B（縁のセルから ±w 個のセル）だけに限る形 Ploc(q, w)。
      帯の外の圧力は、ステップに 1 つ（力 `f̄ = D_外ᵀ p̄`、ステップの間 一定）。拘束：小区間ごとに `D_B v_j = 0`（帯のセルの発散）、ステップ全体で `D_外 ⟨u⟩ = 0`。
      小区間の終わりの射影は、`Z_B = {D_B u = 0}` へ（質量の内積。帯のセルの圧力だけの小さい系）。ステップの終わりに、全体の射影（`D u₁ = 0`）。
      全体の圧力の解きは、1 ステップに 2 回のまま（ステップに 1 つの p̄ の解き〔帯の小さい系と結ばれている〕 + 終わりの射影）。帯の小さい系は `2q` 回。
      w を「全てのセル」にすると形 Pπ(q)、帯を空にすると形 P に一致する（道具の行 K1・K2）。
      補題 129-1（93.2 節）：形 Ploc(q, w) の 1 ステップは、質量のノルムを増やさない（圧力の仕事：帯の分は小区間ごとに 0〔`v_j ∈ Z_B`、帯の力 `⊥ Z_B`〕、外の分はステップの和で `−p̄ᵀ D_外⟨u⟩ = 0`）。
  (3) 要る小区間の数の、密度比への依り方（1e4・1e5・1e6）：形 Pπ(q)（全体）で、比 2 つ（C = 1/4 → 1/32）が [3.5, 4.5] に入る最小の q（2 の冪）。
道具の行（`--tools`）
  (K1) 帯 ＝ 全てのセル：形 Ploc(4, 全体) の 1 ステップの写像 − 形 Pπ(4)（密度比 100・C = 1/4・全てのステップ）≤ 丸めの線 × q。
  (K2) 帯 ＝ 空：形 Ploc(4, 空) − 形 P ≤ 丸めの線 × q（力と入る値が一定なら、小区間に分けても同じ解）。
  (K3) 形 Ploc(4, w = 1) の作り：`D_外⟨u⟩`・`D u₁` の残り（÷ ‖D‖‖u₀‖）≤ 1e-9、u の線の一様な場の像 − 1 ≤ 丸めの線 × q、u の線の運動量の和の残り ÷ 質量の最大 ≤ 丸めの線 × q（密度比 100・C = 1/4・全てのステップ）。
  (K4) 参照の解：形 P（C = 1/1024）と形 Pπ(4)（C = 1/256）の解の差 ≤ 1e-5（密度比 100。時間について連続な極限が同じである事と、参照の精度）。
  (S1 感度)・(S2 感度)：`482_128` と同じ（陰的 Euler で比 ≤ 3、質量を入れない射影でノルム − 1 ≥ 1e-3）。
  (M0) 最小の組（印字）：**密度比 100（低下の在る升目）**。(1) 形 P（C = 1/4 〜 1/128）・形 Pπ(q = 2・4・8、C = 1/4 〜 1/32）の誤差と、同じ圧力の解きの回数での比。
       (2) 形 Ploc(4, w = 0・1・2・4) の比・誤差・ノルム。
見込み：下の PRED。**段 1（b608c60）は、補題の見込み H0 だけ。段 2（このコミット）で、M0（密度比 100：低下の在る升目）の後に、密度比 1e3・1e4 の見込み H1〜H4 を足して固定した。**
  密度比 1e5・1e6 の「要る小区間の数」には、見込みを置かない（測るだけの行 `q56`）：形 P の低下の場所は、密度比とともに細かい刻みの側へ動く（密度比 100 で C ≈ 1/8〜1/16、1e3 で 1/32〜1/64）ので、
  密度比がもっと高いと、実用の刻み（C = 1/4〜1/32）の比という基準そのものが、低下を見なくなる可能性が在る。

実行の記録
  2026-12-06 段 1（b608c60）`--tools`（23 秒）：6 行とも当たり。K1 2.1e-14、K2 4.6e-14、K3 5.3e-14・2.7e-14・1.4e-15、K4 5.01e-07（形 P の C = 1/1024 と 1/2048 の差 2.41e-08）、S1 1.92、S2 +2.604。
    M0（密度比 100・擾乱 L）
      (1) 形 P の誤差（C = 1/4 … 1/512。圧力の解き 8・16・…・1024 回）：2.146e-03・7.511e-04・2.481e-04・6.636e-05・1.366e-05・2.476e-06・5.098e-07・1.185e-07。
          形 Pπ(2)（C = 1/4・1/8・1/16・1/32）：1.598e-03・4.487e-04・1.208e-04・3.093e-05（同じ圧力の解きの回数の形 P の 2.13・1.81・1.82・2.26 倍）。
          形 Pπ(4)：1.493e-03・4.099e-04・1.146e-04・3.142e-05（6.02・6.18・8.39・12.69 倍）。形 Pπ(8)：1.490e-03・4.141e-04・1.167e-04・3.190e-05（22.46・30.32・47.16・62.58 倍）。
      (2) 形 Ploc(4, w)：比／誤差（C = 1/4・1/8・1/16・1/32）／ノルムの最大 − 1
          空（＝ 形 P）2.82・2.79／2.146e-03・7.511e-04・2.481e-04・6.636e-05／+6.7e-16。w = 0：2.84・2.79／1.865e-03・6.505e-04・2.138e-04・5.626e-05。
          **w = 1：3.57・3.54／1.538e-03・4.307e-04・1.193e-04・3.123e-05。w = 2：3.67・3.60／1.498e-03・4.104e-04・1.135e-04・3.076e-05。** w = 4：3.68・3.57／1.493e-03・4.099e-04・1.145e-04・3.138e-05。
          全体（＝ 形 Pπ(4)）：3.68・3.56／1.493e-03・4.099e-04・1.146e-04・3.142e-05／+4.4e-16。
  2026-12-06 段 2（13b1c2e）`--tools`（6 行とも当たり：段 1 と同じ値）。`--read`（50 秒）：**見込み 5 本、外れ 1 本（H4）**。`--ack … 1`。
    H0：ノルム − 1（÷ q）：密度比 1e2・1e3・1e6 で +1.7e-16・+1.7e-16・+2.2e-16：当たり。参照の精度（密度比 1e3）：形 P の C = 1/1024 と 1/2048 の差 3.43e-07。
    H1（密度比 1e3）：形 P の誤差（C = 1/4 … 1/512）1.664e-03・6.141e-04・2.938e-04・1.587e-04・8.000e-05・3.318e-05・1.038e-05・2.311e-06。
      形 Pπ(2) 1.353e-03・4.245e-04・1.764e-04・8.144e-05（同じ圧力の解きの回数の形 P の 2.20・1.44・1.11・1.02 倍）、Pπ(4) 1.270e-03・3.471e-04・1.101e-04・3.714e-05（4.32・2.19・1.38・1.12）、
      Pπ(8) 1.236e-03・3.132e-04・8.197e-05・2.157e-05（7.79・3.92・2.47・2.08）：12 組とも 1 以上：当たり。
    H2・H3（密度比 1e3・q = 16）：形 Ploc の比／誤差：w = 0 3.58・2.35／1.365e-03・4.812e-04・2.491e-04・1.413e-04。w = 1 3.96・3.56／1.249e-03・3.310e-04・1.056e-04・4.385e-05。
      w = 2 4.04・3.94／1.225e-03・3.059e-04・7.918e-05・2.199e-05。全体 4.06・4.01／1.219e-03・3.011e-04・7.584e-05・2.004e-05。w = 2 ÷ 全体 1.005・1.016・1.044・1.097：H2 当たり。H3 当たり。
    **H4 外れ**（密度比 1e4）：形 P の比 3.60・3.16（3.5 未満は当たり）、要る小区間の数 2（Pπ(2)：3.92・3.68）：8 以上と置いた見込みは外れ。
  2026-12-06 `--measure local`（13b1c2e。39 秒）：形 Ploc ÷ 同じ刻みの形 P の誤差：密度比 100・q = 4：w = 1 0.72・0.57・0.48・0.47、w = 2 0.70・0.55・0.46・0.46。密度比 1e3・q = 16：w = 1 0.75・0.54・0.36・0.28、w = 2 0.74・0.50・0.27・0.14。
    密度比 1e3・Ploc(16, 2)・C = 1/4：拘束の残り 7.9e-13、一様な場 3.2e-12、運動量 3.6e-15。帯のセル 10 ÷ 32。
  2026-12-06 `--measure q56`（13b1c2e。35 秒）：形 P の比（C = 1/2 → … → 1/512）：密度比 1e4 3.90・3.60・3.16・2.65・2.01・1.47・1.34。1e5 4.01・3.90・3.67・3.26・2.77・2.34・1.81。1e6 4.04・3.99・3.93・3.77・3.41・2.91・2.49。
    要る小区間の数：密度比 1e5・1e6 とも 1（形 P の実用の刻みの比 3.90・3.67／3.99・3.93 が、帯の内）。
  2026-12-06 `--measure base100`・`base1e3`（13b1c2e。各 6 分）：基準（P1c × K-A）の、自分の C = 1/128 の解との差（C = 1/4 … 1/64）：密度比 100 1.186e-01・4.973e-02・2.029e-02・7.679e-03・2.321e-03（逐次の差の比 2.34・2.34・2.36・2.31）。
    密度比 1e3 3.318e-01・1.013e-01・3.418e-02・1.223e-02・3.684e-03（3.40・3.08・2.61・2.34）。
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
from _template import entry10, rlab  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P128 = _load("p128", "482_128_pressure_in_step.py")
P127, P125 = P128.P127, P128.P125
tol, coef, CP = P127.tol, P127.coef, P127.CP
TY = "帯の並進の模型（拘束つき・提供側・局所の閉じた解。圧力を小区間ごとに解く形と、その帯だけの形）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）1 つ", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0",
       "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形・縁の近く（L）"}

TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K2": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K3": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K4": {"長さ": "N = 32、密度比 100、C = 1/256・1/1024、1 セル"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "N = 32、密度比 100、C = 1/4〜1/128（印字だけ）"},
}

PRED = {
    "H0（補題 129-1）帯だけで小区間の圧力を解く形 Ploc(q, w) の 1 ステップは、質量のノルムを増やさない": {
        "線": "N = 32・密度比 1e2・1e3・1e6、C = 1/4・1/16、q = 4、w = 0・2、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` の q 倍以下",
        "見積もり": "補題 128-1 と同じ収支。帯の圧力の力は `⊥ Z_B` で、小区間の時間平均 `v_j ∈ Z_B`：仕事 0。外の圧力の力 `f̄ = D_外ᵀ p̄` の仕事の和は `−p̄ᵀ D_外⟨u⟩ = 0`。"
                    "小区間の終わりの `Z_B` への射影・ステップの終わりの `Z` への射影は、質量の内積で直交（93.2 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 形="Ploc(4, w)"),
        "軸": {"密度比": [1e2, 1e6], "w": [0, 2]},
        "最小": {TY: "該当しない：見積もりではなく、補題（収支の式）"},
    },
    "H1 同じ圧力の解きの回数では、圧力を小区間ごとに解く形（Pπ）は、刻みを細かくした形 P より誤差が大きい（密度比 1e3）＝ (i) の得は無い": {
        "線": "N = 32・密度比 1e3・擾乱 L：q = 2・4・8、C = 1/4・1/8・1/16・1/32 の 12 組の全てで、`誤差(形 Pπ(q)・刻み C) ÷ 誤差(形 P・刻み C/q) ≥ 1`（参照は形 P の C = 1/2048）",
        "見積もり": "M0（密度比 100）：q = 2 で 1.81〜2.26 倍、q = 4 で 6.0〜12.7 倍、q = 8 で 22〜63 倍。密度比 1e3 では、形 P の細かくした時の減り方が遅い（91 節：逐次の差の比 2.4〜1.7）ので、倍率は小さくなるが、"
                    "91.3 節の逐次の差からの見当（形 Pπ(8)・C = 1/32 ≈ 2e-5、形 P・C = 1/256 ≈ 1e-5）で、1 より上に残ると見る",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "誤差が、参照の精度（形 P の C = 1/1024 と 1/2048 の差）の 10 倍より小さい組は読まない",
        "床": 10.0,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 参照="形 P・C = 1/2048", 圧力の解きの数え方="形 P は 2/C、形 Pπ(q) は 2q/C"),
        "軸": {"q": [2, 8], "C": [0.25, 0.03125]},
        "最小": {TY: {"組": "M0：密度比 100、q = 2・4・8、C = 1/4〜1/32（倍率の最小：q = 2・C = 1/8）", "値": 1.81, "式": 1.81, "軸の値": {"q": [2, 4, 8], "C": [0.25, 0.125, 0.0625, 0.03125]}}},
    },
    "H2 小区間の圧力の解きを、縁のセルから ±2 個の帯に限っても（形 Ploc(16, 2)）、全体で解く形と同じ比・同じ誤差になる（密度比 1e3）": {
        "線": "N = 32・密度比 1e3・擾乱 L・q = 16：形 Ploc(16, w = 2) の、C = 1/4 → 1/32 の比 2 つが、形 Pπ(16) の比との差 0.15 以内。C = 1/4・1/8・1/16・1/32 の誤差が、形 Pπ(16) の誤差の [0.9, 1.1] 倍",
        "見積もり": "M0（密度比 100・q = 4）：w = 2 の比 3.67・3.60（全体 3.68・3.56）、誤差 ÷ 全体 = 1.003・1.001・0.990・0.979。w = 1 でも 3.57・3.54、1.030・1.051・1.041・0.994。速い変化は、縁のセルとその隣に限られている（88 節：差の 66〜95 % が縁から ±2 個）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 形="Ploc(16, w = 2) と Pπ(16)", 刻み="C = 1/4〜1/32"),
        "軸": {"C": [0.25, 0.03125]},
        "最小": {TY: {"組": "M0：密度比 100、形 Ploc(4, w = 2) ÷ 形 Pπ(4) の誤差、C = 1/4〜1/32（1 からの外れの最大）", "値": 0.979, "式": 1.0, "軸の値": {"C": [0.25, 0.125, 0.0625, 0.03125]}}},
    },
    "H3 帯を縁のセルだけ（w = 0）にすると、足りない（密度比 1e3）": {
        "線": "N = 32・密度比 1e3・擾乱 L・q = 16：形 Ploc(16, w = 0) の、2 つ目の比（C = 1/8 → 1/16 → 1/32）が 3.0 以下",
        "見積もり": "M0（密度比 100・q = 4）：w = 0 の比 2.84・2.79（形 P 2.82・2.79）：変わらない。密度比 1e3 の形 P の 2 つ目の比は 2.44（90.3 節）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 形="Ploc(16, w = 0)", 刻み="C = 1/4〜1/32"),
        "軸": {"C": [0.125, 0.03125]},
        "最小": {TY: {"組": "M0：密度比 100、形 Ploc(4, w = 0) の 2 つ目の比（C = 1/8・1/16・1/32）", "値": 2.79, "式": 2.79, "軸の値": {"C": [0.125, 0.0625, 0.03125]}}},
    },
    "H4 密度比 1e4 でも、実用の刻みに低下が残り、要る小区間の数は 8 以上": {
        "線": "N = 32・密度比 1e4・擾乱 L：形 P の 2 つ目の比（C = 1/8 → 1/16 → 1/32）が 3.5 未満。形 Pπ(q) の比 2 つが [3.5, 4.5] に入る最小の q（2 の冪。512 まで探す）が 8 以上",
        "見積もり": "要る q：密度比 100 で 2、1e3 で 8（91.3 節）。形 P の 2 つ目の比：100 で 2.79、1e3 で 2.44。低下の場所は密度比とともに細かい刻みへ動くが、1e4 では、粗い側の肩（1e3 の C = 1/2〜1/8 で 3.65）が、まだ実用の刻みに掛かると見る",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e4", 形="P と Pπ(q)", 刻み="C = 1/4〜1/32"),
        "軸": {"q": [8, 512]},
        "最小": {TY: {"組": "91.3 節の記録：密度比 100・1e3 の、要る q（q = 1・2・4・8・16 を測った）", "値": 8.0, "式": 8.0, "軸の値": {"q": [1, 2, 4, 8, 16]}}},
    },
}


# ---------------------------------------------------------------- 式
def band_rows(B, w):
    """帯のセル（縁のセル n/8・3n/8 から ±w 個）の、発散の行の印（cos・sin の 2n 行）。w = None：全てのセル。w < 0：空。"""
    n = B.n
    mk = np.zeros(n, bool)
    if w is None:
        mk[:] = True
    elif w >= 0:
        for e in (n // 8, 3 * n // 8):
            for j in range(-w, w + 1):
                mk[(e + j) % n] = True
    return np.tile(mk, 2)


def p_loc(B, k, q, w, info=None):
    """形 Ploc(q, w) の 1 ステップ：返す T（u₁ = T u₀）。info（dict）を渡すと、`D_外⟨u⟩` の写像などを入れる。"""
    sb = P128.Sub(B, k, q)
    Z, nz = sb.Z, 4 * sb.n
    D = B.D
    rows = band_rows(B, w)
    DB, Do = D[rows], D[~rows]
    ZB = null_space(DB) if DB.shape[0] else np.eye(nz)
    I = np.eye(nz)
    Uu, Uc, Uf = I.copy(), np.zeros((nz, nz)), np.zeros((nz, nz))         # u_j = Uu u₀ + Uc c + Uf f̄
    Au, Ac, Af = np.zeros((nz, nz)), np.zeros((nz, nz)), np.zeros((nz, nz))
    for j in range(q):
        W, _W2, X = coef(sb.m[j], sb.m[j + 1], sb.Fin, sb.F)
        K = (ZB.T / X[None, :]) @ ZB
        Yu = np.linalg.solve(K, ZB.T * (W / X)[None, :])
        Yc = np.linalg.solve(K, ZB.T * ((1.0 - W) / X)[None, :])
        Yf = -np.linalg.solve(K, ZB.T) / q                                # 外の力（小区間に f̄/q）：`X⁻¹(−X f̄/q) = −f̄/q`
        Vu, Vc, Vf = ZB @ Yu @ Uu, ZB @ (Yu @ Uc + Yc), ZB @ (Yu @ Uf + Yf)
        Au, Ac, Af = Au + Vu / q, Ac + Vc / q, Af + Vf / q
        Pj = ZB @ np.linalg.solve((ZB.T * sb.m[j + 1][None, :]) @ ZB, ZB.T)
        Uu, Uc, Uf = (Pj @ (sb.m[j][:, None] * Uu - sb.F[:, None] * Vu),
                      Pj @ (sb.m[j][:, None] * Uc + np.diag(sb.Fin) - sb.F[:, None] * Vc),
                      Pj @ (sb.m[j][:, None] * Uf - sb.F[:, None] * Vf - I / q))
    S = np.linalg.inv(I - Ac @ sb.R)                                       # ⟨u⟩ = S (Au u₀ + Af f̄)
    if Do.shape[0]:
        Mp = Do @ S @ Af @ Do.T
        Pb = -np.linalg.lstsq(Mp, Do @ S @ Au, rcond=1e-12)[0]            # p̄ = Pb u₀（圧力の定数の分は、最小ノルムで）
        Fm = Do.T @ Pb
    else:
        Fm = np.zeros((nz, nz))
    Um = S @ (Au + Af @ Fm)                                                # ⟨u⟩ = Um u₀
    Cm = sb.R @ Um
    uq = Uu + Uc @ Cm + Uf @ Fm
    T = Z @ np.linalg.solve((Z.T * sb.m[q][None, :]) @ Z, (Z.T * sb.m[q][None, :]) @ uq)
    if info is not None:
        info["Do_mean"] = Do @ Um if Do.shape[0] else np.zeros((1, nz))
        info["DB_first"] = DB @ (ZB @ (Yu @ Uu)) if DB.shape[0] else np.zeros((1, nz))
    return T


def umap(B, k, form, q=1, w=None):
    if form == "Ploc":
        return p_loc(B, k, q, w)
    return P128.umap(B, k, form, q)


def gmap(B, k, form, q=1, w=None):
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * umap(B, k, form, q, w) / s0[None, :]


_SOL = {}


def march(ratio, C, form, q=1, w=None, ic="L", n=32, m=4):
    key = (ratio, C, form, q, w, ic)
    if key not in _SOL:
        B = P125.get(n, ratio, m, C)
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        for k in range(B.nc):
            g = gmap(B, k, form, q, w) @ g
        _SOL[key] = B.Sb @ g / n0
    return _SOL[key]


def ref(ratio, ic="L"):
    return march(ratio, 1.0 / 2048, "P", ic=ic)


def err(ratio, C, form, q=1, w=None, ic="L"):
    return float(np.linalg.norm(march(ratio, C, form, q, w, ic) - ref(ratio, ic)))


def seqd(ratio, form, q=1, w=None, ic="L"):
    xs = [march(ratio, C, form, q, w, ic) for C in CP]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]


def norm_max(ratio, C, form, q, w, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    return max(float(np.linalg.norm(gmap(B, k, form, q, w), 2)) for k in range(B.nc))


def _c(C):
    return "1/%d" % int(round(1.0 / C))


def cost_table(ratio, qs, tag=""):
    """(1)：形 P の誤差（C = 1/4 〜 1/128）と、形 Pπ(q)（C = 1/4・1/8・1/16・1/32）の誤差、同じ圧力の解きの回数（2q/C）での比。返す：比の dict。"""
    Cs = tuple(2.0 ** -j for j in range(2, 8))
    eP = {C: err(ratio, C, "P") for C in Cs + tuple(2.0 ** -j for j in range(8, 10))}
    print("%s密度比 %.0e・形 P：誤差 %s" % (tag, ratio, "、".join("C = %s〔圧力 %d 回〕%.3e" % (_c(C), int(round(2 / C)), eP[C]) for C in sorted(eP, reverse=True))))
    out = {}
    for q in qs:
        row = []
        for C in CP:
            e = err(ratio, C, "Ppi", q)
            Ceq = C / q
            if Ceq in eP:
                out[(q, C)] = e / eP[Ceq]
                row.append("C = %s〔圧力 %d 回〕%.3e（形 P・C = %s の %.2f 倍）" % (_c(C), int(round(2 * q / C)), e, _c(Ceq), e / eP[Ceq]))
            else:
                row.append("C = %s〔圧力 %d 回〕%.3e" % (_c(C), int(round(2 * q / C)), e))
        print("%s密度比 %.0e・形 Pπ(%d)：誤差 %s" % (tag, ratio, q, "、".join(row)))
    return out


def local_table(ratio, q, ws, tag=""):
    out = {}
    for w in ws:
        nm = "全体" if w is None else ("空" if w < 0 else "w = %d" % w)
        d = seqd(ratio, "Ploc", q, w)
        e = [err(ratio, C, "Ploc", q, w) for C in CP]
        out[w] = (d, e)
        print("%s密度比 %.0e・形 Ploc(%d, %s)：比 %s｜逐次の差 %s｜誤差（C = 1/4・1/8・1/16・1/32）%s｜ノルムの最大 − 1（C = 1/4）%+.1e"
              % (tag, ratio, q, nm, rlab(CP, d), "・".join("%.3e" % x for x in d), "・".join("%.3e" % x for x in e), norm_max(ratio, 0.25, "Ploc", q, w) - 1.0))
    return out


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    B = P125.get(32, 100.0, 4, 0.25)
    n = B.n
    e1 = e2 = 0.0
    r3 = [0.0, 0.0, 0.0, 0.0]
    for k in range(B.nc):
        e1 = max(e1, float(np.abs(p_loc(B, k, 4, None) - P128.umap(B, k, "Ppi", 4)).max()))
        e2 = max(e2, float(np.abs(p_loc(B, k, 4, -1) - P128.umap(B, k, "P")).max()))
        info = {}
        T = p_loc(B, k, 4, 1, info)
        dn = float(np.linalg.norm(B.D, 2))
        r3[0] = max(r3[0], float(np.linalg.norm(info["Do_mean"] @ B.Z, 2)) / dn, float(np.linalg.norm(B.D @ T, 2)) / dn)
        st = P127.Step(B, k)
        for b in range(2):
            one = np.zeros(4 * n)
            one[b * n:(b + 1) * n] = 1.0
            r3[1] = max(r3[1], float(np.abs(T @ one - one).max()))
            r3[2] = max(r3[2], float(np.abs((st.m1 * one) @ T - st.m0 * one).max() / st.m0.max()))
    ok["K1"] = e1 <= 4 * tol(100.0)
    print("(K1) 帯 ＝ 全てのセル：形 Ploc(4, 全体) − 形 Pπ(4) の写像の差の最大 %.1e（線 %.1e）  %s" % (e1, 4 * tol(100.0), "当たり" if ok["K1"] else "外れ"))
    ok["K2"] = e2 <= 4 * tol(100.0)
    print("(K2) 帯 ＝ 空：形 Ploc(4, 空) − 形 P の写像の差の最大 %.1e（線 %.1e）  %s" % (e2, 4 * tol(100.0), "当たり" if ok["K2"] else "外れ"))
    ok["K3"] = r3[0] <= 1e-9 and r3[1] <= 4 * tol(100.0) and r3[2] <= 4 * tol(100.0)
    print("(K3) 形 Ploc(4, w = 1)：`D_外⟨u⟩`・`D u₁` の残り %.1e、u の線の一様な場の像 − 1 %.1e、u の線の運動量の和の残り %.1e  %s" % (r3[0], r3[1], r3[2], "当たり" if ok["K3"] else "外れ"))
    d4 = float(np.linalg.norm(march(100.0, 1.0 / 1024, "P") - march(100.0, 1.0 / 256, "Ppi", 4)))
    ok["K4"] = d4 <= 1e-5
    print("(K4) 参照：形 P（C = 1/1024）− 形 Pπ(4)（C = 1/256）の解の差 %.2e（線 1e-5）。形 P の C = 1/1024 と 1/2048 の差 %.2e  %s"
          % (d4, float(np.linalg.norm(march(100.0, 1.0 / 1024, "P") - ref(100.0))), "当たり" if ok["K4"] else "外れ"))
    d = P127.seq(10.0, "S", "IE", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    nb = P127.norm_max(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = nb >= 1e-3
    print("(S2 感度) 質量を入れない射影（既知の違反）・密度比 100・C = 1/4：ノルムの最大 − 1 = %+.3e  %s" % (nb, "当たり" if ok["S2 感度"] else "外れ"))
    cost_table(100.0, (2, 4, 8), "(M0) ")
    local_table(100.0, 4, (-1, 0, 1, 2, 4, None), "(M0) ")
    ok["M0"] = True
    return ok


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    hit, rows = True, []
    for ratio in (1e2, 1e3, 1e6):
        wv = max(norm_max(ratio, C, "Ploc", 4, w) - 1.0 for C in (0.25, 0.0625) for w in (0, 2)) / 4
        hit = hit and wv <= tol(ratio)
        rows.append("%.0e：%+.1e（線 %.1e）" % (ratio, wv, tol(ratio)))
    print("H0：形 Ploc(4, w = 0・2)（C = 1/4・1/16）の 1 ステップの質量のノルムの最大 − 1（÷ q）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    print("    参照の精度（密度比 1e3）：形 P の C = 1/1024 と 1/2048 の差 %.2e" % float(np.linalg.norm(march(1e3, 1.0 / 1024, "P") - ref(1e3))))
    ct = cost_table(1e3, (2, 4, 8), "    ")
    hit = len(ct) == 12 and min(ct.values()) >= 1.0
    print("H1：密度比 1e3：同じ圧力の解きの回数での、形 Pπ ÷ 形 P の誤差の比（12 組）の最小 %.2f・最大 %.2f  %s" % (min(ct.values()), max(ct.values()), "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    lt = local_table(1e3, 16, (0, 1, 2, None), "    ")
    rt = lambda d: [d[0] / d[1], d[1] / d[2]]                              # noqa: E731
    r2, rf = rt(lt[2][0]), rt(lt[None][0])
    er = [lt[2][1][i] / lt[None][1][i] for i in range(4)]
    hit = max(abs(r2[i] - rf[i]) for i in (0, 1)) <= 0.15 and all(0.9 <= x <= 1.1 for x in er)
    print("H2：密度比 1e3・形 Ploc(16, 2)：比 %.2f・%.2f（全体 %.2f・%.2f）、誤差 ÷ 全体 %s  %s" % (r2[0], r2[1], rf[0], rf[1], "・".join("%.3f" % x for x in er), "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    r0 = rt(lt[0][0])
    hit = r0[1] <= 3.0
    print("H3：密度比 1e3・形 Ploc(16, 0)：比 %.2f・%.2f  %s" % (r0[0], r0[1], "当たり" if hit else "外れ"))
    res[keys[3]] = hit
    qm, rp = qmin(1e4, "    ")
    hit = rp[1] < 3.5 and (qm is None or qm >= 8)
    print("H4：密度比 1e4：形 P の比 %.2f・%.2f、要る小区間の数 %s  %s" % (rp[0], rp[1], "512 より大きい" if qm is None else str(qm), "当たり" if hit else "外れ"))
    res[keys[4]] = hit
    return res


def qmin(ratio, tag=""):
    """形 Pπ(q) の比 2 つ（C = 1/4 → 1/32）が [3.5, 4.5] に入る最小の q（1・2・4・…・512）。返す：(q か None, 形 P の比)。"""
    rp, found = None, None
    for j in range(10):
        q = 2 ** j
        d = seqd(ratio, "Ppi" if q > 1 else "P", q)
        r = [d[0] / d[1], d[1] / d[2]]
        if q == 1:
            rp = r
        print("%s密度比 %.0e・形 Pπ(%d)：比 %s｜逐次の差 %s" % (tag, ratio, q, rlab(CP, d), "・".join("%.3e" % x for x in d)))
        if all(3.5 <= x <= 4.5 for x in r):
            found = q
            break
    return found, rp


def measure_q56():
    """測るだけ（見込みは置いていない）：密度比 1e5・1e6 の、要る小区間の数と、形 P の比の並び（C = 1/2 〜 1/512：低下の場所）。"""
    Cw = tuple(2.0 ** -j for j in range(1, 10))
    for ratio in (1e4, 1e5, 1e6):
        xs = [march(ratio, C, "P") for C in Cw]
        d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cw) - 1)]
        print("密度比 %.0e・形 P：比（C = 1/2 → … → 1/512）%s｜逐次の差 %.2e → %.2e" % (ratio, rlab(Cw, d), d[0], d[-1]))
    for ratio in (1e5, 1e6):
        qm, _rp = qmin(ratio)
        print("密度比 %.0e：要る小区間の数（比 2 つが [3.5, 4.5] に入る最小の q）：%s" % (ratio, "512 より大きい" if qm is None else str(qm)))


def measure_local():
    """測るだけ：帯だけの形の、同じ「全体の圧力の解きの回数」（1 ステップに 2 回）での、形 P との誤差の比（密度比 100：q = 4。1e3：q = 16。w = 1・2）。保存・一様な並進・拘束の残り（密度比 1e3）。"""
    for ratio, q in ((100.0, 4), (1e3, 16)):
        for w in (1, 2):
            e = [err(ratio, C, "Ploc", q, w) for C in CP]
            ep = [err(ratio, C, "P") for C in CP]
            print("密度比 %.0e・形 Ploc(%d, w = %d)：誤差 %s｜形 P の同じ刻みの誤差 %s｜比 %s" % (ratio, q, w, "・".join("%.3e" % x for x in e), "・".join("%.3e" % x for x in ep), "・".join("%.2f" % (e[i] / ep[i]) for i in range(4))))
    B = P125.get(32, 1e3, 4, 0.25)
    n = B.n
    r3 = [0.0, 0.0, 0.0]
    for k in range(B.nc):
        info = {}
        T = p_loc(B, k, 16, 2, info)
        dn = float(np.linalg.norm(B.D, 2))
        r3[0] = max(r3[0], float(np.linalg.norm(info["Do_mean"] @ B.Z, 2)) / dn, float(np.linalg.norm(B.D @ T, 2)) / dn)
        st = P127.Step(B, k)
        for b in range(2):
            one = np.zeros(4 * n)
            one[b * n:(b + 1) * n] = 1.0
            r3[1] = max(r3[1], float(np.abs(T @ one - one).max()))
            r3[2] = max(r3[2], float(np.abs((st.m1 * one) @ T - st.m0 * one).max() / st.m0.max()))
    print("密度比 1e3・形 Ploc(16, w = 2)・C = 1/4：`D_外⟨u⟩`・`D u₁` の残り %.1e、u の線の一様な場の像 − 1 %.1e、u の線の運動量の和の残り %.1e" % tuple(r3))
    nb = band_rows(B, 2)
    print("帯のセルの数（w = 2）：%d ÷ 全体 %d（発散の行で %d ÷ %d）" % (int(nb.sum()) // 2, n, int(nb.sum()), nb.size))


def _base_march(ratio, C, ic="L"):
    P74 = P125.P74
    md = P74.Mode(32, ratio, 4, carry="KA", C=C).build()
    B = P125.get(32, ratio, 4, C)
    z = B.x0(ic)
    n0 = float(np.linalg.norm(np.sqrt(md.mass(0)) * z))
    for k in range(md.ncyc):
        z = md.Lc[k] @ z
    return md.Sb @ (np.sqrt(md.Sb.T @ md.mass(0)) * z) / n0


def _measure_base(ratio):
    Cs = tuple(2.0 ** -j for j in range(2, 8))                             # 1/4 … 1/128
    xs = [_base_march(ratio, C) for C in Cs]
    d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]
    e = [float(np.linalg.norm(x - xs[-1])) for x in xs[:-1]]
    print("密度比 %.0e・基準（P1c × K-A）：比（C = 1/4 → … → 1/128）%s｜逐次の差 %s" % (ratio, rlab(Cs, d), "・".join("%.3e" % x for x in d)))
    print("密度比 %.0e・基準：自分の C = 1/128 の解との差（C = 1/4・…・1/64。圧力の解き 8・16・32・64・128 回）%s" % (ratio, "・".join("%.3e" % x for x in e)))
    print("密度比 %.0e・形 P：誤差（C = 1/4・…・1/64）%s" % (ratio, "・".join("%.3e" % err(ratio, C, "P") for C in Cs[:-1])))


def measure_base100():
    """測るだけ：基準（P1c × K-A）の、刻みを細かくした時の差（密度比 100）。運ぶ値が違うので、極限は形 P と違う：自分の細かい刻みの解との差。"""
    _measure_base(100.0)


def measure_base1e3():
    _measure_base(1e3)


if __name__ == "__main__":
    entry10(tools, main, {"q56": measure_q56, "local": measure_local, "base100": measure_base100, "base1e3": measure_base1e3}, PRED, TOOLS, __file__)
