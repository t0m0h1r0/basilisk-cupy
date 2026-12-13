"""#482（B の #145 7466913647 の決め 4。行：G2・G7。項目にしない定型）：(c) の本（界面の在る並進：試作）の、(c-1) 形 P・(c-2) 帯だけの小区間の圧力（形 Ploc）の仕様の数。#518 の 94 節。門つき（`_template.entry10`）。
**模型の数で、試作の本の値ではない。採用の提案ではない。凍結した形（時間の重みを含む）には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物：**CCD ではない**。
配置（升目：B の #145 7462875118・7463296075）：Y7 の型（帯の幅 N/4・`U = (1, 0)`・周期・平らな帯）、N = 32、波数 4、提供側の値。
  擾乱 2 つ（L：縁の近く、S：滑らか）× 帯の位置 2 つ（a = 0：質量の折れはステップの境だけ／a = 2/3：縁がステップの途中で面を越える。位相は 1/3・2/3 が交互）× 密度比 10・100・1e3。
  刻み C = 1/4・1/8・1/16・1/32。比 2 つ（(1/4→1/8→1/16)・(1/8→1/16→1/32)）。a = 2/3 は、2 つの比の相乗平均で読む（B の決め）。
形
  P（主：(c-1)）：90 節。ステップの質量 `m₀`・`m₁` と、ステップの流束 F（どちらも VOF の輸送の量）だけを使う。
  Ploc(q, w)（腕：(c-2)）：93 節の形を、**小区間の質量・流束を、VOF を Δt/q ずつ進めた量から取る**形に一般化した物（この台本の `p_loc_g`）。
    帯 B ＝ そのステップの間に体積率が変わるセルから ±w 個。入る値は、上流の制御体積の「流束で重みを付けた時間平均」`c = Σ_j F_j v_j ÷ Σ_j F_j`（小区間ごとに流束が違う時の、保存の為の形。
    流束の率が一定なら、ふつうの時間平均と同じ）。外の圧力の拘束は、ふつうの時間平均 `⟨u⟩ = (1/q)Σ v_j` に置く。q = 8・w = 2。
  (A1m)（対照）：#507 の形（`BandF.step(…, "A1m")`）。基準（対照）：P1c × K-A（`Mode(…, carry="KA").build().Lc`。測るだけの行）。
道具の行（`--tools`）
  (K1) 一般化した形の既知の答え：a = 0 で、`p_loc_g`（小区間の量を細かい刻みの VOF から）＝ `482_129` の `p_loc`（1 次の内挿）（密度比 100・C = 1/4・q = 4・w = 2・全てのステップ：差 ≤ 丸めの線 × q）。
       q = 1・帯 ＝ 空で、形 P に一致。
  (K2) ずれた帯（a = 2/3）の作り：1 セル進んだ後の体積率が、始めの体積率を 1 セルずらした物（≤ 1e-12）。細かい刻みの流束の和 ＝ 粗い刻みの流束（相対 ≤ 1e-10）、質量も一致（≤ 1e-12）。
       縁がステップの途中で面を越えるステップが在る（C = 1/4：体積率が変わるセルが 2 つの縁の合計で 3 個以上のステップ）。
  (K3) 87.1 節の記録の再現（(A1m)・a = 2/3・密度比 10・C = 1/2 → 1/16）：擾乱 S 3.45・4.03、擾乱 L 5.11・3.12 と ±0.01（この台本の流束は質量の差から、87 節は提供側の輸送の行列から：別の読み方）。
  (K4) 形 Ploc(8, 2)・a = 2/3 の作り：`D_外⟨u⟩`・`D u₁` の残り ≤ 1e-9、u の線の一様な場の像 − 1・u の線の運動量の和の残り ≤ 丸めの線 × q（密度比 100・C = 1/4・全てのステップ）。
  (S1 感度)・(S2 感度)：`482_128` と同じ。
  (M0) 最小の組（印字）：密度比 10・100 の 8 升目（擾乱 2 × 位置 2 × 密度比 2）。形 P・(A1m)・Ploc(8, 2) の比と逐次の差。
見込み：下の PRED。**段 1（6a2773d）は、補題の見込み V0 だけ。段 2（このコミット）で、M0（密度比 10・100）の後に、密度比 1e3 の升目の見込み V1〜V3 を足して固定した。**
  密度比 1e3・a = 2/3・擾乱 S の形 P・(A1m) には、見込みを置かない（M0 の 10 → 100 の向きが、87.1 節の (A1m) の記録〔10：3.45・4.03、100：3.16・3.61、1e3：3.75・3.74〕では、1e3 で戻っている：向きを延ばせない）。

  **段 3（このコミット。B の #145 7467087018：続きを流してよい。升目の語は E の仕様 #145 7467077018 で、見込みを固定し直してから）**
    升目の語（E の仕様。関数 `word`）：`開き = max(r1, r2) ÷ min(r1, r2)`。開き > 2.0 →「読めない（位相で散る）」。逐次の差が 1e-11 未満・有限でない →「読めない（退化）」。
      開き ≤ 2.0：a = 0 は `min(r1, r2) ≥ 3.3` で当たり、a = 2/3 は相乗平均 ≥ 3.3 で当たり、そうでなければ外れ。線 3.3 は変えていない。
    道具の行 K5（足す）：既に読んだ 36 升目（密度比 10・100・1e3）に `word` を当てた数が、E の 4 の数（当たり：形 P 5・(A1m) 5・形 Ploc 11。読めない：2・2・0。外れ：5・5・1）と一致。
    足す見込み（**まだ流していない行だけ**。V1〜V3 は、2fde54d で読んだ物をそのまま残す：読み直すと、また V1・V2 が外れと出る）
      V4（補題 119-1）：(A1m) の 1 ステップは、a = 2/3 でも、質量のノルムを増やさない。
      V5：基準（P1c × K-A）の逐次の差は、a = 0 の升目（密度比 100・1e3、擾乱 2 つ）で、形 P の 5 倍以上。
    **見込みを置かない行（測るだけ）**：a = 2/3 の升目の、基準に対する倍率（その軸の記録が無い）。漸近の切り分けの行（形 P は、細かい側で比が 4 を越える：90.3 節。向きを延ばせない）。
    測るだけの行 `phase`（足す。E の 5）：a = 2/3 で、縁がステップの途中で面を越える時の、ステップの中の位相（C = 1/4・1/8・1/16・1/32）。
    〔記録〕段 3 の最初の版（b6bfd89）の `--tools` は、K5 の数え方の誤り（語の頭 3 文字で数えて「読めない」が鍵に無い：KeyError）で落ちた。K1〜K4・S1・S2 は当たりで、K5 の判定の前。読む行は流していない。直して流し直す。

実行の記録
  2026-12-07 段 1（6a2773d）`--tools`（10 秒）：6 行とも当たり。K1 1.4e-14・4.1e-14、K2 0.0・8.9e-16・0.0・変わるセル 4、K3 S 3.451・4.031、L 5.107・3.118（差 0.003）、K4 6.5e-14・1.3e-13・2.5e-15（帯のセル 12）、S1 1.92、S2 +2.604。
    M0（比 2 つ〔相乗平均〕。形 P｜(A1m)｜形 Ploc(8, 2)）
      密度比 10：L・a = 0：4.01・4.02〔4.02〕｜3.73・3.85〔3.79〕｜3.98・3.99〔3.98〕。S・a = 0：4.00・4.01〔4.00〕｜3.78・3.87〔3.82〕｜3.97・3.99〔3.98〕。
                 L・a = 2/3：2.24・4.46〔3.16〕｜3.12・4.44〔3.72〕｜3.93・3.84〔3.88〕。S・a = 2/3：3.90・3.65〔3.77〕｜4.03・3.71〔3.87〕｜3.95・3.99〔3.97〕。
      密度比 100：L・a = 0：2.82・2.79〔2.80〕｜2.26・2.41〔2.34〕｜3.66・3.56〔3.61〕。S・a = 0：3.94・3.91〔3.92〕｜3.61・3.10〔3.34〕｜3.97・3.99〔3.98〕。
                 L・a = 2/3：1.08・5.60〔2.46〕｜1.77・6.32〔3.34〕｜3.94・3.46〔3.69〕。S・a = 2/3：3.44・2.62〔3.00〕｜3.61・2.76〔3.16〕｜3.94・3.98〔3.96〕。
  2026-12-07 段 2（2fde54d）`--tools`（6 行とも当たり）。`--read`（16 秒）：**見込み 4 本、外れ 2 本（V1・V2：続けて）**。`--ack … 2`。**止める決まり（#482）に当たる：測るだけの行（hard・asym・base）は、流していない。**
    V0：a = 2/3 のノルム − 1：密度比 1e2・1e3・1e6 で、形 P +4.4e-16、形 Ploc（÷ q）+1.1e-16・+8.3e-17・+2.2e-16：当たり。
    密度比 1e3（比 2 つ〔相乗平均〕｜逐次の差）
      L・a = 0：形 P 3.14・2.44〔2.76〕｜1.106e-03・3.525e-04・1.446e-04。(A1m) 2.03・1.76〔1.89〕｜2.894e-03・1.429e-03・8.097e-04。Ploc(8, 2) 3.96・3.71〔3.83〕｜9.287e-04・2.347e-04・6.329e-05。
      S・a = 0：形 P 4.00・3.97｜1.633e-03・4.078e-04・1.028e-04。(A1m) 4.06・4.01｜1.416e-03・3.485e-04・8.695e-05。Ploc 3.98・3.99｜1.581e-03・3.975e-04・9.952e-05。
      L・a = 2/3：形 P 1.69・8.62〔3.82〕｜3.206e-03・1.895e-03・2.197e-04。(A1m) 2.50・6.32〔3.97〕｜5.143e-03・2.059e-03・3.260e-04。**Ploc 2.99・2.99〔2.99〕**｜2.134e-04・7.130e-05・2.388e-05。
      S・a = 2/3：形 P 3.59・2.36〔2.91〕｜1.975e-03・5.506e-04・2.329e-04。(A1m) 3.74・2.66〔3.15〕｜2.258e-03・6.032e-04・2.270e-04。Ploc 3.95・3.95〔3.95〕｜1.415e-03・3.586e-04・9.077e-05。
    **V1 外れ**（Ploc・L・a = 2/3 の相乗平均 2.99 ＜ 3.3）。**V2 外れ**（形 P・L・a = 2/3 の相乗平均 3.82 ＞ 3.3：比は 1.69・8.62）。V3 当たり（3.82 と 3.97）。
  2026-12-07 段 3（9dbaf17）`--tools`（16 秒）：7 行とも当たり（K5：形 P (5, 2, 5)、(A1m) (5, 2, 5)、形 Ploc (11, 0, 1)）。`--read`（85 秒）：見込み 6 本、外れ 2 本（V1・V2：段 2 と同じ。新しく流した V4・V5 は当たり）。`--ack … 2`。
    V4：(A1m)・a = 2/3 のノルム − 1：密度比 10〜1e6 で +2.2e-16・+6.7e-16・+6.7e-16・+4.4e-16・+1.1e-15・+8.9e-16。V5：基準 ÷ 形 P の倍率（a = 0）：密度比 100：L 48・58・70、S 13・25・47。1e3：L 212・196・155、S 13・25・48（最小 13.1）。
  2026-12-07 測るだけの行（9dbaf17）
    `phase`：a = 2/3 の、面を途中で越えるステップの位相：C = 1/4・1/8・1/16・1/32 で 0.3333・0.6667・0.3333・0.6667。
    `hard`：ノルムの最大 − 1（C = 1/4。密度比 10〜1e6）：全ての形・a = 0・2/3 で ≤ 1.6e-15（値は #518 の 94.2 節）。
    `asym`（密度比 100・a = 0。比 5 つ）：L：形 P 2.82・2.79・3.44・4.66・5.62、(A1m) 2.26・2.41・2.76・3.18・3.55、形 Ploc 3.66・3.56・3.64・3.77・3.88。S：形 P 3.94・3.91・3.96・4.09・4.12、(A1m) 3.61・3.10・2.99・3.24・3.56、形 Ploc 3.97・3.99・4.00・4.00・4.00。
    `base10`・`base100`・`base1e3`：基準の比と逐次の差、倍率（値は #518 の 94.3 節）。基準は 12 升目とも外れ（比 1.73〜3.40）。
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
from _template import entry10, rlab  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P129 = _load("p129", "482_129_cost_and_local.py")
P128, P127, P125 = P129.P128, P129.P127, P129.P125
P74 = P125.P74
tol, coef, CP = P127.tol, P127.coef, P127.CP
A23 = 2.0 / 3.0
QL, WL = 8, 2                                                              # (c-2) の小区間の数と、帯の幅
TY = "帯の並進の模型（拘束つき・提供側。形 P と、帯だけの小区間の圧力の形 Ploc。帯の位置 a = 0・2/3）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・平らな帯）", "格子": "N = 32（固定）", "波数": "m = 4", "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形（L・S）",
       "読む時刻": "帯が 1 セル進んだ時刻", "刻み": "C = 1/4〜1/32"}

TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K2": {"長さ": "N = 32、密度比 100、a = 2/3、C = 1/4・1/16、全てのステップ"},
    "K3": {"長さ": "N = 32、密度比 10、a = 2/3、C = 1/2〜1/16、1 セル"},
    "K4": {"長さ": "N = 32、密度比 100、a = 2/3、C = 1/4、全てのステップ"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K5": {"長さ": "N = 32、密度比 10・100・1e3、C = 1/4〜1/32、1 セル（36 升目）"},
    "M0": {"長さ": "N = 32、密度比 10・100、C = 1/4〜1/32（印字だけ）"},
}

PRED = {
    "V0（補題 127-1・129-1 の、流束が小区間ごとに違う時の形）形 P・Ploc(8, 2) の 1 ステップは、縁がステップの途中で面を越える配置（a = 2/3）でも、質量のノルムを増やさない": {
        "線": "N = 32・a = 2/3・密度比 1e2・1e3・1e6、C = 1/4・1/16、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` の q 倍以下（形 P は q = 1、形 Ploc は q = 8）",
        "見積もり": "形 P は、ステップの `m₀`・`m₁`・F だけで式が決まる：補題 127-1 は、その式の性質（流束の率が本当に一定かには依らない）。形 Ploc：小区間ごとに補題 126-2 の収支。"
                    "入る値を「流束で重みを付けた時間平均」にすると、入るエネルギー `(Σ_j F_j) c²` と、出るエネルギー `Σ_j F_j⟨u²⟩_j` の差は、重みつきの Jensen で 0 以下（94.1 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 帯の位置="a = 2/3", 形="P・Ploc(8, 2)"),
        "軸": {"密度比": [1e2, 1e6]},
        "最小": {TY: "該当しない：見積もりではなく、補題（収支の式）"},
    },
    "V1 形 Ploc(8, 2) は、密度比 1e3 の 4 升目（擾乱 2 × 位置 2）の全てで、比が線（3.3）以上": {
        "線": "N = 32・密度比 1e3・形 Ploc(8, 2)：a = 0 の升目（L・S）は、比 2 つが共に 3.3 以上。a = 2/3 の升目（L・S）は、比 2 つの相乗平均が 3.3 以上",
        "見積もり": "M0：密度比 10 で 3.98・3.99／3.97・3.99／〔3.88〕／〔3.97〕、100 で 3.66・3.56／3.97・3.99／〔3.69〕／〔3.96〕。93 節：密度比 1e3・a = 0・L の Ploc(16, 2) 4.04・3.94、全体で解く形の q = 8 は 3.98・3.82。"
                    "a = 2/3 は、小区間の質量・流束を VOF の小さい刻みから取るので、折れは小区間の境に在る",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 形="Ploc(8, 2)", 線="3.3（B の #145 7466913647 の読みの値）"),
        "軸": {"升目": ["L・a = 0", "S・a = 0", "L・a = 2/3", "S・a = 2/3"]},
        "最小": {TY: {"組": "M0：密度比 10・100 の 4 升目（読む量の最小：密度比 100・L・a = 0 の 2 つ目の比）", "値": 3.56, "式": 3.56,
                      "軸の値": {"升目": ["L・a = 0", "S・a = 0", "L・a = 2/3", "S・a = 2/3"]}}},
    },
    "V2 形 P は、縁がステップの途中で面を越える配置（a = 2/3）の、縁の近くの擾乱では、線に届かない（密度比 1e3）": {
        "線": "N = 32・密度比 1e3・形 P・擾乱 L・a = 2/3：比 2 つの相乗平均が 3.3 以下",
        "見積もり": "M0：密度比 10 で 2.24・4.46〔3.16〕、100 で 1.08・5.60〔2.46〕。形 P は、ステップの中で流束の率が一定と置く式：縁が途中で面を越えるステップでは、その前提が外れる",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 形="P", 升目="L・a = 2/3"),
        "軸": {"位相": ["1/3", "2/3"]},
        "最小": {TY: {"組": "M0：密度比 10・100、形 P・L・a = 2/3（相乗平均。密度比 100）", "値": 2.46, "式": 2.46, "軸の値": {"位相": ["1/3", "2/3"]}}},
    },
    "V3 a = 2/3・縁の近くの擾乱では、形 P の相乗平均は、(A1m) より良くならない（密度比 1e3）": {
        "線": "N = 32・密度比 1e3・擾乱 L・a = 2/3：形 P の相乗平均 ≤ (A1m) の相乗平均 + 0.1",
        "見積もり": "M0：密度比 10 で 3.16 と 3.72、100 で 2.46 と 3.34（形 P が低い）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 形="P と (A1m)", 升目="L・a = 2/3"),
        "軸": {"形": ["P", "(A1m)"]},
        "最小": {TY: {"組": "M0：密度比 10・100、L・a = 2/3：形 P − (A1m) の相乗平均の差（密度比 10）", "値": -0.56, "式": -0.56, "軸の値": {"形": ["P", "(A1m)"]}}},
    },
    "V4（補題 119-1）(A1m) の 1 ステップは、縁がステップの途中で面を越える配置（a = 2/3）でも、質量のノルムを増やさない": {
        "線": "N = 32・a = 2/3・密度比 10・1e2・1e3・1e4・1e5・1e6、C = 1/4、全てのステップ：(A1m) の g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` 以下",
        "見積もり": "補題 119-1（83 節）：段の質量・流束が何であっても、`g = √m u` の中点則 + 終わりの直交の射影は、ノルムを増やさない。a = 0 では、密度比 1e6 まで +4.0e-10 以下（86.4 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 帯の位置="a = 2/3", 形="(A1m)", 刻みの値="C = 1/4"),
        "軸": {"密度比": [10.0, 1e6]},
        "最小": {TY: "該当しない：見積もりではなく、補題"},
    },
    "V5 基準（P1c × K-A）の逐次の差は、a = 0 の升目で、形 P の 5 倍以上（密度比 100・1e3）": {
        "線": "N = 32・a = 0・密度比 100・1e3・擾乱 L・S：逐次の差 3 つ（(1/4, 1/8)・(1/8, 1/16)・(1/16, 1/32)）の全て（計 12 個）で、基準 ÷ 形 P ≥ 5",
        "見積もり": "93.3 節の記録（擾乱 L・a = 0。基準の逐次の差 ÷ 形 P の逐次の差）：密度比 100 で 6.922e-02・2.957e-02・1.265e-02 ÷ 1.429e-03・5.073e-04・1.820e-04 = 48・58・70、1e3 で 2.347e-01・6.901e-02・2.243e-02 ÷ 1.106e-03・3.525e-04・1.446e-04 = 212・196・155。"
                    "擾乱 S は、87.1 節の記録（密度比 1e3・C = 1/2 → 1/16：基準 4.8e-02・2.1e-02・1.0e-02、(A1m) 5.8e-03・1.4e-03・3.5e-04）から、8 倍以上と見る。**密度比 100・S は、記録が無い：1e3・S の値を当てる**",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 帯の位置="a = 0", 形="基準（P1c × K-A）と 形 P"),
        "軸": {"密度比": [100.0, 1e3], "擾乱の形": ["L", "S"]},
        "最小": {TY: {"組": "93.3 節・87.1 節の記録：密度比 100・1e3、擾乱 L・S、a = 0（倍率の最小：87.1 節の S・密度比 1e3 の (A1m) に対する 8 倍）", "値": 8.0, "式": 8.0,
                      "軸の値": {"密度比": [100.0, 1e3], "擾乱の形": ["L", "S"]}}},
    },
}


# ---------------------------------------------------------------- 帯（位置のずれつき）
class BandA(P125.BandF):
    """`BandF`（質量は試作から、流束は質量の差の積み上げから）に、帯の位置のずれ a（セルの単位）を足す。"""

    def __init__(self, n, ratio, m, C, a=0.0):
        super().__init__(n, ratio, m, C)
        self.a = a
        if a != 0.0:
            md = self.md
            i = np.arange(n)
            col = np.clip(np.minimum(i + 1.0, 3 * n / 8 + a) - np.maximum(i + 0.0, n / 8 + a), 0.0, 1.0)
            one, zero = np.ones((n, n)), np.zeros((n, n))
            md.f = [col[:, None] * np.ones((n, n))]
            for _ in range(md.ncyc):
                f1, _, _ = md.T.step(md.f[-1], one.copy(), zero.copy(), one.copy(), zero.copy(), md.dt)
                md.f.append(np.asarray(f1, float))
            self._m = {}

    def shift_err(self):
        return float(np.abs(self.md.f[self.nc] - np.roll(self.md.f[0], 1, axis=0)).max())

    def changed(self, k):
        """ステップ k の間に体積率が変わるセル（x の番号の印）。"""
        return np.abs(self.md.f[k + 1][:, 0] - self.md.f[k][:, 0]) > 1e-12


_BA = {}


def getA(ratio, C, a=0.0, n=32, m=4):
    key = (ratio, C, a)
    if key not in _BA:
        if len(_BA) > 80:
            _BA.clear()
        _BA[key] = BandA(n, ratio, m, C, a)
    return _BA[key]


def band_rows_g(B, k, w):
    n = B.n
    ch = B.changed(k)
    mk = np.zeros(n, bool)
    for e in np.nonzero(ch)[0]:
        for j in range(-w, w + 1):
            mk[(e + j) % n] = True
    return np.tile(mk, 2)


def p_loc_g(B, Bq, k, q, w, info=None):
    """形 Ploc(q, w)：小区間の質量・流束を、細かい刻みの帯 Bq（C/q）から取る。w < 0：帯は空。返す T（u₁ = T u₀）。"""
    n, nz, Z, D = B.n, 4 * B.n, B.Z, B.D
    R = np.kron(np.eye(4), np.roll(np.eye(n), 1, axis=0))
    ms = [Bq.mass(k * q + j) for j in range(q + 1)]
    Fs = [Bq.flux(k * q + j) for j in range(q)]
    Fins = [R @ F for F in Fs]
    Fin_tot = sum(Fins)
    rows = band_rows_g(B, k, w) if w >= 0 else np.zeros(2 * n, bool)
    DB, Do = D[rows], D[~rows]
    ZB = null_space(DB) if DB.shape[0] else np.eye(nz)
    I = np.eye(nz)
    Uu, Uc, Uf = I.copy(), np.zeros((nz, nz)), np.zeros((nz, nz))
    Au, Ac, Af = (np.zeros((nz, nz)) for _ in range(3))                   # ふつうの時間平均 ⟨u⟩
    Bu, Bc, Bf = (np.zeros((nz, nz)) for _ in range(3))                   # 流束の重みつきの和 Σ_j F_j v_j
    for j in range(q):
        W, _W2, X = coef(ms[j], ms[j + 1], Fins[j], Fs[j])
        K = (ZB.T / X[None, :]) @ ZB
        Yu = np.linalg.solve(K, ZB.T * (W / X)[None, :])
        Yc = np.linalg.solve(K, ZB.T * ((1.0 - W) / X)[None, :])
        Yf = -np.linalg.solve(K, ZB.T) / q
        Vu, Vc, Vf = ZB @ Yu @ Uu, ZB @ (Yu @ Uc + Yc), ZB @ (Yu @ Uf + Yf)
        Au, Ac, Af = Au + Vu / q, Ac + Vc / q, Af + Vf / q
        Bu, Bc, Bf = Bu + Fs[j][:, None] * Vu, Bc + Fs[j][:, None] * Vc, Bf + Fs[j][:, None] * Vf
        Pj = ZB @ np.linalg.solve((ZB.T * ms[j + 1][None, :]) @ ZB, ZB.T)
        Uu, Uc, Uf = (Pj @ (ms[j][:, None] * Uu - Fs[j][:, None] * Vu),
                      Pj @ (ms[j][:, None] * Uc + np.diag(Fins[j]) - Fs[j][:, None] * Vc),
                      Pj @ (ms[j][:, None] * Uf - Fs[j][:, None] * Vf - I / q))
    Rc = lambda M: (R @ M) / Fin_tot[:, None]                              # noqa: E731  入る値 c = (上流の Σ F_j v_j) ÷ (入る流束の合計)
    Sc = np.linalg.inv(I - Rc(Bc))
    Cu, Cf = Sc @ Rc(Bu), Sc @ Rc(Bf)                                      # c = Cu u₀ + Cf f̄
    Mu, Mf = Au + Ac @ Cu, Af + Ac @ Cf                                    # ⟨u⟩ = Mu u₀ + Mf f̄
    if Do.shape[0]:                                                        # 帯が空の時は、外 ＝ 全てのセル（＝ 形 P の拘束）
        Pb = -np.linalg.lstsq(Do @ Mf @ Do.T, Do @ Mu, rcond=1e-12)[0]
        Fm = Do.T @ Pb
    else:
        Fm = np.zeros((nz, nz))
    Cm = Cu + Cf @ Fm
    uq = Uu + Uc @ Cm + Uf @ Fm
    T = Z @ np.linalg.solve((Z.T * ms[q][None, :]) @ Z, (Z.T * ms[q][None, :]) @ uq)
    if info is not None:
        info["Do_mean"] = Do @ (Mu + Mf @ Fm) if Do.shape[0] else np.zeros((1, nz))
        info["flux_sum_err"] = float(np.abs(sum(Fs) - B.flux(k)).max() / np.abs(B.flux(k)).max())
        info["mass_err"] = float(max(np.abs(ms[0] - B.mass(k)).max(), np.abs(ms[q] - B.mass(k + 1)).max()) / B.mass(k).max())
        info["nband"] = int(rows.sum()) // 2
    return T


def gmap(ratio, C, a, k, form):
    B = getA(ratio, C, a)
    if form == "A1m":
        return B.step(k, 1.0, "A1m", constrained=True)
    if form == "P":
        T = P127.Step(B, k).parts("P")["T"]
    else:
        T = p_loc_g(B, getA(ratio, C / QL, a), k, QL, WL)
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * T / s0[None, :]


_SOL = {}


def march(ratio, C, a, ic, form):
    key = (ratio, C, a, ic, form)
    if key not in _SOL:
        B = getA(ratio, C, a)
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        for k in range(B.nc):
            g = gmap(ratio, C, a, k, form) @ g
        _SOL[key] = B.Sb @ g / n0
    return _SOL[key]


def seqd(ratio, a, ic, form, Cs=CP):
    xs = [march(ratio, C, a, ic, form) for C in Cs]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]


def norm_max(ratio, C, a, form):
    return max(float(np.linalg.norm(gmap(ratio, C, a, k, form), 2)) for k in range(getA(ratio, C, a).nc))


def word(r1, r2, a, d=None):
    """升目の語（E の仕様 #145 7467077018）。"""
    if d is not None and (min(d) < 1e-11 or not all(math.isfinite(x) for x in d)):
        return "読めない（退化）"
    if not (math.isfinite(r1) and math.isfinite(r2)) or min(r1, r2) <= 0:
        return "読めない（退化）"
    if max(r1, r2) / min(r1, r2) > 2.0:
        return "読めない（位相で散る）"
    val = min(r1, r2) if a == 0 else math.sqrt(r1 * r2)
    return "当たり" if val >= 3.3 else "外れ"


FORMS = (("P", "形 P"), ("A1m", "(A1m)"), ("Ploc", "形 Ploc(%d, %d)" % (QL, WL)))
CELLS = tuple((ic, a) for a in (0.0, A23) for ic in ("L", "S"))


def cell_table(ratio, tag=""):
    """返す：{(ic, a, form): (r1, r2, 相乗平均, 逐次の差)}。"""
    out = {}
    for ic, a in CELLS:
        for form, nm in FORMS:
            d = seqd(ratio, a, ic, form)
            r1, r2 = d[0] / d[1], d[1] / d[2]
            out[(ic, a, form)] = (r1, r2, math.sqrt(r1 * r2), d)
            print("%s密度比 %.0e・擾乱 %s・a = %s・%s：比 %s（相乗平均 %.2f、開き %.2f：%s）｜逐次の差 %s"
                  % (tag, ratio, ic, "0" if a == 0 else "2/3", nm, rlab(CP, d), math.sqrt(r1 * r2), max(r1, r2) / min(r1, r2), word(r1, r2, a, d), "・".join("%.3e" % x for x in d)))
    return out


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    B = getA(100.0, 0.25)
    e1 = e1p = 0.0
    for k in range(B.nc):
        e1 = max(e1, float(np.abs(p_loc_g(B, getA(100.0, 0.25 / 4), k, 4, 2) - P129.p_loc(B, k, 4, 2)).max()))
        e1p = max(e1p, float(np.abs(p_loc_g(B, B, k, 1, -1) - P127.Step(B, k).parts("P")["T"]).max()))
    ok["K1"] = e1 <= 4 * tol(100.0) and e1p <= tol(100.0)
    print("(K1) a = 0：`p_loc_g`（細かい刻みの VOF から）− `482_129` の `p_loc`（q = 4・w = 2）%.1e、q = 1・帯 ＝ 空 − 形 P %.1e  %s" % (e1, e1p, "当たり" if ok["K1"] else "外れ"))

    Ba, Bq = getA(100.0, 0.25, A23), getA(100.0, 0.25 / 4, A23)
    se = max(Ba.shift_err(), Bq.shift_err())
    fe = me = 0.0
    nch = 0
    for k in range(Ba.nc):
        info = {}
        p_loc_g(Ba, Bq, k, 4, 2, info)
        fe, me = max(fe, info["flux_sum_err"]), max(me, info["mass_err"])
        nch = max(nch, int(Ba.changed(k).sum()))
    ok["K2"] = se <= 1e-12 and fe <= 1e-10 and me <= 1e-12 and nch >= 3
    print("(K2) a = 2/3：1 セル進んだ後の体積率のずれ %.1e、細かい刻みの流束の和 − 粗い刻みの流束（相対）%.1e、質量の差 %.1e、体積率が変わるセルの数の最大 %d  %s"
          % (se, fe, me, nch, "当たり" if ok["K2"] else "外れ"))

    CS4 = (0.5, 0.25, 0.125, 0.0625)
    rec = {"S": (3.45, 4.03), "L": (5.11, 3.12)}
    e3, rows = 0.0, []
    for ic, want in rec.items():
        d = seqd(10.0, A23, ic, "A1m", CS4)
        r = (d[0] / d[1], d[1] / d[2])
        e3 = max(e3, abs(r[0] - want[0]), abs(r[1] - want[1]))
        rows.append("%s %.3f・%.3f" % (ic, r[0], r[1]))
    ok["K3"] = e3 <= 0.01
    print("(K3) 87.1 節の記録の再現（(A1m)・a = 2/3・密度比 10・C = 1/2 → 1/16）：%s。記録との差の最大 %.3f  %s" % ("、".join(rows), e3, "当たり" if ok["K3"] else "外れ"))

    Bq8 = getA(100.0, 0.25 / QL, A23)
    r4 = [0.0, 0.0, 0.0]
    n = Ba.n
    nb = 0
    for k in range(Ba.nc):
        info = {}
        T = p_loc_g(Ba, Bq8, k, QL, WL, info)
        nb = max(nb, info["nband"])
        dn = float(np.linalg.norm(Ba.D, 2))
        r4[0] = max(r4[0], float(np.linalg.norm(info["Do_mean"] @ Ba.Z, 2)) / dn, float(np.linalg.norm(Ba.D @ T, 2)) / dn)
        m0_, m1_ = Ba.mass(k), Ba.mass(k + 1)
        for b in range(2):
            one = np.zeros(4 * n)
            one[b * n:(b + 1) * n] = 1.0
            r4[1] = max(r4[1], float(np.abs(T @ one - one).max()))
            r4[2] = max(r4[2], float(np.abs((m1_ * one) @ T - m0_ * one).max() / m0_.max()))
    ok["K4"] = r4[0] <= 1e-9 and r4[1] <= QL * tol(100.0) and r4[2] <= QL * tol(100.0)
    print("(K4) 形 Ploc(%d, %d)・a = 2/3：`D_外⟨u⟩`・`D u₁` の残り %.1e、u の線の一様な場の像 − 1 %.1e、u の線の運動量の和の残り %.1e（帯のセルの数の最大 %d ÷ 32）  %s"
          % (QL, WL, r4[0], r4[1], r4[2], nb, "当たり" if ok["K4"] else "外れ"))

    d = P127.seq(10.0, "S", "IE", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    nbad = P127.norm_max(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = nbad >= 1e-3
    print("(S2 感度) 質量を入れない射影（既知の違反）・密度比 100・C = 1/4：ノルムの最大 − 1 = %+.3e  %s" % (nbad, "当たり" if ok["S2 感度"] else "外れ"))
    tabs = {10.0: cell_table(10.0, "(M0) "), 100.0: cell_table(100.0, "(M0) "), 1e3: cell_table(1e3, "(K5) ")}
    cnt = {f_: {"当たり": 0, "読めない": 0, "外れ": 0} for f_, _nm in FORMS}
    for ratio, tb in tabs.items():
        for (ic, a, form), (r1, r2, _g, d_) in tb.items():
            wd = word(r1, r2, a, d_)
            cnt[form]["読めない" if wd.startswith("読めない") else wd] += 1
    want = {"P": (5, 2, 5), "A1m": (5, 2, 5), "Ploc": (11, 0, 1)}
    ok["K5"] = all((cnt[f_]["当たり"], cnt[f_]["読めない"], cnt[f_]["外れ"]) == want[f_] for f_ in want)
    print("(K5) 升目の語（E の仕様）を 36 升目に当てた数（当たり・読めない・外れ）：形 P %s、(A1m) %s、形 Ploc %s（E の 4 の数：5・2・5／5・2・5／11・0・1）  %s"
          % (tuple(cnt["P"].values()), tuple(cnt["A1m"].values()), tuple(cnt["Ploc"].values()), "当たり" if ok["K5"] else "外れ"))
    ok["M0"] = True
    return ok


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    hit, rows = True, []
    for ratio in (1e2, 1e3, 1e6):
        wp = max(norm_max(ratio, C, A23, "P") - 1.0 for C in (0.25, 0.0625))
        wl = max(norm_max(ratio, C, A23, "Ploc") - 1.0 for C in (0.25, 0.0625)) / QL
        hit = hit and wp <= tol(ratio) and wl <= tol(ratio)
        rows.append("%.0e：形 P %+.1e・形 Ploc（÷ q）%+.1e（線 %.1e）" % (ratio, wp, wl, tol(ratio)))
    print("V0：a = 2/3（C = 1/4・1/16）の 1 ステップの質量のノルムの最大 − 1：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    ct = cell_table(1e3, "    ")
    ok0 = all(min(ct[(ic, 0.0, "Ploc")][:2]) >= 3.3 for ic in ("L", "S"))
    ok2 = all(ct[(ic, A23, "Ploc")][2] >= 3.3 for ic in ("L", "S"))
    print("V1：密度比 1e3・形 Ploc(%d, %d)：a = 0：L %.2f・%.2f、S %.2f・%.2f。a = 2/3 の相乗平均：L %.2f、S %.2f  %s"
          % ((QL, WL) + ct[("L", 0.0, "Ploc")][:2] + ct[("S", 0.0, "Ploc")][:2] + (ct[("L", A23, "Ploc")][2], ct[("S", A23, "Ploc")][2], "当たり" if (ok0 and ok2) else "外れ")))
    res[keys[1]] = ok0 and ok2
    gp, ga = ct[("L", A23, "P")][2], ct[("L", A23, "A1m")][2]
    hit = gp <= 3.3
    print("V2：密度比 1e3・形 P・L・a = 2/3：相乗平均 %.2f  %s" % (gp, "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    hit = gp <= ga + 0.1
    print("V3：密度比 1e3・L・a = 2/3：形 P %.2f、(A1m) %.2f  %s" % (gp, ga, "当たり" if hit else "外れ"))
    res[keys[3]] = hit
    hit, rows = True, []
    for ratio in (10.0, 1e2, 1e3, 1e4, 1e5, 1e6):
        wv = norm_max(ratio, 0.25, A23, "A1m") - 1.0
        hit = hit and wv <= tol(ratio)
        rows.append("%.0e：%+.1e（線 %.1e）" % (ratio, wv, tol(ratio)))
    print("V4：(A1m)・a = 2/3・C = 1/4 の 1 ステップの質量のノルムの最大 − 1：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[4]] = hit
    worst = np.inf
    for ratio in (100.0, 1e3):
        for ic, d in base_seq(ratio, 0.0).items():
            dp = seqd(ratio, 0.0, ic, "P")
            mult = [d[i] / dp[i] for i in range(3)]
            worst = min(worst, min(mult))
            print("    密度比 %.0e・擾乱 %s・a = 0：基準の逐次の差 %s（比 %s）、÷ 形 P：%s" % (ratio, ic, "・".join("%.3e" % x for x in d), rlab(CP, d), "・".join("%.0f" % x for x in mult)))
    hit = worst >= 5.0
    print("V5：基準 ÷ 形 P の逐次の差の倍率（a = 0、密度比 100・1e3、擾乱 2 つ：12 個）の最小 %.1f  %s" % (worst, "当たり" if hit else "外れ"))
    res[keys[5]] = hit
    return res


_BASE = {}


def base_seq(ratio, a):
    """基準（P1c × K-A）の逐次の差（C = 1/4 〜 1/32）：{擾乱: [d1, d2, d3]}。"""
    if (ratio, a) not in _BASE:
        xs = {ic: [] for ic in ("L", "S")}
        for C in CP:
            B = getA(ratio, C, a)
            md = P74.Mode(32, ratio, 4, carry="KA", C=C)
            md.f = [x.copy() for x in B.md.f]
            md.build()
            for ic in ("L", "S"):
                z = B.x0(ic)
                n0 = float(np.linalg.norm(np.sqrt(md.mass(0)) * z))
                for k in range(md.ncyc):
                    z = md.Lc[k] @ z
                xs[ic].append(md.Sb @ (np.sqrt(md.Sb.T @ md.mass(0)) * z) / n0)
        _BASE[(ratio, a)] = {ic: [float(np.linalg.norm(xs[ic][j] - xs[ic][j + 1])) for j in range(3)] for ic in ("L", "S")}
    return _BASE[(ratio, a)]


def measure_phase():
    """測るだけ（E の #145 7467077018 の 5）：a = 2/3 で、帯の前の縁がステップの途中で面を越える時の、ステップの中の位相（越える時刻 ÷ Δt）。体積率の配列から読む。"""
    n = 32
    for C in CP:
        B = getA(100.0, C, A23)
        xf = [float(B.md.f[k][n // 4:, 0].sum()) + n / 4 for k in range(B.nc + 1)]        # 帯の前の縁の位置（セルの単位）：体積率の和から
        ev = []
        for k in range(B.nc):
            nxt = math.floor(xf[k] + 1e-12) + 1
            if xf[k] + 1e-12 < nxt < xf[k + 1] - 1e-12:
                ev.append("ステップ %d で位相 %.4f" % (k, (nxt - xf[k]) / (xf[k + 1] - xf[k])))
        print("a = 2/3・C = 1/%d：前の縁の位置 %.4f → %.4f。面を途中で越えるステップ：%s" % (int(round(1 / C)), xf[0], xf[-1], "、".join(ev) if ev else "無い"))
    print("逐次の差の組：d1 ＝（C = 1/4, 1/8）、d2 ＝（1/8, 1/16）、d3 ＝（1/16, 1/32）")


def measure_hard():
    """測るだけ：堅い行に当たる量（1 ステップの質量のノルムの最大 − 1：C = 1/4・全てのステップ。形 P・(A1m)・Ploc(8, 2)、a = 0・2/3、密度比 10〜1e6）。"""
    for a in (0.0, A23):
        for ratio in (10.0, 1e2, 1e3, 1e4, 1e5, 1e6):
            print("a = %s・密度比 %.0e：ノルムの最大 − 1（C = 1/4）：形 P %+.1e、(A1m) %+.1e、形 Ploc(%d, %d) %+.1e"
                  % ("0" if a == 0 else "2/3", ratio, norm_max(ratio, 0.25, a, "P") - 1, norm_max(ratio, 0.25, a, "A1m") - 1, QL, WL, norm_max(ratio, 0.25, a, "Ploc") - 1))


def measure_asym():
    """測るだけ：漸近の切り分けの行（密度比 100・a = 0、C = 1/4 〜 1/256）。"""
    Cw = tuple(2.0 ** -j for j in range(2, 9))
    for ic in ("L", "S"):
        for form, nm in FORMS:
            d = seqd(100.0, 0.0, ic, form, Cw)
            print("密度比 100・擾乱 %s・a = 0・%s：比 %s｜逐次の差 %.3e → %.3e" % (ic, nm, rlab(Cw, d), d[0], d[-1]))


def _base_cells(ratio):
    """基準（P1c × K-A）の、升目ごとの逐次の差（C = 1/4 〜 1/32）と、形 P・(A1m)・Ploc の逐次の差に対する倍率。"""
    for a in (0.0, A23):
        for ic, d in base_seq(ratio, a).items():
            r1, r2 = d[0] / d[1], d[1] / d[2]
            dp, da, dl = seqd(ratio, a, ic, "P"), seqd(ratio, a, ic, "A1m"), seqd(ratio, a, ic, "Ploc")
            print("密度比 %.0e・擾乱 %s・a = %s・基準（P1c × K-A）：比 %s（開き %.2f：%s）｜逐次の差 %s｜基準 ÷ 形 P %s、÷ (A1m) %s、÷ 形 Ploc %s"
                  % (ratio, ic, "0" if a == 0 else "2/3", rlab(CP, d), max(r1, r2) / min(r1, r2), word(r1, r2, a, d), "・".join("%.3e" % x for x in d),
                     "・".join("%.0f" % (d[i] / dp[i]) for i in range(3)), "・".join("%.0f" % (d[i] / da[i]) for i in range(3)), "・".join("%.0f" % (d[i] / dl[i]) for i in range(3))))


def measure_base10():
    _base_cells(10.0)


def measure_base100():
    _base_cells(100.0)


def measure_base1e3():
    _base_cells(1e3)


if __name__ == "__main__":
    entry10(tools, main, {"phase": measure_phase, "hard": measure_hard, "asym": measure_asym, "base10": measure_base10, "base100": measure_base100, "base1e3": measure_base1e3}, PRED, TOOLS, __file__)
