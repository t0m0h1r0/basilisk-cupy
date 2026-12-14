"""#482 順 127（B 7463943925、#145 の B 7463943625 の「順 127」。行：G2・G7）：局所の閉じた解の時間平均を渡す式を、拘束（離散の発散 0・圧力）つきの 2 次元の帯の並進の模型へ。#518 の 90 節。門つき（`_template.entry10`）。
**模型まで。新しい方式の採用の提案ではない。凍結した形（時間の重みを含む）には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物（`482_125_source.py` の `BandF`）：**CCD ではない**。
模型：88・89 節の帯の並進（Y7 の型、N = 32、a = 0、提供側の値、波数 m = 4 の成分：u・v の cos・sin の 4 本の線 × n 個）。運ぶ流れは `U = (1, 0)`（線ごとの輪の流束 F > 0）。拘束 `D u = 0`（`Z` ＝ D の零空間の基底）。
式（90.1 節。1 ステップ、`m₀ → m₁`、θ ∈ [0, 1]。圧力の力 π〔ステップで積分した物〕は、ステップの間 一定と置く）
  制御体積の中の式：`(m u)′ = F_in c − F_out u − π`、`m′ = F_in − F_out` ⇒ `m u′ = F_in (c_eff − u)`、`c_eff = c − π/F_in`。
  閉じた解：`u(θ) − c_eff = (u₀ − c_eff)/μ(θ)`、`μ = (m/m₀)^p`、`p = F_in/(F_in − F_out)`。時間平均 `⟨1/μ^q⟩ = I_q = (1 − e^{−β_q L})/β_q`、`β_q = ((q − 1)F_in + F_out)/m₀`、`L = ln(m₁/m₀)/(m₁/m₀ − 1)`。`W = I_1`、`W₂ = I_2`。
  渡す値：`v = ⟨u⟩ = (1 − W) c + W u₀ − X π`、`X = (1 − W)/F_in`、`c_i = v_{i−1}`。終わりの値：`m₁u₁* = m₀u₀ + F_in c − F_out v − π`（保存の形）。
  エネルギーの収支（補題 127-1 の式）：`E(u₁*) − E(u₀) = −Σ ½F_in⟨(c − u)²⟩ − Σ ½F_out(⟨u²⟩ − v²) − vᵀπ`。
    `⟨(c − u)²⟩ = (π/F_in)² − 2(π/F_in)(u₀ − c_eff)W + (u₀ − c_eff)²W₂`、`⟨u²⟩ − v² = (u₀ − c_eff)²(W₂ − W²)`。
  拘束の置き方（3 つ。どれも「模型で比べる形」で、候補ではない）
    形 P：拘束を、渡す値に置く（`D v = 0`、`π ⊥ Z`）。その後、終わりの値を、質量 m₁ の内積で `D u₁ = 0` へ直交に射影（(A1m) の拘束の置き方と同じ）。`vᵀπ = 0` なので、収支の右辺は 0 以下（補題 127-1）。
    形 Q：拘束を、終わりの値に置く（`D u₁ = 0` を、同じ 1 つの π で）。射影は無い。圧力の仕事 `−vᵀπ` が 0 とは限らない。
    形 R：拘束なしの式（89 節）で進めてから、質量 m₁ の内積で射影（運ぶ項と拘束を分ける）。
  補題 127-2（向きの混じった輪）：面ごとに流束の符号が違ってもよい。入る面の値は、その面の上流の制御体積の渡す値。`F_in`・`F_out` は、入る・出る流束の合計、c は入る流束で重みを付けた平均。
    `E₁ − E₀ = −Σ_面 ½|F|⟨(v_上流 − u_下流)²⟩ − Σ_面 ½|F|(⟨u_上流²⟩ − v_上流²) ≤ 0`。
道具の行（`--tools`）
  (K1) 力つきの閉じた解の式の、既知の答え：制御体積 1 つ・乱数 200 組（`m₀, F_in, F_out, u₀, c, π`）で、`m(θ)u′ = F_in(c − u) − π` を RK4（20000 分割）で積分した時間平均・2 乗の時間平均・終わりの値と、式（W・W₂・X・保存の式）の差（相対）≤ 1e-7。
       感度：X を 0 にした式（力を平均に入れない）との差が 1e-3 以上。
  (K2) 模型の作り：`‖Zᵀ G‖`（試作の勾配の像が Z に直交）≤ 1e-10、u の線の一様な場が `D` の零空間（≤ 1e-12）、流束の最小 > 0（密度比 100・C = 1/4・全てのステップ）。
  (K3) 補題 127-1 の収支：形 P の 1 ステップで `E(u₁*) − E(u₀) + ΣD_空間 + ΣD_散らばり` の残り（÷ E₀）≤ 丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)`、`|vᵀπ|/E₀` ≤ 1e-10（密度比 100・1e3、C = 1/4・1/16、全てのステップ、乱数の `u₀` 5 つ〔発散 0 でない物も〕）。
       感度：散らばりの項を落とした時の残りが 1e-6 以上の組が在る。
  (K4) 既知の答え：密度比 1 で、形 P・Q・R の 1 ステップの写像は、拘束なしの式（89 節の `exact_ring`）を発散 0 の場に当てた物と同じ（差 ≤ 1e-9）。密度比 1 の逐次の差の比（C = 1/4 → 1/8 → 1/16 → 1/32、擾乱 S）が [3.8, 4.2]。
  (K5) 補題 127-2 の式（向きの混じった輪）の既知の答え：(i) 全ての面が正の向きなら `exact_ring` と同じ（≤ 1e-12）。(ii) 向きの混じった輪 20 組で、渡す値・終わりの値が、制御体積ごとの式を RK4 で積分した物と合う（相対 ≤ 1e-7）。
  (S1 感度) 次数の物差しが 1 次を見る：陰的 Euler（`BandF.step(…, "IE")`）の逐次の差の比（密度比 10・擾乱 S、C = 1/8 → 1/16 → 1/32）が 3 以下。
  (S2 感度) ノルムの物差しが増幅を見る：形 R の射影を、質量を入れない Euclid の射影に替えた物（既知の違反）の、1 ステップの質量のノルムの最大 − 1 が 1e-3 以上（密度比 100・C = 1/4）。
  (M0) 最小の組（印字）：密度比 10・30。形 (A1m)・P・Q・R の、比の並び（C = 1/2 〜 1/512）、ノルムの最大 − 1、損失の内訳。
  (K6)〔段 2 で足した〕対照（記録の再現）：この台本の (A1m)・拘束つきの、C = 1/4 → 1/8 → 1/16 → 1/32 の比 2 つが、88.1 節の記録（`482_125_source.py` の M0・読む行）の同じ刻みの値
       （密度比 100：L 2.26・2.41、S 3.61・3.10。密度比 1e3：L 2.03・1.76、S 4.06・4.01）と ±0.01。
見込み：下の PRED。**段 1（bd62588）・段 1b（028aed9）は、補題の見込み E0〜E2 だけ。段 2（このコミット）で、M0（密度比 10・30）の後に、数の見込み E3〜E6（密度比 100・1e3）を足して固定した。**

実行の記録
  2026-12-06 段 1（bd62588）`--tools`（20 秒）：**K3 が外れ**（収支の残り ÷ E₀ = 3.2e-10 ＞ 線 1e-10。`|vᵀπ|/E₀` 1.5e-15、感度 5.54e-02、散逸の項の最小 1.5e-17 は線の内）。ほかの行は当たり
    （K1 3.1e-13〔感度 8.20e-01〕、K2 5.0e-16・0.0・2.441e-06、K4 1.2e-15・比 3.97・3.99 × 3 形、K5 3.3e-16・2.7e-13、S1 1.92、S2 +2.604）。
    **原因：線に、丸めの見積もりを入れていなかった**（質量を重みにした連立の式の条件数は、密度比に比例する：残り 3.2e-10 は密度比 1e3 の組）。**読む行（E0〜E2）は、まだ 1 度も流していない。**
    直し（段 1b）：(i) 丸めの線 `tol(密度比) = max(1e-9, 100 × 密度比 × 4n × ε)` を置き、K3 と、E0・E1 の線に使う（E0 は 1e-8・1e-10、E1 は 1e-9 と書いていた：密度比 1e6 では、丸め〔1e6 × 128 × 2.2e-16 ≈ 3e-8〕より小さい線だった）。
      (ii) 形 P の終わりの射影を、π を通さない書き方に（式は同じ。K3 に、2 つの書き方の差の行）。(iii) M0 に密度比 30 を足す（段 2 の見込みを、密度比の 2 つの値を見てから固定する為）。
    M0（密度比 10。段 1 の版）：比（C = 1/2 → … → 1/512）擾乱 L：(A1m) 3.74・3.73・3.85・3.93・3.97・3.99・3.99、形 P 4.02・4.01・4.02・4.01・4.00・4.00・4.00、形 Q 4.02・4.06・4.05・4.02・4.01・4.00・4.00、形 R 3.08・2.90・2.58・2.30・2.15・2.07・2.03。
      擾乱 S：(A1m) 3.73・3.78・3.87・3.94・3.97・3.99・3.99、形 P 3.91・4.00・4.01・4.01・4.00・4.00・4.00、形 Q 3.86・3.93・3.97・3.99・4.00・4.00・4.00、形 R 3.29・3.07・2.61・2.25・2.09・2.03・2.01。
      ノルムの最大 − 1（C = 1/4・1/16）：4 つの形とも ≤ 8.9e-16。形 Q の行列の条件数 12.5。
  2026-12-06 段 1b（028aed9）`--tools`（33 秒）：9 行とも当たり。K3：収支の残り ÷ E₀ = 2.5e-12（密度比 100。線 1.0e-09）・3.2e-10（密度比 1e3。線 2.8e-09）、2 つの書き方の差 4.8e-13。K4 4.2e-16。ほかは段 1 と同じ値。
    M0（密度比 30）：比（C = 1/2 → … → 1/512）擾乱 L：(A1m) 3.02・2.94・3.22・3.54・3.78・3.90・3.95、**形 P 3.60・3.68・4.05・4.19・4.07・3.99・3.98**、形 Q 3.01・3.42・3.95・4.19・4.13・4.05・4.01、形 R 2.45・2.61・2.68・2.53・2.31・2.15・2.08。
      擾乱 S：(A1m) 3.74・3.46・3.45・3.63・3.81・3.91・3.96、**形 P 3.91・3.97・4.03・4.05・4.03・4.02・4.01**、形 Q 3.86・3.85・3.78・3.82・3.92・3.97・3.99、形 R 2.71・2.60・2.52・2.34・2.17・2.07・2.03。
      ノルムの最大 − 1（C = 1/4・1/16）：4 つの形とも ≤ 8.9e-16。形 Q の行列の条件数 37.5。
      損失 ÷ E₀：L・C = 1/4：形 P 0.93169（空間 0.88085・散らばり 1.2740e-02・射影 3.8107e-02）、(A1m) 0.93490、細かい刻み 0.93232。L・C = 1/16：形 P 0.93229（散らばり 1.5089e-03・射影 5.0145e-03）、(A1m) 0.93263。
        S・C = 1/4：形 P 0.39099（空間 0.38870・散らばり 2.0421e-03・射影 2.4929e-04）、(A1m) 0.38864、細かい刻み 0.39039。S・C = 1/16：形 P 0.39043（散らばり 1.3210e-04・射影 2.5555e-05）、(A1m) 0.39027。
    M0（密度比 10。段 1b でも同じ値）の損失：
      損失 ÷ E₀（1 セル分）：L・C = 1/4：形 P 0.90788（空間 0.89183・散らばり 8.6892e-03・射影 7.3573e-03）、(A1m) 0.90997、細かい刻み 0.90831。L・C = 1/16：形 P 0.90829（散らばり 6.7281e-04）、(A1m) 0.90844。
        S・C = 1/4：形 P 0.41096（空間 0.40867・散らばり 2.1605e-03・射影 1.2677e-04）、(A1m) 0.40854、細かい刻み 0.41061。S・C = 1/16：形 P 0.41063（散らばり 1.3764e-04）、(A1m) 0.41048。
  2026-12-06 段 2（5493da0）`--tools`（34 秒）：10 行とも当たり。K6：(A1m) の比（C = 1/4 → 1/32）密度比 100：L 2.265・2.411、S 3.606・3.099。1e3：L 2.026・1.764、S 4.062・4.008（88.1 節の記録との差 ≤ 0.005）。ほかは段 1b と同じ値。
  2026-12-06 段 2（5493da0）`--read`（42 秒）：見込み 7 本、外れ 0 本。`--ack … 0`。
    E0：一様な場の像 − 1・運動量の和の残り：密度比 10 で 2.5e-15・1.1e-15、1e2 で 1.8e-14・1.2e-15、1e3 で 2.0e-13・1.2e-15、1e6 で 3.2e-10・2.0e-15：当たり。
    E1：形 P のノルム − 1：密度比 10〜1e6 で +4.4e-16・+4.4e-16・+2.2e-16・+6.7e-16・+8.9e-16・+8.9e-16：当たり。E2：`(E₁ − E₀)/E₀` の最大 −5.26e-03（2000 組）：当たり。
    比（C = 1/4 → 1/32）：密度比 100：L (A1m) 2.26・2.41、形 P 2.82・2.79、形 Q 2.52・2.92。S (A1m) 3.61・3.10、形 P 3.94・3.91、形 Q 3.88・3.72。
      密度比 1e3：L (A1m) 2.03・1.76、形 P 3.14・2.44、形 Q 2.04・2.10。S (A1m) 4.06・4.01、形 P 4.00・3.97、形 Q 3.93・3.90。
    E3（形 P・S）：当たり。E4（L：形 P − (A1m) = 0.55・0.38・1.11・0.67、密度比 100 の 1 つ目 2.82）：当たり（**下がる向きは当てたが、深さは見積もりから出していない**）。
    E5：形 Q のノルム − 1：密度比 1e2〜1e6 で +4.4e-16・+4.4e-16・+6.7e-16・+8.9e-16・+6.7e-16：当たり。
    E6：散らばり ÷ 全体：密度比 100：L 0.0162・0.0031、S 0.0052・0.0003。1e3：L 0.0170・0.0043、S 0.0051・0.0003。|形 P − 細| ≤ |(A1m) − 細| は 8 組とも（7.21e-04 と 3.03e-03、1.06e-04 と 5.71e-04、7.33e-04 と 1.51e-03、4.61e-05 と 1.04e-04、
      3.59e-04 と 2.15e-03、1.23e-04 と 7.58e-04、8.02e-04 と 1.38e-03、4.87e-05 と 8.98e-05）：当たり。終わりの射影の項：密度比 1e3・L で 1.5832e-01（C = 1/4）・1.4744e-01（C = 1/16）。
  2026-12-06 `--measure wide`（5493da0。59 秒）：比の並び（C = 1/2 → … → 1/512。1 つ目が (1/2, 1/4, 1/8)）
    密度比 100：L (A1m) 2.58・2.26・2.41・2.76・3.18・3.55・3.78、形 P 3.33・2.82・2.79・3.44・4.66・5.62・5.08、形 Q 2.34・2.52・2.92・3.52・4.08・4.25・4.14、形 R 2.11・2.23・2.40・2.55・2.56・2.40・2.22。
      S (A1m) 3.98・3.61・3.10・2.99・3.24・3.56・3.78、形 P 3.95・3.94・3.91・3.96・4.09・4.12・4.07、形 Q 3.88・3.88・3.72・3.44・3.40・3.64・3.86、形 R 2.68・2.29・2.27・2.30・2.26・2.15・2.07。
    密度比 1e3：L (A1m) 2.87・2.03・1.76・1.79・1.95・2.21・2.57、**形 P 3.65・3.14・2.44・1.81・1.71・2.06・2.83**、形 Q 2.05・2.04・2.10・2.20・2.40・2.75・3.31、形 R 1.96・1.98・2.03・2.09・2.18・2.32・2.47。
      S (A1m) 4.07・4.06・4.01・3.51・2.54・2.25・2.51、形 P 4.00・4.00・3.97・3.87・3.65・3.42・3.56、形 Q 3.88・3.93・3.90・3.76・3.41・2.91・2.64、形 R 3.35・2.47・2.04・1.98・2.01・2.05・2.07。
    ＝ **拘束つきでは、縁の近くの擾乱 L の低下は、形 P でも残る**（拘束なしの 89 節では戻っていた）。出所は分けていない。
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
from _template import entry10  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P125 = _load("p125", "482_125_source.py")
P126 = _load("p126", "482_126_fast_variable.py")
TY = "帯の並進の模型（拘束つき・提供側・局所の閉じた解の時間平均を渡す式）"
TYR = "向きの混じった輪（1 次元・拘束なし）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）1 つ", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0",
       "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形"}

TOOLS = {
    "K1": {"長さ": "該当しない：制御体積 1 つ・乱数 200 組、1 ステップ（RK4 20000 分割）"},
    "K2": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K3": {"長さ": "N = 32、密度比 100・1e3、C = 1/4・1/16、全てのステップ"},
    "K4": {"長さ": "N = 32、密度比 1、C = 1/4〜1/32、1 セル"},
    "K5": {"長さ": "該当しない：制御体積 6 個の輪 20 組、1 ステップ"},
    "K6": {"長さ": "N = 32、密度比 100・1e3、C = 1/4〜1/32、1 セル"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "N = 32、密度比 10、C = 1/2〜1/512（印字だけ）"},
}

PRED = {
    "E0（式の形から）形 P は、u の線の一様な場をそのまま保ち、u の線の運動量の和を保つ": {
        "線": "N = 32・密度比 10・1e2・1e3・1e6、C = 1/4・1/16、全てのステップ：u の線（cos・sin）の一様な場 1 の像 − 1 の最大、"
              "`|1ᵀ(M₁T − M₀)|`（u の線の和）÷ 質量の最大が、どちらも、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` 以下（密度比ごと）",
        "見積もり": "一様な場 `u₀ = 1`（u の線）は発散 0：`v = 1`・`π = 0` が式を満たす。`π ⊥ Z` で、u の線の一様な場は Z の中なので、圧力は u の線の運動量の和を変えない（90.1 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：丸めの残りを読む行",
        "型": [TY],
        "固定": dict(FIX, 形="P"),
        "軸": {"密度比": [10.0, 1e6]},
        "最小": {TY: "該当しない：見積もりではなく、式の形（一様な場は解）"},
    },
    "E1（補題 127-1）形 P の 1 ステップは、質量のノルムを増やさない（密度比 10〜1e6）": {
        "線": "N = 32・密度比 10・1e2・1e3・1e4・1e5・1e6、C = 1/4・1/16・1/32、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` 以下"
              "（密度比ごと。全ての `u₀`：発散 0 でない物も含む）",
        "見積もり": "収支 `E(u₁*) − E(u₀) = −Σ½F_in⟨(c − u)²⟩ − Σ½F_out(⟨u²⟩ − v²) − vᵀπ`。形 P は `v ∈ Z`・`π ⊥ Z` なので `vᵀπ = 0`。終わりの射影は、質量 m₁ の内積で直交（90.2 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 形="P"),
        "軸": {"密度比": [10.0, 1e6]},
        "最小": {TY: "該当しない：見積もりではなく、補題（収支の式）"},
    },
    "E2（補題 127-2）面ごとに流束の向きが混じっても、局所の閉じた解の式の 1 ステップは、エネルギーを増やさない": {
        "線": "制御体積 6 個の輪・乱数 2000 組（質量 1e-2〜1、面の流束は符号つき・大きさは両隣の質量の 0.45 倍以下。全ての組で、正と負の面が混じる）：`(E₁ − E₀)/E₀` の最大 ≤ 1e-12",
        "見積もり": "制御体積ごと：`(½mu²)′ = Σ_入 ½F c² − Σ_出 ½F u² − Σ_入 ½F(c − u)²`。面ごとに、出る側の `½F⟨u²⟩` と、入る側の `½F v²` の差は Jensen で 0 以上（90.2 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "正と負の面が混じらない組は数えない",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TYR],
        "固定": "無い：乱数の輪の代数で、帯の配置に依らない",
        "軸": {"質量の比": [1e-2, 1.0]},
        "最小": {TYR: "該当しない：見積もりではなく、補題（面ごとの Jensen）"},
    },
    "E3 形 P は、滑らかな擾乱では、実用の刻みで、密度比 100・1e3 でも比が 4 の近く": {
        "線": "N = 32・擾乱 S・形 P・密度比 100・1e3：C = 1/4 → 1/8 → 1/16 → 1/32 の比 2 つ（計 4 つ）が、全て [3.5, 4.5]",
        "見積もり": "M0：密度比 10 で 4.00・4.01、30 で 3.97・4.03（密度比とともに動いていない）。拘束なしの式（89 節）：密度比 100 で 3.97・3.99、1e3 で 3.98・3.99",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 形="P", 擾乱の形="S の 1 つ", 刻み="C = 1/4〜1/32"),
        "軸": {"密度比": [100.0, 1e3]},
        "最小": {TY: {"組": "M0：密度比 10・30、擾乱 S、形 P、C = 1/4 → 1/32 の比（4 つの最小）", "値": 3.97, "式": 4.0, "軸の値": {"密度比": [10.0, 30.0]}}},
    },
    "E4 形 P は、縁の近くの擾乱では、拘束つきで比が下がる（密度比 100 の 1 つ目が 3.7 以下）が、同じ升目の (A1m) より 0.3 以上高い": {
        "線": "N = 32・擾乱 L・密度比 100・1e3：C = 1/4 → 1/8 → 1/16 → 1/32 の比 2 つ（計 4 つ）の全てで、形 P − (A1m) ≥ 0.3。かつ、密度比 100 の 1 つ目の比（C = 1/4・1/8・1/16）が 3.7 以下",
        "見積もり": "M0：1 つ目の比は、密度比 10 で 4.01、30 で 3.68（下がる向き）。2 つ目は 4.02・4.05。(A1m) は 3.73・3.85 → 2.94・3.22：差は 0.28・0.17 → 0.74・0.83（広がる向き）。"
                    "式は持っていない（圧力をステップの中で一定と置く事が、速い制御体積で効くと見ている：未確認）：密度比 10 → 30 の向きを、100・1e3 に当てる",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 擾乱の形="L の 1 つ", 刻み="C = 1/4〜1/32", 比べる相手="(A1m)・拘束つき"),
        "軸": {"密度比": [100.0, 1e3]},
        "最小": {TY: {"組": "M0：密度比 10・30、擾乱 L、C = 1/4 → 1/32 の比：形 P − (A1m)（密度比 30 の 1 つ目）", "値": 0.74, "式": 0.74, "軸の値": {"密度比": [10.0, 30.0]}}},
    },
    "E5 形 Q（拘束を終わりの値に置く：圧力の仕事が収支に残る）でも、1 ステップの質量のノルムは増えない（密度比 1e2〜1e6）": {
        "線": "N = 32・形 Q・密度比 1e2・1e3・1e4・1e5・1e6、C = 1/4・1/16・1/32、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` 以下",
        "見積もり": "M0：密度比 10・30、C = 1/4・1/16 で、ノルム − 1 ≤ 4.4e-16。**証明は無い**（収支に `−vᵀπ` が残り、符号は決まらない：90.2 節）。見えた 2 つの密度比の値を、そのまま当てる",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": 1e6,
        "型": [TY],
        "固定": dict(FIX, 形="Q"),
        "軸": {"密度比": [1e2, 1e6]},
        "最小": {TY: {"組": "M0：密度比 10・30、形 Q、C = 1/4・1/16（ノルムの最大）", "値": 1.0, "式": 1.0, "軸の値": {"密度比": [10.0, 30.0]}}},
    },
    "E6 形 P の「散らばりの項」は、全体の損失の 1 割以下で、全体の損失は、(A1m) より、細かい刻みの値に近い（密度比 100・1e3）": {
        "線": "N = 32・形 P・密度比 100・1e3、擾乱 L・S、C = 1/4・1/16（計 8 組）、1 セル分：(i) 散らばりの項 ÷ 形 P の全体の損失 ≤ 0.1。"
              "(ii) `|形 P の全体 − 細かい刻み（C = 1/512）の形 P の全体| ≤ |(A1m) の全体 − 同じ細かい刻みの値|`",
        "見積もり": "M0：散らばり ÷ 全体は、密度比 10 で 0.0096・0.0007（L）、0.0053・0.0003（S）、30 で 0.0137・0.0016（L）、0.0052・0.0003（S）：L は密度比 3 倍で 1.4 倍 → 1e3 で 0.04〜0.05 の見当。"
                    "(ii) の左 ÷ 右は、密度比 10 で 0.26・0.12（L）、0.17・0.15（S）、30 で 0.24・0.10（L）、0.34・0.33（S）",
        "感度": "S2 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "(ii) の右が 1e-7 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 形="P", 損失の基準="同じ形の C = 1/512 の値"),
        "軸": {"密度比": [100.0, 1e3]},
        "最小": {TY: {"組": "M0：密度比 10・30、擾乱 L・S、C = 1/4・1/16：散らばりの項 ÷ 全体の最大（密度比 30・L・C = 1/4）", "値": 0.0137, "式": 0.0137, "軸の値": {"密度比": [10.0, 30.0]}}},
    },
}


# ---------------------------------------------------------------- 式
def tol(ratio, n=32):
    """丸めの線：質量を重みにした連立の式（条件数 ∝ 密度比）の丸め `密度比 × 4n × ε` の 100 倍。下は 1e-9。"""
    return max(1e-9, 100.0 * ratio * 4 * n * np.finfo(float).eps)


def _avg(beta, Lg):
    """`(1 − e^{−β L})/β`（β → 0 で L）。"""
    big = np.abs(beta) > 1e-12
    return np.where(big, -np.expm1(-beta * Lg) / np.where(big, beta, 1.0), Lg)


def _Lg(m0, m1):
    d = m1 / m0 - 1.0
    sm = np.abs(d) < 1e-8
    return np.where(sm, 1.0 - 0.5 * d, np.log1p(d) / np.where(sm, 1.0, d))


def coef(m0, m1, Fin, Fout):
    """(W, W₂, X)：渡す値・2 乗の時間平均・力の係数。"""
    Lg = _Lg(m0, m1)
    W = _avg(Fout / m0, Lg)
    W2 = _avg((Fin + Fout) / m0, Lg)
    X = (1.0 - W) / Fin
    return W, W2, X


class Step:
    """帯の模型の 1 ステップ（速度 u の上、4n）。"""

    def __init__(self, B, k):
        n = B.n
        self.B, self.n = B, n
        self.m0, self.m1, self.F = B.mass(k), B.mass(k + 1), B.flux(k)
        self.R = np.kron(np.eye(4), np.roll(np.eye(n), 1, axis=0))        # (R w)_i = w_{i−1}（線ごと）
        self.Fin = self.R @ self.F
        self.W, self.W2, self.X = coef(self.m0, self.m1, self.Fin, self.F)
        I = np.eye(4 * n)
        self.GF = np.diag(self.F) - self.R @ np.diag(self.F)             # (G_F v)_i = F_i v_i − F_{i−1} v_{i−1}
        self.Av = I - np.diag(1.0 - self.W) @ self.R                      # A_v v = W u₀ − X π
        self.Z = B.Z

    def proj1(self):
        Z, m1 = self.Z, self.m1
        return Z @ np.linalg.solve((Z.T * m1[None, :]) @ Z, Z.T * m1[None, :])

    def free(self):
        """拘束なし（89 節）：(T₀〔u₁ = T₀u₀〕, V₀〔v = V₀u₀〕)。"""
        V0 = np.linalg.solve(self.Av, np.diag(self.W))
        return (np.diag(self.m0) - self.GF @ V0) / self.m1[:, None], V0

    def parts(self, form):
        """返す：dict(T〔u₁ = T u₀〕, V〔v = V u₀〕, Pi〔π = Pi u₀〕, Ts〔射影の前の u₁* = Ts u₀〕)。"""
        Z, I = self.Z, np.eye(4 * self.n)
        if form == "P":
            K = Z.T @ ((self.Av @ Z) / self.X[:, None])
            V = Z @ np.linalg.solve(K, Z.T * (self.W / self.X)[None, :])
            Pi = (np.diag(self.W) - self.Av @ V) / self.X[:, None]
            Ts = (np.diag(self.m0) - self.GF @ V - Pi) / self.m1[:, None]
            # 終わりの射影：`Zᵀπ = 0` なので、π を通さずに書ける（丸めを減らす為。式は同じ）：u₁ = Z (ZᵀM₁Z)⁻¹ Zᵀ(M₀u₀ − G_F v)
            T = Z @ np.linalg.solve((Z.T * self.m1[None, :]) @ Z, Z.T @ (np.diag(self.m0) - self.GF @ V))
            return {"T": T, "V": V, "Pi": Pi, "Ts": Ts}
        T0, V0 = self.free()
        if form == "Q":
            Vx = np.linalg.solve(self.Av, np.diag(self.X))
            Bm = (I - self.GF @ Vx) / self.m1[:, None]                    # u₁ = T₀u₀ − Bm π
            Bi = np.linalg.inv(Bm)
            Y = np.linalg.solve(Z.T @ Bi @ Z, Z.T @ Bi @ T0)
            T = Z @ Y
            Pi = Bi @ (T0 - T)
            return {"T": T, "V": V0 - Vx @ Pi, "Pi": Pi, "Ts": T, "cond": float(np.linalg.cond(Bm))}
        if form == "R":
            return {"T": self.proj1() @ T0, "V": V0, "Pi": np.zeros_like(T0), "Ts": T0}
        if form == "Rbad":                                                # 既知の違反：質量を入れない射影
            return {"T": Z @ Z.T @ T0, "V": V0, "Pi": np.zeros_like(T0), "Ts": T0}
        raise ValueError(form)

    def gmap(self, form):
        s0, s1 = np.sqrt(self.m0), np.sqrt(self.m1)
        return s1[:, None] * self.parts(form)["T"] / s0[None, :]


def gstep(B, k, form):
    if form in ("A1m", "IE"):
        return B.step(k, 1.0, form, constrained=True)
    return Step(B, k).gmap(form)


def march(ratio, C, ic, form, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    g = np.sqrt(B.mass(0)) * B.x0(ic)
    n0 = float(np.linalg.norm(g))
    for k in range(B.nc):
        g = gstep(B, k, form) @ g
    return B.Sb @ g / n0


def seq(ratio, ic, form, Cs):
    xs = [march(ratio, C, ic, form) for C in Cs]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]


def rat(d):
    return [d[j] / d[j + 1] if d[j + 1] > 0 else float("inf") for j in range(len(d) - 1)]


def _r(v, f="%.2f"):
    return "・".join(f % x for x in v)


def norm_max(ratio, C, form, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    return max(float(np.linalg.norm(gstep(B, k, form), 2)) for k in range(B.nc))


def budget(st, u0):
    """形 P の 1 ステップの収支（u₀ について）。返す：dict(E0, Es〔射影の前〕, E1, Dsp, Dj, vpi)。"""
    p = st.parts("P")
    v, pi, us, u1 = p["V"] @ u0, p["Pi"] @ u0, p["Ts"] @ u0, p["T"] @ u0
    c = st.R @ v
    a = u0 - (c - pi / st.Fin)
    q = pi / st.Fin
    dsp = 0.5 * st.Fin * (q * q - 2.0 * q * a * st.W + a * a * st.W2)
    dj = 0.5 * st.F * a * a * (st.W2 - st.W ** 2)
    return {"E0": 0.5 * float(st.m0 @ (u0 * u0)), "Es": 0.5 * float(st.m1 @ (us * us)), "E1": 0.5 * float(st.m1 @ (u1 * u1)),
            "Dsp": float(dsp.sum()), "Dj": float(dj.sum()), "vpi": float(v @ pi), "dmin": float(min(dsp.min(), dj.min()))}


def losses(ratio, C, ic, n=32, m=4):
    """形 P の、1 セル分の損失の内訳（÷ 始めのエネルギー）。返す：dict(全体, 空間, 散らばり, 射影)。(A1m) の全体も。"""
    B = P125.get(n, ratio, m, C)
    u = B.x0(ic)
    E00 = 0.5 * float(B.mass(0) @ (u * u))
    acc = {"空間": 0.0, "散らばり": 0.0, "射影": 0.0}
    for k in range(B.nc):
        st = Step(B, k)
        b = budget(st, u)
        acc["空間"] += b["Dsp"] / E00
        acc["散らばり"] += b["Dj"] / E00
        acc["射影"] += (b["Es"] - b["E1"]) / E00
        u = st.parts("P")["T"] @ u
    acc["全体"] = 1.0 - 0.5 * float(B.mass(B.nc) @ (u * u)) / E00
    xa = march(ratio, C, ic, "A1m")
    acc["A1m"] = 1.0 - float(xa @ xa)
    return acc


# ---------------------------------------------------------------- 向きの混じった輪（補題 127-2）
def signed_ring(m0, F):
    """輪（面 i：制御体積 i と i + 1 の間。F_i > 0 なら i → i + 1）。返す：(T, Vm, m₁, 入る流束の合計, 出る流束の合計)。"""
    n = len(m0)
    Fp, Fm = np.maximum(F, 0.0), np.maximum(-F, 0.0)
    Rm, Rp = np.roll(np.eye(n), 1, axis=0), np.roll(np.eye(n), -1, axis=0)   # (Rm w)_i = w_{i−1}、(Rp w)_i = w_{i+1}
    Ain = np.diag(Rm @ Fp) @ Rm + np.diag(Fm) @ Rp                         # (Ain v)_i = Σ_入 |F| v_上流
    fin = Rm @ Fp + Fm
    fout = Fp + Rm @ Fm
    m1 = m0 + fin - fout
    Lg = _Lg(m0, m1)
    W = _avg(fout / m0, Lg)
    has = fin > 1e-14
    Cb = np.where(has[:, None], Ain / np.where(has, fin, 1.0)[:, None], 0.0)   # c = Cb v（入る流束の重みの平均）
    Wn = np.where(has, W, 1.0)                                             # 入る流束が無い制御体積：u は一定
    Vm = np.linalg.solve(np.eye(n) - np.diag(1.0 - Wn) @ Cb, np.diag(Wn))
    T = (np.diag(m0) + Ain @ Vm - np.diag(fout) @ Vm) / m1[:, None]
    return T, Vm, m1, fin, fout


def _rand_signed(rng, n=6):
    while True:
        m0 = 10 ** rng.uniform(-2.0, 0.0, n)
        F = rng.uniform(0.05, 0.45, n) * np.minimum(m0, np.roll(m0, -1)) * rng.choice([-1.0, 1.0], n)
        if (F > 0).any() and (F < 0).any():
            return m0, F, rng.standard_normal(n)


def _rk4(f, u0, steps=20000):
    """返す：(終わりの値, 時間平均, 2 乗の時間平均)（Simpson）。"""
    h = 1.0 / steps
    U = np.empty((steps + 1,) + u0.shape)
    U[0] = u = u0.copy()
    for j in range(steps):
        th = j * h
        k1 = f(th, u)
        k2 = f(th + 0.5 * h, u + 0.5 * h * k1)
        k3 = f(th + 0.5 * h, u + 0.5 * h * k2)
        k4 = f(th + h, u + h * k3)
        u = u + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        U[j + 1] = u
    w = np.ones(steps + 1)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    w *= h / 3.0
    return u, w @ U, w @ (U * U)


# ---------------------------------------------------------------- 道具の行
CS = tuple(2.0 ** -j for j in range(1, 10))
CP = (0.25, 0.125, 0.0625, 0.03125)                                       # 実用の刻み
FORMS = (("A1m", "(A1m)"), ("P", "形 P"), ("Q", "形 Q"), ("R", "形 R"))


def tools():
    ok = {}
    rng = np.random.default_rng(1270)
    ns = 200
    m0 = 10 ** rng.uniform(-2.0, 0.0, ns)
    fin = rng.uniform(0.05, 1.0, ns)
    fout = rng.uniform(0.0, 0.9, ns) * m0
    u0, c, pi = rng.standard_normal(ns), rng.standard_normal(ns), 0.3 * rng.standard_normal(ns)
    m1 = m0 + fin - fout
    W, W2, X = coef(m0, m1, fin, fout)
    ue, mu, mu2 = _rk4(lambda th, u: (fin * (c - u) - pi) / (m0 + (fin - fout) * th), u0)
    ce = c - pi / fin
    v = (1 - W) * c + W * u0 - X * pi
    u1 = (m0 * u0 + fin * c - fout * v - pi) / m1
    sc = np.abs(u0) + np.abs(c) + np.abs(pi / fin)
    e1 = max(float((np.abs(mu - v) / sc).max()), float((np.abs(ue - u1) / sc).max()),
             float((np.abs(mu2 - (ce * ce + 2 * ce * (u0 - ce) * W + (u0 - ce) ** 2 * W2)) / (sc * sc)).max()))
    s1 = float((np.abs((1 - W) * c + W * u0 - mu) / sc).max())
    ok["K1"] = e1 <= 1e-7 and s1 >= 1e-3
    print("(K1) 力つきの閉じた解の式 − RK4（乱数 200 組：時間平均・2 乗の時間平均・終わりの値。相対）：差の最大 %.1e。感度：力を平均に入れない式との差 %.2e  %s" % (e1, s1, "当たり" if ok["K1"] else "外れ"))

    B = P125.get(32, 100.0, 4, 0.25)
    _D, G = B.md.DG()
    zg = float(np.abs(B.Z.T @ G).max() / np.abs(G).max())
    one = np.zeros(4 * 32)
    one[:32] = 1.0
    du = float(np.abs(B.D @ one).max())
    fmin = min(float(B.flux(k).min()) for k in range(B.nc))
    ok["K2"] = zg <= 1e-10 and du <= 1e-12 and fmin > 0
    print("(K2) `‖Zᵀ G‖ ÷ ‖G‖` %.1e、u の線の一様な場の発散 %.1e、流束の最小 %.3e（> 0）  %s" % (zg, du, fmin, "当たり" if ok["K2"] else "外れ"))

    e3, e3v, s3, dmin, e3p = 0.0, 0.0, 0.0, np.inf, 0.0
    ok3 = True
    for ratio in (100.0, 1e3):
        e3 = 0.0
        for C in (0.25, 0.0625):
            B = P125.get(32, ratio, 4, C)
            for k in range(B.nc):
                st = Step(B, k)
                for j in range(5):
                    u = rng.standard_normal(4 * 32) if j < 3 else B.Z @ rng.standard_normal(B.Z.shape[1])
                    b = budget(st, u)
                    e3 = max(e3, abs(b["Es"] - b["E0"] + b["Dsp"] + b["Dj"]) / b["E0"])
                    e3v = max(e3v, abs(b["vpi"]) / b["E0"])
                    s3 = max(s3, abs(b["Es"] - b["E0"] + b["Dsp"]) / b["E0"])
                    dmin = min(dmin, b["dmin"] / b["E0"])
                    p_ = st.parts("P")
                    e3p = max(e3p, float(np.abs(p_["T"] - st.proj1() @ p_["Ts"]).max()))
        ok3 = ok3 and e3 <= tol(ratio)
        print("(K3) 密度比 %.0e：形 P の収支 `E(u₁*) − E(u₀) + ΣD_空間 + ΣD_散らばり` の残り ÷ E₀ %.1e（線 %.1e）" % (ratio, e3, tol(ratio)))
    ok["K3"] = ok3 and e3v <= 1e-10 and s3 >= 1e-6 and dmin >= -1e-12 and e3p <= tol(1e3)
    print("(K3) `|vᵀπ|/E₀` %.1e。感度：散らばりの項を落とした時の残りの最大 %.2e。散逸の項の最小 ÷ E₀ %.1e。終わりの射影の 2 つの書き方（π を通す・通さない）の差 %.1e  %s"
          % (e3v, s3, dmin, e3p, "当たり" if ok["K3"] else "外れ"))

    e4 = 0.0
    B = P125.get(32, 1.0, 4, 0.25)
    for k in range(B.nc):
        st = Step(B, k)
        T0 = st.free()[0]
        for form in ("P", "Q", "R"):
            e4 = max(e4, float(np.abs((st.parts(form)["T"] - T0) @ B.Z).max()))
    r4 = {form: rat(seq(1.0, "S", form, CP)) for form in ("P", "Q", "R")}
    ok["K4"] = e4 <= 1e-9 and all(3.8 <= x <= 4.2 for v_ in r4.values() for x in v_)
    print("(K4) 密度比 1：形 P・Q・R − 拘束なしの式（発散 0 の場の上）の差の最大 %.1e。比（C = 1/4 → 1/32、擾乱 S）：P %s、Q %s、R %s  %s"
          % (e4, _r(r4["P"]), _r(r4["Q"]), _r(r4["R"]), "当たり" if ok["K4"] else "外れ"))

    e5a = 0.0
    for _ in range(20):
        m0_, m1_, F_, u0_ = P126._rand_ring(rng)
        T_, Vm_ = signed_ring(m0_, F_)[:2]
        Te, Ve = P126.exact_ring(m0_, m1_, F_)
        e5a = max(e5a, float(np.abs(T_ - Te).max()), float(np.abs(Vm_ - Ve).max()))
    e5b = 0.0
    for _ in range(20):
        m0_, F_, u0_ = _rand_signed(rng)
        T_, Vm_, m1_, fi, fo = signed_ring(m0_, F_)
        v_ = Vm_ @ u0_
        Fp, Fm = np.maximum(F_, 0.0), np.maximum(-F_, 0.0)
        ain = np.roll(Fp, 1) * np.roll(v_, 1) + Fm * np.roll(v_, -1)       # Σ_入 |F| v_上流
        ue, mu, _ = _rk4(lambda th, u: (ain - fi * u) / (m0_ + (fi - fo) * th), u0_)
        sc_ = float(np.abs(u0_).max())
        e5b = max(e5b, float(np.abs(mu - v_).max()) / sc_, float(np.abs(ue - T_ @ u0_).max()) / sc_)
    ok["K5"] = e5a <= 1e-12 and e5b <= 1e-7
    print("(K5) 向きの混じった輪の式：全て正の向きの時の `exact_ring` との差 %.1e。向きの混じった輪 20 組の RK4 との差（渡す値・終わりの値。相対）%.1e  %s" % (e5a, e5b, "当たり" if ok["K5"] else "外れ"))

    rec = {(100.0, "L"): (2.26, 2.41), (100.0, "S"): (3.61, 3.10), (1e3, "L"): (2.03, 1.76), (1e3, "S"): (4.06, 4.01)}
    e6, rows = 0.0, []
    for (ratio, ic), want in rec.items():
        r = rat(seq(ratio, ic, "A1m", CP))
        e6 = max(e6, abs(r[0] - want[0]), abs(r[1] - want[1]))
        rows.append("%.0e・%s %s" % (ratio, ic, _r(r, "%.3f")))
    ok["K6"] = e6 <= 0.01
    print("(K6) 対照：(A1m)・拘束つきの比（C = 1/4 → 1/32）%s。88.1 節の記録との差の最大 %.3f  %s" % ("、".join(rows), e6, "当たり" if ok["K6"] else "外れ"))

    d = seq(10.0, "S", "IE", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    nb = norm_max(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = nb >= 1e-3
    print("(S2 感度) 質量を入れない射影（既知の違反）・密度比 100・C = 1/4：1 ステップの質量のノルムの最大 − 1 = %+.3e  %s" % (nb, "当たり" if ok["S2 感度"] else "外れ"))

    m0_print(10.0)
    m0_print(30.0)
    ok["M0"] = True
    return ok


def m0_print(ratio, tag="(M0) "):
    for ic in ("L", "S"):
        for form, nm in FORMS:
            d = seq(ratio, ic, form, CS)
            print("%s密度比 %.0e・擾乱 %s・%s：比（C = 1/2 → … → 1/512）%s｜差 %.2e → %.2e" % (tag, ratio, ic, nm, _r(rat(d)), d[0], d[-1]))
    for form, nm in FORMS:
        print("%s密度比 %.0e・%s：1 ステップの質量のノルムの最大 − 1：C = 1/4 %+.2e、C = 1/16 %+.2e" % (tag, ratio, nm, norm_max(ratio, 0.25, form) - 1, norm_max(ratio, 0.0625, form) - 1))
    B = P125.get(32, ratio, 4, 0.25)
    print("%s密度比 %.0e・形 Q の行列 `I − G_F A_v⁻¹X` の条件数の最大（C = 1/4）：%.2e" % (tag, ratio, max(Step(B, k).parts("Q")["cond"] for k in range(B.nc))))
    for ic in ("L", "S"):
        ref = losses(ratio, 1.0 / 512, ic)
        for C in (0.25, 0.0625):
            a = losses(ratio, C, ic)
            print("%s密度比 %.0e・擾乱 %s・C = 1/%d：1 セル分の損失 ÷ E₀：形 P 全体 %.4e（空間 %.4e、散らばり %.4e、射影 %.4e）、(A1m) %.4e、細かい刻み（C = 1/512）の形 P %.4e・(A1m) %.4e"
                  % (tag, ratio, ic, int(round(1 / C)), a["全体"], a["空間"], a["散らばり"], a["射影"], a["A1m"], ref["全体"], ref["A1m"]))


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    n = 32
    hit, rows = True, []
    for ratio in (10.0, 1e2, 1e3, 1e6):
        wf, wm = 0.0, 0.0
        for C in (0.25, 0.0625):
            B = P125.get(n, ratio, 4, C)
            for k in range(B.nc):
                st = Step(B, k)
                T = st.parts("P")["T"]
                for b in range(2):
                    one = np.zeros(4 * n)
                    one[b * n:(b + 1) * n] = 1.0
                    wf = max(wf, float(np.abs(T @ one - one).max()))
                    wm = max(wm, float(np.abs((st.m1 * one) @ T - st.m0 * one).max() / st.m0.max()))
        hit = hit and wf <= tol(ratio) and wm <= tol(ratio)
        rows.append("%.0e：%.1e・%.1e（線 %.1e）" % (ratio, wf, wm, tol(ratio)))
    print("E0：形 P（C = 1/4・1/16）：u の線の一様な場の像 − 1 の最大・u の線の運動量の和の残り ÷ 質量の最大：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    hit, rows = True, []
    for ratio in (10.0, 1e2, 1e3, 1e4, 1e5, 1e6):
        w = max(norm_max(ratio, C, "P") - 1.0 for C in (0.25, 0.0625, 0.03125))
        hit = hit and w <= tol(ratio)
        rows.append("%.0e：%+.1e（線 %.1e）" % (ratio, w, tol(ratio)))
    print("E1：形 P の 1 ステップの質量のノルムの最大 − 1（C = 1/4・1/16・1/32）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    rng = np.random.default_rng(1272)
    up, cnt = -np.inf, 0
    for _ in range(2000):
        m0_, F_, u0_ = _rand_signed(rng)
        T_, _Vm, m1_, _fi, _fo = signed_ring(m0_, F_)
        u1_ = T_ @ u0_
        E0 = 0.5 * float(m0_ @ (u0_ * u0_))
        up = max(up, (0.5 * float(m1_ @ (u1_ * u1_)) - E0) / E0)
        cnt += 1
    hit = up <= 1e-12
    print("E2：向きの混じった輪 %d 組：`(E₁ − E₀)/E₀` の最大 %+.2e  %s" % (cnt, up, "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    pr = {(ratio, ic, form): rat(seq(ratio, ic, form, CP)) for ratio in (100.0, 1e3) for ic in ("L", "S") for form in ("A1m", "P", "Q")}
    for (ratio, ic, form), r in pr.items():
        print("    比（C = 1/4 → 1/32）：密度比 %.0e・擾乱 %s・%s：%s" % (ratio, ic, dict(FORMS)[form], _r(r)))
    vals = [x for ratio in (100.0, 1e3) for x in pr[(ratio, "S", "P")]]
    hit = all(3.5 <= x <= 4.5 for x in vals)
    print("E3：形 P・擾乱 S の比：密度比 100 %s、1e3 %s  %s" % (_r(pr[(100.0, "S", "P")]), _r(pr[(1e3, "S", "P")]), "当たり" if hit else "外れ"))
    res[keys[3]] = hit
    gaps = [pr[(ratio, "L", "P")][j] - pr[(ratio, "L", "A1m")][j] for ratio in (100.0, 1e3) for j in (0, 1)]
    hit = all(g >= 0.3 for g in gaps) and pr[(100.0, "L", "P")][0] <= 3.7
    print("E4：擾乱 L：形 P 密度比 100 %s・1e3 %s、(A1m) %s・%s、差 %s  %s"
          % (_r(pr[(100.0, "L", "P")]), _r(pr[(1e3, "L", "P")]), _r(pr[(100.0, "L", "A1m")]), _r(pr[(1e3, "L", "A1m")]), _r(gaps), "当たり" if hit else "外れ"))
    res[keys[4]] = hit
    hit, rows = True, []
    for ratio in (1e2, 1e3, 1e4, 1e5, 1e6):
        w = max(norm_max(ratio, C, "Q") - 1.0 for C in (0.25, 0.0625, 0.03125))
        hit = hit and w <= tol(ratio)
        rows.append("%.0e：%+.1e（線 %.1e）" % (ratio, w, tol(ratio)))
    print("E5：形 Q の 1 ステップの質量のノルムの最大 − 1（C = 1/4・1/16・1/32）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[5]] = hit
    hit = True
    for ratio in (100.0, 1e3):
        for ic in ("L", "S"):
            ref = losses(ratio, 1.0 / 512, ic)
            for C in (0.25, 0.0625):
                a = losses(ratio, C, ic)
                sh = a["散らばり"] / a["全体"]
                dp, da = abs(a["全体"] - ref["全体"]), abs(a["A1m"] - ref["全体"])
                good = sh <= 0.1 and (da < 1e-7 or dp <= da)
                hit = hit and good
                print("    損失 ÷ E₀：密度比 %.0e・擾乱 %s・C = 1/%d：形 P 全体 %.5e（空間 %.4e、散らばり %.4e、射影 %.4e）、(A1m) %.5e、細かい刻み：形 P %.5e・(A1m) %.5e｜散らばり ÷ 全体 %.4f、|形 P − 細| %.2e、|(A1m) − 細| %.2e  %s"
                      % (ratio, ic, int(round(1 / C)), a["全体"], a["空間"], a["散らばり"], a["射影"], a["A1m"], ref["全体"], ref["A1m"], sh, dp, da, "" if good else "〔線の外〕"))
    print("E6：散らばりの項 ÷ 全体 ≤ 0.1、かつ、形 P の全体が (A1m) より細かい刻みの値に近い（8 組）  %s" % ("当たり" if hit else "外れ"))
    res[keys[6]] = hit
    return res


def measure_wide():
    """測るだけ：密度比 100・1e3 の、4 つの形の比の並び（C = 1/2 〜 1/512）・ノルム・損失（M0 と同じ印字）。"""
    m0_print(100.0, "")
    m0_print(1e3, "")


if __name__ == "__main__":
    entry10(tools, main, {"wide": measure_wide}, PRED, TOOLS, __file__)
