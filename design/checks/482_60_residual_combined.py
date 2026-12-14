"""#482 順 60（理想の輸送でも残る項の正体）と順 61（合わせた形 = 運ぶ値の中心化 + 重みの時間平均、を模型で 1 回）。
門つき（`_template.entry3`）。模型は順 57 の `L57`（T2 の配置。帯の集合の判定は直した形）。**D の小さい模型で、試作ではない。未監修。**

足した物（`L60`）
  κ：密度の場を、幅 κh の箱でならす（質量の時間の履歴をなめらかにする対照。質量と流束は同じ平均なので、保存はそのまま）。
  μ：粘度を替える（軽い相の動粘性 = μ × 密度比。かたさの対照）。
  輸送 ("MA",)：1 ステップの輸送。運ぶ値は中点の形（順 54 の MID：半分の掃引で作った値の C = 0 の面の値）、重みは「そのステップの中で内部である時間の割合」（順 57 の A）。
  輸送 ("MS",)：同じ符号で、重みをステップの始めの集合（0・1）にした物（= 順 54 の MID。道具の行）。
読む量：逐次の差 d_k（領域ごとの 2 乗平均）と比 R_k = d_k/d_{k+1}。刻み τ_k = T/(148·2^k)。位置 a = 0（面の上）と a*（面からずれた例）。

2 段の実行
  1 段目 `--tools`
    (T1) 符号の一致：("MS",) が順 54 の MID と丸めまで同じ（a = 0、直す前の判定）。κ = 0・μ = 既定の `L60` が `L57` と同じ。
    (T2) 保存：("MA",)・κ = 1 の輸送が、一様な場を変えない・運動量を保つ（1e-12）。κ = 1 で、掃引の後の質量 = その配置の質量（1e-12）。
    (T3) 答えの分かっている行：密度比 1・("MA",) の逐次の差の比が [3.8, 4.2]（順 54 の MID の単相と同じ）。密度比 1・F（δ = T/(148·1024)）が [3.8, 4.2]。
    (T4) 帯の有界性：値が [0, 1] の乱数の場を ("MA",) で 1 ステップ運んだ時、全ての面の重みが 0 の制御体積のはみ出しが 1e-12 以下。切れているセルに接する制御体積が、全てその中に在る（帯を広げる必要の確かめ）。
    (S1 感度) 比の読み：密度比 1 で、輸送を KA1 に替えると比が 3 以下。
    (S2 感度) 有界性の読み：重みを全て 1 にする（帯でも内部の値）と、同じ読みで、はみ出しが 1e-6 以上出る。
    (T5) 通し：読む行の全ての組を、小さい大きさで。
  1 段目の実行の記録（コミット a90f672。`--tools` を単独の命令で、終了の値 0、35 秒。1 回で全て当たり）
    (T1) ("MS",) と順 54 の MID、L60 と L57 の差の最大 0.0e+00  当たり
    (T2) ("MA",)・κ = 1 の輸送：一様な場と運動量の食い違いの最大 4.4e-14  当たり
    (T3) 密度比 1：("MA",) の比 4.00・4.00、F（δ = T/(148·1024)）の比 4.00・4.00  当たり
    (S1 感度) 輸送を KA1 に替えた時の比 2.24・2.13  当たり
    (T4) 重みが全て 0 の制御体積のはみ出しの最大 0.0e+00、切れているセルに接する制御体積が全てその中 = True  当たり
    (S2 感度) 重みを全て 1 にした時のはみ出し 3.8e-01  当たり
    (T5) 通し：有限 True  当たり
  2 段目（`--part A|B|C|M`）の見込み：下の PRED。
  2 段目の実行の記録（差は k = 0 → 1 から）
    (A) a = 0・密度比 10：重い相の内部 差 3.55e-05・9.71e-06・2.68e-06・6.79e-07・2.00e-07・4.94e-08・1.19e-08・2.41e-09（比 3.66・3.63・3.95・3.40・4.05・4.17・4.92） ｜ 帯の比 2.73・2.99・3.30・3.54・3.74・3.85・4.08
    (A) a = 0・密度比 100：重い相の内部 差 4.55e-05・1.27e-05・3.58e-06・9.77e-07・2.87e-07・7.77e-08・2.06e-08・5.16e-09（比 3.58・3.55・3.66・3.41・3.69・3.76・4.00） ｜ 帯の比 2.46・2.57・3.00・3.29・3.52・3.67・3.73
    (A) a = 0・密度比 1000：重い相の内部 差 4.84e-05・1.37e-05・3.91e-06・1.08e-06・3.15e-07・8.69e-08・2.42e-08・6.66e-09（比 3.52・3.51・3.62・3.43・3.62・3.59・3.63） ｜ 帯の比 3.40・2.45・2.79・3.16・3.40・3.56・3.59
    (A) a*・密度比 10：重い相の内部 差 3.02e-05・7.79e-06・2.09e-06・5.49e-07・1.34e-07・4.30e-08・9.29e-09・2.21e-09（比 3.87・3.72・3.81・4.09・3.12・4.63・4.20） ｜ 帯の比 3.77・3.35・3.41・3.50・3.85・3.81・4.02
    (A) a*・密度比 100：重い相の内部 差 4.11e-05・1.13e-05・3.15e-06・8.82e-07・2.43e-07・7.26e-08・1.90e-08・5.02e-09（比 3.63・3.58・3.58・3.64・3.34・3.82・3.79） ｜ 帯の比 3.65・2.77・2.88・3.03・3.24・3.46・4.15
    (A) a*・密度比 1000：重い相の内部 差 4.43e-05・1.24e-05・3.52e-06・9.89e-07・2.74e-07・8.18e-08・2.26e-08・6.47e-09（比 3.56・3.53・3.56・3.61・3.35・3.62・3.49） ｜ 帯の比 3.51・3.14・2.80・3.03・3.26・3.44・4.27
    重なり（a = 0、記録だけ）：α = 0.0：0.261（点 14）、α = 0.5：0.118（点 8）、α = 1.0：0.068（点 3）
    重なり（a*、記録だけ）：α = 0.0：0.277（点 14）、α = 0.5：0.173（点 8）、α = 1.0：0.087（点 3）
    **A1：外れ**（k = 2・3・4 の重い相の内部の比：密度比 10 で 3.95・3.40・4.05、100 で 3.66・3.41・3.69、1000 で 3.62・3.43・3.62。k = 3 で 3 つとも 3.40〜3.43 に下がり、差 0.15 の線を満たさない。k = 2・4 と k ≥ 5 は、密度比が小さいほど 4 に近い）
    (C) a = 0・ならさない（P1c）：重い相の内部 差 4.84e-05・1.37e-05・3.93e-06・1.08e-06・3.03e-07・7.98e-08（比 3.53・3.49・3.63・3.58・3.80、R_1〜R_4 の平均 3.62） ｜ 帯の比 3.41・2.45・2.78・3.16・3.28
    (C) a = 0・κ = 1：重い相の内部 差 4.89e-05・1.32e-05・3.63e-06・9.67e-07・2.85e-07・7.53e-08（比 3.70・3.64・3.75・3.40・3.78、R_1〜R_4 の平均 3.64） ｜ 帯の比 2.66・2.42・2.71・3.22・3.81
    (C) a = 0・形 R2c〔記録だけ〕：重い相の内部 差 2.28e-05・6.40e-06・1.66e-06・4.60e-07・1.24e-07・3.48e-08（比 3.57・3.87・3.60・3.71・3.57、R_1〜R_4 の平均 3.68） ｜ 帯の比 4.47・2.17・1.37・1.54・1.83
    (C) a = 0・粘度 0.1 倍〔記録だけ〕：重い相の内部 差 1.67e-05・5.06e-06・1.18e-06・3.20e-07・1.27e-07・2.93e-08（比 3.30・4.29・3.68・2.52・4.34、R_1〜R_4 の平均 3.71） ｜ 帯の比 5.90・3.88・3.33・3.50・3.94
    (C) a*・ならさない（P1c）：重い相の内部 差 4.43e-05・1.24e-05・3.51e-06・9.91e-07・2.76e-07・8.32e-08（比 3.56・3.54・3.55・3.58・3.32、R_1〜R_4 の平均 3.50） ｜ 帯の比 3.51・3.14・2.80・3.03・4.02
    (C) a*・κ = 1：重い相の内部 差 4.19e-05・1.18e-05・3.25e-06・8.77e-07・2.43e-07・6.17e-08（比 3.56・3.62・3.70・3.61・3.95、R_1〜R_4 の平均 3.72） ｜ 帯の比 3.07・2.60・3.28・3.13・3.69
    (C) a*・形 R2c〔記録だけ〕：重い相の内部 差 3.26e-05・6.71e-06・2.18e-06・4.48e-07・1.93e-07・2.64e-08（比 4.85・3.09・4.86・2.32・7.32、R_1〜R_4 の平均 4.39） ｜ 帯の比 0.91・0.89・1.82・2.36・2.07
    (C) a*・粘度 0.1 倍〔記録だけ〕：重い相の内部 差 1.25e-05・3.20e-06・8.97e-07・2.20e-07・7.25e-08・2.67e-08（比 3.91・3.56・4.07・3.04・2.72、R_1〜R_4 の平均 3.35） ｜ 帯の比 6.04・4.77・3.91・3.45・4.08
    **C1：外れ**（κ = 1 の R_1〜R_4 の平均：a = 0 で 3.64〔ならさない形 3.62〕、a* で 3.72〔3.50〕。線 3.75 以上・+0.15 以上の両方は満たさない）
    (M) N = 64・a = 0・重い相の内部：MA 差 4.46e-05・1.27e-05・3.69e-06（比 3.50・3.44） ｜ F 差 2.86e-05・9.47e-06・3.01e-06（比 3.02・3.14） ｜ KA1 差 1.97e-04・1.01e-04・4.85e-05（比 1.95・2.07） ｜ MID 差 9.73e-05・5.29e-05・2.53e-05（比 1.84・2.10） ｜ d_0(MA) ÷ d_0(KA1) = 0.23、d_0(MA) ÷ d_0(F) = 1.56
    (M) N = 64・a = 0・帯：MA 差 4.69e-05・1.43e-05・4.47e-06（比 3.28・3.20） ｜ F 差 4.29e-05・1.33e-05・4.32e-06（比 3.23・3.08） ｜ KA1 差 2.56e-04・1.22e-04・5.99e-05（比 2.10・2.04） ｜ MID 差 1.52e-04・7.34e-05・3.67e-05（比 2.07・2.00） ｜ d_0(MA) ÷ d_0(KA1) = 0.18、d_0(MA) ÷ d_0(F) = 1.09
    (M) N = 64・a*・重い相の内部：MA 差 4.07e-05・1.24e-05・3.44e-06（比 3.27・3.62） ｜ F 差 2.72e-05・8.98e-06・2.86e-06（比 3.03・3.14） ｜ KA1 差 2.10e-04・9.34e-05・5.17e-05（比 2.25・1.81） ｜ MID 差 1.38e-04・5.09e-05・3.32e-05（比 2.71・1.53） ｜ d_0(MA) ÷ d_0(KA1) = 0.19、d_0(MA) ÷ d_0(F) = 1.49
    (M) N = 64・a*・帯：MA 差 5.72e-05・1.81e-05・6.77e-06（比 3.16・2.68） ｜ F 差 5.86e-05・1.78e-05・5.65e-06（比 3.29・3.15） ｜ KA1 差 2.66e-04・1.29e-04・6.11e-05（比 2.07・2.10） ｜ MID 差 1.67e-04・7.90e-05・3.80e-05（比 2.11・2.08） ｜ d_0(MA) ÷ d_0(KA1) = 0.21、d_0(MA) ÷ d_0(F) = 0.98
    (M) N = 128・a = 0・重い相の内部：MA 差 4.68e-05・1.41e-05・4.41e-06（比 3.33・3.20） ｜ F 差 2.61e-05・9.83e-06・3.52e-06（比 2.66・2.80） ｜ KA1 差 1.22e-04・5.69e-05・2.66e-05（比 2.14・2.14） ｜ MID 差 4.67e-05・1.35e-05・4.02e-06（比 3.45・3.37） ｜ d_0(MA) ÷ d_0(KA1) = 0.38、d_0(MA) ÷ d_0(F) = 1.79
    (M) N = 128・a = 0・帯：MA 差 5.54e-05・1.51e-05・4.96e-06（比 3.67・3.04） ｜ F 差 5.35e-05・1.47e-05・4.66e-06（比 3.64・3.15） ｜ KA1 差 6.88e-05・3.55e-05・1.79e-05（比 1.94・1.98） ｜ MID 差 5.83e-05・1.78e-05・6.34e-06（比 3.28・2.81） ｜ d_0(MA) ÷ d_0(KA1) = 0.80、d_0(MA) ÷ d_0(F) = 1.04
    (M) N = 128・a*・重い相の内部：MA 差 4.70e-05・1.41e-05・4.44e-06（比 3.32・3.19） ｜ F 差 2.59e-05・9.76e-06・3.48e-06（比 2.66・2.81） ｜ KA1 差 1.21e-04・5.67e-05・2.65e-05（比 2.14・2.14） ｜ MID 差 4.63e-05・1.39e-05・4.03e-06（比 3.33・3.45） ｜ d_0(MA) ÷ d_0(KA1) = 0.39、d_0(MA) ÷ d_0(F) = 1.81
    (M) N = 128・a*・帯：MA 差 5.21e-05・2.03e-05・7.18e-06（比 2.57・2.82） ｜ F 差 4.91e-05・2.30e-05・7.45e-06（比 2.14・3.08） ｜ KA1 差 7.45e-05・4.39e-05・2.00e-05（比 1.70・2.20） ｜ MID 差 5.68e-05・2.13e-05・7.12e-06（比 2.67・2.99） ｜ d_0(MA) ÷ d_0(KA1) = 0.70、d_0(MA) ÷ d_0(F) = 1.06
    **M1：外れ**（線の上で。比 2.8 以上：16 個のうち 2 個が下〔帯・a*：N = 64 の 2.68、N = 128 の 2.57〕。d_0(MA) ÷ d_0(KA1) ≤ 0.7：N = 128・帯・a = 0 の 0.80 が上）。
      事実：合わせた形の比は、重い相の内部で 3.19〜3.62（理想の形 2.66〜3.14）、帯で 2.57〜3.67（理想の形 2.14〜3.64）。差は理想の形の 0.98〜1.81 倍。**理想の形と同じ所に届いている**（線は、理想の形の帯の比が 2.14 まで下がる事を見ていなかった）。
    (B) 1 回目は、台本に記録を書いた後でコミットしていなかったため、門が流さなかった（読む行は流れていない）。コミットして流し直す。
    (B) 床（始めの場に相対 1e-15 の乱れ。重い相の内部の差）：k = 8 で 2.1e-15、k = 10 で 6.3e-15
    (B) N = 64・a = 0：重い相の内部 差 4.84e-05・1.38e-05・3.91e-06・1.08e-06・3.18e-07・8.82e-08・2.48e-08・7.01e-09・1.98e-09・5.37e-10（比 3.52・3.52・3.62・3.40・3.60・3.56・3.53・3.54・3.69） ｜ 帯 差 8.42e-05・2.48e-05・1.01e-05・3.62e-06・1.14e-06・3.37e-07・9.45e-08・2.58e-08・6.98e-09・1.90e-09（比 3.40・2.45・2.79・3.16・3.40・3.56・3.66・3.70・3.66）
    (B) N = 64・a*：重い相の内部 差 4.43e-05・1.24e-05・3.52e-06・9.89e-07・2.74e-07・8.18e-08・2.26e-08・6.49e-09・1.93e-09・5.26e-10（比 3.56・3.53・3.56・3.60・3.35・3.62・3.48・3.36・3.67） ｜ 帯 差 2.44e-04・6.94e-05・2.21e-05・7.88e-06・2.60e-06・7.96e-07・2.31e-07・6.44e-08・1.73e-08・3.88e-09（比 3.51・3.14・2.80・3.03・3.26・3.44・3.59・3.71・4.46）
    (B) N = 128・a = 0（記録だけ）：重い相の内部 差 4.58e-05・1.45e-05・4.57e-06・1.42e-06・4.33e-07・1.32e-07・3.90e-08・1.15e-08（比 3.17・3.16・3.21・3.29・3.28・3.38・3.40）
    **B1：外れ**（床の 30 倍以上の差を持つ比は R_0〜R_8。最後の 2 つ 3.54・3.69〔線：両方 3.70 以上〕、R_1〜R_3 の平均 3.51）
    見込み 4 本：当たり 0、外れ 4（A1・B1・C1・M1）。**(b)・(c) が続けて外れたので、順 60 はここで止めた**（B の決まり）。足した切り分けは無い。
"""

from __future__ import annotations

import importlib.util
import os
import sys
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
_sp = importlib.util.spec_from_file_location("m57", os.path.join(_here, "482_57_switch_time.py"))
M57 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(M57)
from _template import entry3, time_phase_table  # noqa: E402

M54, M = M57.M54, M57.M
UX, UY, W, T_PER, M0 = M.UX, M.UY, M.W, M.T_PER, M.M0
A_STAR = M57.A_STAR
REG = ("重い相の内部", "帯", "軽い相の内部")

PRED = {
    "A1 密度比への依り方（順 60 の (a)）": {
        "線": "N = 64・P1c・F（δ = T/(148·256)）・t = T/4・a = 0・重い相の内部：k = 2・3・4 の比で、R(密度比 10) ≥ R(100) − 0.05 ≥ R(1000) − 0.10、かつ R(10) − R(1000) ≥ 0.15。重なる α（0・0.5・1）は記録だけ",
        "見積もり": "順 53 の記録（t = T）：N = 32 で 3.74・3.56・3.45（密度比 10・100・1000 の 1 つ目の比）、N = 64 で 3.41・3.12・3.02：密度比 1 桁あたり 0.1〜0.3 下がる。密度比 1 は 4.00",
        "感度": "S1 感度",
        "時刻": "t = T/4。a = 0：終わりに界面が面の上。a*（面からずれた例）も同じ表に出し、線は a = 0 で読む（記録と同じ配置）。a* で向きが逆なら、そう書く",
    },
    "B1 刻みを k = 10 まで（順 60 の (b)）": {
        "線": "N = 64・密度比 1000・a = 0・δ = T/(148·1024)・重い相の内部：差が床の 30 倍以上である比のうち、最後の 2 つが両方 3.70 以上、かつ、その平均が R_1〜R_3 の平均 + 0.10 以上（＝ 4 に向かう）。a*・N = 128（k = 8 まで）は記録だけ",
        "見積もり": "順 57 の記録：N = 64 で 3.53・3.49・3.63・3.57・3.80（k = 6 まで）、N = 128 で 3.17 → 3.39（k = 7 まで）と上がる。密度比 10 は C ≈ 0.1〜0.03 で 3.9 に届く（順 55）：密度比 1000 で同じ C·r なら k ≈ 9〜10。床：差は k = 9 → 10 で 4e-10 程度の見込み、丸めは 1e-12 程度（道具の行で測る）",
        "感度": "S1 感度",
        "時刻": "t = T/4。a = 0：面の上。a*：面からずれた例（記録だけ。向きが違えば書く）",
    },
    "C1 質量の履歴をなめらかにする対照（順 60 の (c)）": {
        "線": "N = 64・密度比 1000・k = 0〜6・重い相の内部：密度を幅 1 セルの箱でならした形（κ = 1）の R_1〜R_4 の平均が、a = 0 と a* のどちらでも、3.75 以上、かつ、ならさない形の平均 + 0.15 以上。形を R2c に替えた行・粘度を 0.1 倍にした行は記録だけ",
        "見積もり": "D の見立て：残りの項は、切れるセルの質量が時間についてなめらかでない事（係数を取る時刻）から来る。格子にそろった界面では、κ = 1 で 1.88〜2.41 → 3.70〜3.78（順 55 の記録）。斜めでは元が 3.5〜3.8 なので、3.8〜3.95 を見込む。ならさない形の平均は 3.62（a = 0。順 54 の記録）",
        "感度": "S1 感度",
        "時刻": "t = T/4。a = 0：面の上、a*：面からずれた例。両方で同じ線",
    },
    "M1 合わせた形（順 61）": {
        "線": "密度比 1000・P1c・t = T・k = 0〜3・輸送 (\"MA\",)：N = 64・128、a = 0・a*、重い相の内部と帯で、比 R_0・R_1 が全て 2.8 以上、かつ d_0(MA) ÷ d_0(KA1) が 0.7 以下",
        "見積もり": "運ぶ値の時刻の分は中点の形で τ²（単相で 4.00）、集合の時刻の分は重みの時間平均で 0.008 倍（順 57）。残るのは、理想の形の残り（比 3.0〜3.5）と、中点の形の τ² の分（比 4）。記録：KA1 の d_0 = 1.97e-4（N = 64）・1.22e-4（128）、MID だけ 9.7e-5・4.7e-5、理想の形 2.9e-5・2.6e-5 → MA は 3e-5〜6e-5",
        "感度": "S1 感度",
        "時刻": "t = T。a = 0：面の上（試作の読みと同じ）、a*：面からずれた例。両方で同じ線",
    },
}


class L60(M57.L57):
    def __init__(self, N, ratio, a=0.0, kf=6, kappa=0.0, mu=M.MU, fix=True):
        super().__init__(N, ratio, a, kf, "D", fix)
        self.kappa = float(kappa)
        self._off = ((np.arange(8) + 0.5) / 8 - 0.5) * self.kappa * self.h if kappa > 0 else None
        if mu != M.MU:
            self.K = self.K * (mu / M.MU)
            self.mu = mu
        self.wmode = "avg"

    def cell_rho(self, d):
        if self._off is None:
            return super().cell_rho(d)
        return np.mean([M.Lattice.cell_rho(self, d + s) for s in self._off], axis=0)

    def flux_x(self, d, dz):
        if self._off is None:
            return super().flux_x(d, dz)
        return np.mean([M.Lattice.flux_x(self, d + s, dz) for s in self._off], axis=0)

    def flux_y(self, d, dz):
        if self._off is None:
            return super().flux_y(d, dz)
        return np.mean([M.Lattice.flux_y(self, d + s, dz) for s in self._off], axis=0)

    def weights(self, d, tau, nq=64):
        if self.wmode == "start":
            return self.inter(d)
        if self.wmode == "one":
            return np.ones((4, self.N))
        return np.mean([self.inter(d + (j + 0.5) / nq * W * tau) for j in range(nq)], axis=0)

    def _sweep_ma(self, u, v, d, tau, axis, w):
        C, dz, sig, Pu, Pv = self._fluxes(d, tau, axis)
        _, _, _, Puh, Pvh = self._fluxes(d, 0.5 * tau, axis)
        mu0, mv0 = self.face_rho(self.cell_rho(d))
        out = []
        for q, Pq, m0, Ph, wq in ((u, Pu, mu0, Puh, w[0 if sig == 1 else 1]), (v, Pv, mv0, Pvh, w[2 if sig == 1 else 3])):
            qG, qU = np.roll(q, sig), np.roll(q, 2 * sig)
            c0 = qG + wq * (2.0 * (q - qG) + (qG - qU)) / 6.0
            Poh = np.roll(Ph, -sig)
            qt = (m0 * q - Poh * np.roll(c0, -sig) + Ph * c0) / (m0 - Poh + Ph)
            tG, tU = np.roll(qt, sig), np.roll(qt, 2 * sig)
            c_in = tG + wq * (2.0 * (qt - tG) + (tG - tU)) / 6.0
            Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
            out.append((m0 * q - Po * c_out + Pq * c_in) / (m0 - Po + Pq))
        return out[0], out[1], d + dz

    def transport(self, u, v, d, tau, mode):
        if isinstance(mode, tuple) and mode[0] in ("MA", "MS"):
            if mode[0] == "MS":
                w = self.inter(d)
            else:
                w = self.weights(d, tau)
            order = (0, 1) if self.count % 2 == 0 else (1, 0)
            self.count += 1
            for axis in order:
                u, v, d = self._sweep_ma(u, v, d, tau, axis, w)
            return u, v, d
        return super().transport(u, v, d, tau, mode)


def job(args):
    """1 本。戻り値：(引数, 場, 領域)。args = (N, 密度比, a, k, 輸送, 読む時刻 ÷ T, kf, κ, μ, 形, 始めの場の乱れ)"""
    N, ratio, a, k, mode, frac, kf, kappa, mu, form, pert = args
    L = L60(N, ratio, a, kf, kappa, mu)
    x0 = L.initial(ratio)
    if pert:
        x0 = x0 * (1.0 + pert * np.random.default_rng(11).normal(size=x0.size))
    x, d = L.run(form, k, mode, x0, frac)
    reg = L.regions(d)
    return args, x, reg


def runs(specs, nproc=8):
    with Pool(nproc) as pool:
        return {r[0]: (r[1], r[2]) for r in pool.map(job, specs, chunksize=1)}


def rms(v, mk):
    return float(np.sqrt(np.mean(v[mk] ** 2))) if mk.any() else float("nan")


def succ(R, base, ks, region):
    """base：k を除いた引数（k の位置に None）。"""
    xs = [R[base[:3] + (k,) + base[4:]] for k in ks]
    mk = xs[0][1][region]
    return [rms(xs[i][0] - xs[i + 1][0], mk) for i in range(len(ks) - 1)]


def ratios(d):
    return [d[i] / d[i + 1] if d[i + 1] > 0 else float("inf") for i in range(len(d) - 1)]


def _f(d):
    return "・".join("%.2e" % x for x in d)


def _r(d):
    return "・".join("%.2f" % x for x in d)


def spec(N, ratio, a, k, mode, frac, kf=6, kappa=0.0, mu=M.MU, form="P1c", pert=0.0):
    return (N, ratio, a, k, mode, frac, kf, kappa, mu, form, pert)


def bounds_row(wmode, N=32, ratio=1000.0):
    """[0, 1] の乱数の場を 1 ステップ運んだ後、全ての面の重みが 0 の制御体積の、[0, 1] からのはみ出しの最大。切れているセルに接する制御体積が、その中に在るか。"""
    L = L60(N, ratio, A_STAR)
    L.wmode = wmode
    rng = np.random.default_rng(7)
    tau = T_PER / M0
    d, worst, covered = A_STAR * L.h, 0.0, True
    for _ in range(148):
        w = np.mean([L.inter(d + (j + 0.5) / 64 * W * tau) for j in range(64)], axis=0)       # 時間平均の重み（読みの集合は、どの wmode でも同じ）
        u, v = rng.uniform(0, 1, N), rng.uniform(0, 1, N)
        L.count = 0
        u1, v1, d1 = L.transport(u, v, d, tau, ("MA",))
        rc0, rc1 = L.cell_rho(d), L.cell_rho(d1)
        cut = ((rc0 < L.r1 - 1e-9) & (rc0 > L.r2 + 1e-9)) | ((rc1 < L.r1 - 1e-9) & (rc1 > L.r2 + 1e-9))      # 始めか終わりの配置で切れているセル
        for q1, (i1, i2), nb in ((u1, (0, 1), 1), (v1, (2, 3), 2)):
            pure = np.ones(N, bool)
            for row, sig in zip((w[i1], w[i2]), (1, 2)):
                pure &= (row == 0.0) & (np.roll(row, -sig) == 0.0)
            if pure.any():
                worst = max(worst, float(max(q1[pure].max() - 1.0, -q1[pure].min())))
            touch = cut | np.roll(cut, nb)                                   # その面の制御体積が、切れているセルに接する
            covered &= bool((pure | ~touch).all())
        d = d1
    return worst, covered


def tools():
    ok = {}
    L4 = M54.L54(32, 1000.0)
    x0 = L4.initial(1000.0)
    xa, _ = L4.run("P1c", 1, "MID", x0, 0.125)
    Lb = L60(32, 1000.0, 0.0, 6, 0.0, M.MU, False)
    xb, _ = Lb.run("P1c", 1, ("MS",), Lb.initial(1000.0), 0.125)
    Lc, Ld = L60(32, 1000.0, A_STAR), M57.L57(32, 1000.0, A_STAR)
    xc, _ = Lc.run("P1c", 1, ("F",), Lc.initial(1000.0), 0.125)
    xd, _ = Ld.run("P1c", 1, ("F",), Ld.initial(1000.0), 0.125)
    w1 = max(float(np.abs(xa - xb).max()), float(np.abs(xc - xd).max()))
    ok["T1"] = w1 <= 1e-13
    print("(T1) (\"MS\",) と順 54 の MID、L60 と L57 の差の最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    worst = 0.0
    rng = np.random.default_rng(3)
    for kappa, mode in ((0.0, ("MA",)), (1.0, ("MA",)), (1.0, ("F",)), (1.0, "KA1")):
        L = L60(32, 1000.0, A_STAR, 6, kappa)
        d, tau = A_STAR * L.h, T_PER / (M0 * 4)
        for _ in range(10):
            q = rng.uniform(0, 1, (2, 32))
            mu0, mv0 = L.face_rho(L.cell_rho(d))
            u1, v1, d1 = L.transport(q[0], q[1], d, tau, mode)
            mu1, mv1 = L.face_rho(L.cell_rho(d1))
            one = np.ones(32)
            u2, v2, _ = L.transport(one, one, d, tau, mode)
            worst = max(worst, abs(float((mu1 * u1).sum() - (mu0 * q[0]).sum())), abs(float((mv1 * v1).sum() - (mv0 * q[1]).sum())), float(np.abs(u2 - 1).max()), float(np.abs(v2 - 1).max()))
            d = d1
    ok["T2"] = worst <= 1e-12
    print("(T2) (\"MA\",)・κ = 1 の輸送：一様な場と運動量の食い違いの最大 %.1e  %s" % (worst, "当たり" if ok["T2"] else "外れ"))
    R = runs([spec(32, 1.0, 0.0, k, m, 0.25, kf) for k in range(4) for m, kf in ((("MA",), 6), (("F",), 10), ("KA1", 6))])
    r3 = [ratios(succ(R, spec(32, 1.0, 0.0, None, m, 0.25, kf), range(4), "全て")) for m, kf in ((("MA",), 6), (("F",), 10), ("KA1", 6))]
    ok["T3"] = all(3.8 <= x <= 4.2 for x in r3[0] + r3[1])
    ok["S1 感度"] = all(x <= 3.0 for x in r3[2])
    print("(T3) 密度比 1：(\"MA\",) の比 %s、F（δ = T/(148·1024)）の比 %s  %s" % (_r(r3[0]), _r(r3[1]), "当たり" if ok["T3"] else "外れ"))
    print("(S1 感度) 輸送を KA1 に替えた時の比 %s  %s" % (_r(r3[2]), "当たり" if ok["S1 感度"] else "外れ"))
    b_avg, cov = bounds_row("avg")
    b_one, _ = bounds_row("one")
    ok["T4"] = b_avg <= 1e-12 and cov
    ok["S2 感度"] = b_one >= 1e-6
    print("(T4) 重みが全て 0 の制御体積のはみ出しの最大 %.1e、切れているセルに接する制御体積が全てその中 = %s  %s" % (b_avg, cov, "当たり" if ok["T4"] else "外れ"))
    print("(S2 感度) 重みを全て 1 にした時のはみ出し %.1e  %s" % (b_one, "当たり" if ok["S2 感度"] else "外れ"))
    S = [spec(32, 1000.0, a, 1, m, 0.125, kf, kap, mu, form) for a in (0.0, A_STAR) for m, kf, kap, mu, form in (
        (("F",), 8, 0.0, M.MU, "P1c"), (("F",), 6, 1.0, M.MU, "P1c"), (("F",), 6, 0.0, 0.1 * M.MU, "P1c"), (("F",), 6, 0.0, M.MU, "R2c"), (("MA",), 6, 0.0, M.MU, "P1c"), ("MID", 6, 0.0, M.MU, "P1c"))]
    fin = all(bool(np.isfinite(v[0]).all()) for v in runs(S).values())
    ok["T5"] = fin
    print("(T5) 通し：有限 %s  %s" % (fin, "当たり" if fin else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def part_a():
    ks = tuple(range(9))
    time_phase_table((("N = 64・a = 0・t = T/4", 0.0, 64 / 148.0, 37), ("N = 64・a*・t = T/4", A_STAR, 64 / 148.0, 37)))
    R = runs([spec(64, r, a, k, ("F",), 0.25, 8) for r in (10.0, 100.0, 1000.0) for a in (0.0, A_STAR) for k in ks])
    tab = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        for r in (10.0, 100.0, 1000.0):
            d = succ(R, spec(64, r, a, None, ("F",), 0.25, 8), ks, "重い相の内部")
            db = succ(R, spec(64, r, a, None, ("F",), 0.25, 8), ks, "帯")
            tab[(nm, r)] = ratios(d)
            print("(A) %s・密度比 %g：重い相の内部 差 %s（比 %s） ｜ 帯の比 %s" % (nm, r, _f(d), _r(ratios(d)), _r(ratios(db))))
    t = tab
    hit = all(t[("a = 0", 10.0)][k] >= t[("a = 0", 100.0)][k] - 0.05 and t[("a = 0", 100.0)][k] >= t[("a = 0", 1000.0)][k] - 0.10 and t[("a = 0", 10.0)][k] - t[("a = 0", 1000.0)][k] >= 0.15 for k in (2, 3, 4))
    # 重なり（記録だけ）：R を log2(C r^α) の関数として、密度比 1000 の曲線に、10・100 の曲線を 1 次の補間で重ねた時の、差の絶対値の平均
    for nm in ("a = 0", "a*"):
        msg = []
        for alpha in (0.0, 0.5, 1.0):
            x0 = np.array([-(k + 0.5) + alpha * np.log2(1000.0) for k in range(7)])
            y0 = np.array(t[(nm, 1000.0)])
            err = []
            for r in (10.0, 100.0):
                x = np.array([-(k + 0.5) + alpha * np.log2(r) for k in range(7)])
                y = np.array(t[(nm, r)])
                sel = (x >= x0.min()) & (x <= x0.max())
                if sel.any():
                    err += list(np.abs(y[sel] - np.interp(x[sel], x0[::-1], y0[::-1])))
            msg.append("α = %.1f：%.3f（点 %d）" % (alpha, float(np.mean(err)) if err else float("nan"), len(err)))
        print("    重なり（%s、記録だけ）：%s" % (nm, "、".join(msg)))
    print("    A1 密度比への依り方：%s" % ("当たり" if hit else "外れ"))


def part_b():
    ks = tuple(range(11))
    S = [spec(64, 1000.0, a, k, ("F",), 0.25, 10) for a in (0.0, A_STAR) for k in ks]
    S += [spec(64, 1000.0, 0.0, k, ("F",), 0.25, 10, pert=1e-15) for k in (8, 10)]
    S += [spec(128, 1000.0, 0.0, k, ("F",), 0.25, 8) for k in range(9)]
    S.sort(key=lambda s: -s[3] - (2 if s[0] == 128 else 0))
    R = runs(S, 10)
    floor = {}
    for k in (8, 10):
        x, reg = R[spec(64, 1000.0, 0.0, k, ("F",), 0.25, 10)]
        xp, _ = R[spec(64, 1000.0, 0.0, k, ("F",), 0.25, 10, pert=1e-15)]
        floor[k] = rms(x - xp, reg["重い相の内部"])
    print("(B) 床（始めの場に相対 1e-15 の乱れ。重い相の内部の差）：k = 8 で %.1e、k = 10 で %.1e" % (floor[8], floor[10]))
    fl = max(floor.values())
    out = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        d = succ(R, spec(64, 1000.0, a, None, ("F",), 0.25, 10), ks, "重い相の内部")
        db = succ(R, spec(64, 1000.0, a, None, ("F",), 0.25, 10), ks, "帯")
        out[nm] = d
        print("(B) N = 64・%s：重い相の内部 差 %s（比 %s） ｜ 帯 差 %s（比 %s）" % (nm, _f(d), _r(ratios(d)), _f(db), _r(ratios(db))))
    d8 = succ(R, spec(128, 1000.0, 0.0, None, ("F",), 0.25, 8), range(9), "重い相の内部")
    print("(B) N = 128・a = 0（記録だけ）：重い相の内部 差 %s（比 %s）" % (_f(d8), _r(ratios(d8))))
    d = out["a = 0"]
    Rr = ratios(d)
    good = [i for i in range(len(Rr)) if d[i + 1] >= 30.0 * fl]
    last = [Rr[i] for i in good[-2:]]
    hit = len(last) == 2 and all(x >= 3.70 for x in last) and float(np.mean(last)) >= float(np.mean(Rr[1:4])) + 0.10
    print("    B1：床の 30 倍以上の差を持つ比は R_0〜R_%d。最後の 2 つ %s、R_1〜R_3 の平均 %.2f  %s" % (good[-1] if good else -1, _r(last), float(np.mean(Rr[1:4])), "当たり" if hit else "外れ"))


def part_c():
    ks = tuple(range(7))
    var = (("ならさない（P1c）", 0.0, M.MU, "P1c"), ("κ = 1", 1.0, M.MU, "P1c"), ("形 R2c〔記録だけ〕", 0.0, M.MU, "R2c"), ("粘度 0.1 倍〔記録だけ〕", 0.0, 0.1 * M.MU, "P1c"))
    R = runs([spec(64, 1000.0, a, k, ("F",), 0.25, 6, kap, mu, form) for a in (0.0, A_STAR) for k in ks for _, kap, mu, form in var])
    mean = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        for name, kap, mu, form in var:
            d = succ(R, spec(64, 1000.0, a, None, ("F",), 0.25, 6, kap, mu, form), ks, "重い相の内部")
            db = succ(R, spec(64, 1000.0, a, None, ("F",), 0.25, 6, kap, mu, form), ks, "帯")
            mean[(nm, name)] = float(np.mean(ratios(d)[1:5]))
            print("(C) %s・%s：重い相の内部 差 %s（比 %s、R_1〜R_4 の平均 %.2f） ｜ 帯の比 %s" % (nm, name, _f(d), _r(ratios(d)), mean[(nm, name)], _r(ratios(db))))
    hit = all(mean[(nm, "κ = 1")] >= 3.75 and mean[(nm, "κ = 1")] >= mean[(nm, "ならさない（P1c）")] + 0.15 for nm in ("a = 0", "a*"))
    print("    C1 質量の履歴をなめらかにする対照：%s" % ("当たり" if hit else "外れ"))


def part_m():
    ks = (0, 1, 2, 3)
    modes = ((("MA",), "MA"), (("F",), "F"), ("KA1", "KA1"), ("MID", "MID"))
    R = runs([spec(N, 1000.0, a, k, m, 1.0) for N in (64, 128) for a in (0.0, A_STAR) for k in ks for m, _ in modes], 10)
    hit = True
    for N in (64, 128):
        for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
            for reg in ("重い相の内部", "帯"):
                dd = {name: succ(R, spec(N, 1000.0, a, None, m, 1.0), ks, reg) for m, name in modes}
                print("(M) N = %d・%s・%s：%s ｜ d_0(MA) ÷ d_0(KA1) = %.2f、d_0(MA) ÷ d_0(F) = %.2f" % (
                    N, nm, reg, " ｜ ".join("%s 差 %s（比 %s）" % (name, _f(dd[name]), _r(ratios(dd[name]))) for _, name in modes), dd["MA"][0] / dd["KA1"][0], dd["MA"][0] / dd["F"][0]))
                hit &= all(x >= 2.8 for x in ratios(dd["MA"])) and dd["MA"][0] / dd["KA1"][0] <= 0.7
        sys.stdout.flush()
    print("    M1 合わせた形：%s" % ("当たり" if hit else "外れ"))


def main():
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "A"
    {"A": part_a, "B": part_b, "C": part_c, "M": part_m}[part]()


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
