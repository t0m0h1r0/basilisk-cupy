"""#482 順 73：実際の力の関数（`gravity_force`・`tension_force`）を読んだ、復元力の線形化 ―― 新旧の界面の重み（C の θ）と、その 1 ステップへの効き方。
門つき（`_template.entry3`）。**試作のコードは、読む・呼ぶだけ（書き換えない）。既にある方式の解析で、新しい候補は出さない。未監修。**

読んだコード（本文は #518 の 35 節）
  `prototypes/mac_v3/s1v3.py` の `step`：38 行（予測の力 `_Fs(t + 0.5 dt, f, None)`）、49・52 行（補正の 2 段の力 `_Fs(·, f1, f)`）、39・50・53 行（段の解き）。
  `prototypes/mac_v3/gravity.py`：`gravity_force` 114〜141 行（139 行：`F = −[(ρΦ)_R − (ρΦ)_L]/h + Φ_Γ,面 (ρ_R − ρ_L)/h`、ρ は渡された `f`＝補正では f^{n+1}）、
    `phi_bar` 105〜111 行（新旧の両方が値を持つセルは平均、新しい方だけが持つセルは新しい値、古い方だけの値は使わない）、`_face_value` 100〜102 行、`interface_potential` 52〜65 行。
  `prototypes/mac_v3/surface.py`：`tension_force` 31〜51 行（45・49 行：`F = (σκ)_面 (f_R − f_L)/h`、`f` は渡された物＝補正では f^{n+1}。34〜37 行：`σκ` は `phi_bar(σκ(f), σκ(f_old))`）。
  `basilisk_cupy/interface/heights.py`：`position` 192〜217 行・`interfacial` 151〜161 行（値を持つのは、混ざったセルと、反対の相の純セルに接する純セルだけ）。
  `prototypes/mac_v2/tp.py` の `StageSolver.solve` 267〜（281 行：力は `V F` として連成の段に入る。圧力の勾配は `g.grad`）。`prototypes/mac_v3/grid3.py` の `grad` 96〜103 行・`face_mass` 82〜90 行。

式（35.1 節）
  補正の力は `F = −G_h q + ψ̄ G_h χ(f¹)`（重力：ψ = Φ_Γ、χ = ρ、q = ρΦ。表面張力：ψ = σκ、χ = f、q = 0。ψ̄ = 新旧の平均）。つり合いの配置では ψ₀ が界面の上で定数。
  そのまわりの 1 次の変化は `δF = δψ̄ G_h χ₀ + ψ₀ G_h δχ(f¹) − G_h δq`。**後ろの 2 つは離散の勾配で、連成の段の圧力に吸われる**（力は `V F`、圧力は `−V G p` で同じ `G`）。
  したがって、射影した後の復元力は「ポテンシャルの変化」の道だけで、新しい界面の重みは θ = ½。例外は、(E1) 新しく界面のセルになったセル（`phi_bar` が新しい値だけ：θ = 1）、(E2) つり合いでない基の状態（ψ₀ が定数でない：`G_h δχ(f¹)` の道が残る）。
  (η, w) の模型（34 節）に θ を入れた行列：`[[1 − y²/2, y], [−y(1 − θy²/2), 1 − θy²]]`。行列式 `1 + (½ − θ)y²`、跡 `2 − (½ + θ)y²`。実の固有値が −1 を切る限りは `y² = 2/θ`。
  事象の減衰（仮定：界面がセルの面を切る位相が、列ごとに一様にばらつく）：1 つのモード `η_i = a c_i`（c_i = cos）で、切る列だけ θ = 1 になると、`ẇ` に `−(4/(3π)) (Ωτ)² w|w|/h` が足される。
    振幅 A の 1 周期あたりの減衰の割合は `(32/(9π)) (Ωτ)² (A/h)`。

2 段の実行
  1 段目 `--tools`
    (T1) 密な行列で作った射影：`g.div`・`g.grad`・`g.face_mass` を呼んで作る。乱数の場を射影した後の発散 ≤ 1e-10、もう一度射影しても変わらない（1e-10）、試作の `g.project`（許容 1e-11）との差 ≤ 1e-6。
    (T2) 答えの分かっている行：平らな界面を一様にずらした組 (f¹, f⁰)（ずれ 0.3h、同じセルの中）で、重力（"hf"）・表面張力（"hf"）の射影した加速度が 0（≤ 1e-9 × 力の大きさ ÷ 密度）。
    (T3) (η, w) の行列（θ つき）：段を順に計算した値と、閉じた式の行列・行列式・跡の差 ≤ 1e-13。C の走査の値（#518 の C 7363854068：y = 0.5 で θ = 0・0.25・0.75・1 の固有値の絶対値 1.061・1.031・0.968・0.935、限界 θ = 0.75 で 1.64、θ = 1 で 1.41）と 2e-3 以内。
    (S1 感度) θ を測る物差し：予測の段の呼び方（`f_old = None`）に同じ物差しを当てると θ = 1（± 1e-6）。物差しが ½ と 1 を見分ける。
    (S2 感度) 力の式の照合の物差し：列が面を切らない有限のずれ（0.15h）で、実際の力と「平均の決まり」の差 ≤ 1e-10（相対）、「新しい値だけの決まり」との差 ≥ 1e-3。決まりの違いを見分ける。
    (S3 感度) 事象の減衰の模型：事象を切る（全ての列で θ = ½）と 1 周期の減衰が 0（≤ 1e-10）、全ての列で θ = 1 にすると 1 ステップの固有値の絶対値が √(1 − y²/2)（1e-10）。
  2 段目（引数なし）：見込みは PRED の 7 本。

    (S4 感度)〔F1・F4 の外れの後に足した〕分解の照合の物差し：位相 0.5 で、落とされた相方の項 ≤ 1e-6・ポテンシャルの道だけで R_both と合う（1e-6）。位相 0.2 で、項の符号を逆にした和は 0.1 以上ずれる。
  2 段目の後の切り分け `--diag`：見込み F1w・F1p・F4b（F1・F4 が外れた後に、原因の見立てを固定してから流す）。`--drop64`：滴の N = 64 の行（長いので別の命令）。

1 段目の実行の記録（コミット a53f83c。`--tools` を単独の命令で、終了の値 0。1 回で全て当たり）
    (T1) 密な射影：発散 4.0e-12、2 度目の射影との差 2.1e-12、試作の g.project との差 2.1e-12  当たり
    (T2) 平らな界面の一様なずれ：射影した加速度の最大 1.5e-11  当たり
    (T3) θ つきの行列：閉じた式との差 4.4e-16、C の走査の値との差（固有値）4.1e-04、（限界）7.0e-03  当たり
    (S1 感度) θ の物差し：予測の呼び方 1.000000、補正の呼び方 0.500000  当たり
    (S2 感度) 切らないずれ（切った列 0）：実際の力と「平均」の差 4.3e-15、「新しい値だけ」との差 5.2e-02  当たり
    (S3 感度) 事象の模型：事象なし 1.000000、全て θ = 1 の 1 ステップ 0.99749687（式 0.99749687）、1 周期 0.85448（式 0.85394）  当たり
2 段目の実行の記録（コミット a53f83c。1 回目は、滴の N = 64 の行の途中で時間切れ〔115 秒〕：F1〜F3 と F4 の N = 32 まで）
    (F1 重力) **外れ**：位相 0.5 の 4 組は θ = 0.500000・式との差 5.5e-09〜1.5e-07。位相 0.2・0.8 の 8 組は θ = 0.539〜0.614、式との差 0.19〜0.61（加法性は 1.1e-08 以下で成り立つ）。
        原因の切り分け（力の成分を、実際の値と式で比べた）：x が周期の時、`gravity_force` の x 成分は 0（gravity.py 133〜134 行）。縦の成分は式と 8e-11 で合う。
        式の前提「力は 2 成分とも、跳びの形」が、周期の軸では成り立たない。読み落としは D（133〜134 行は読んでいたが、式に入れなかった）。
    (F2 表面張力) 当たり：12 組の全てで θ = 0.500000、加法性 7.1e-09 以下、式との差 1.5e-08 以下。
    (F3) 当たり：切った列 2／16。実際の力と「セルごとの決まり」の差 5.0e-15。切った列の縦の面で (実際 − 全て平均) ÷ ((Φ¹ − Φ⁰)/2 × Δρ/h) は [1.0000, 1.0000]（4 面）。切らない列での差 3.3e-15。
    (F4) **外れ（線の後ろ半分）**：N = 32、m = 2・3・4 で θ = 0.50167・0.50047・0.50016（|θ − ½| ≤ 0.1 は満たす）。‖R_new − R_old‖/‖R_both‖ = 4.1e-03・1.6e-03・7.4e-04。
        基の曲率のばらつき 3.5e-03。しかし (R_new − R_old) と「σκ₀ G δf の道」の差は 1.4・2.5・3.3（相対）：ずれの出所は、その道だけではない。
    (B1) 当たり：θ = 0・0.25・0.75・1 で、T = 2π の振幅の比 − 1 は、刻みを半分にした比 1.93〜2.08、式 (½ − θ)Ω²τT/2 との比 0.98〜1.02。θ = ½ は 2.8e-14 以下。
    (B2) 当たり：限界 y = 2.0000・1.6330・1.4142（θ = 0.5・0.75・1）。
    (E2) 当たり：Ωτ = 0.05・A/h = 4：減衰 1.1202e-02（式との比 0.990）、0.05・16：4.3309e-02（0.957）、0.10・4：4.3373e-02（0.958）、0.10・16：1.3205e-01（0.729）。
    (表 1) A/h = 0.3 は減衰 0（どの列も面を切らない）。A/h = 1・2 は式との比 0.99〜1.05。
    (表 2) d/Ω = 0.05・y = 0.10／0.25／0.50：θ = 0.5・0.55・0.75・1.0 → +0.0004・−0.0152・−0.0753・−0.1454 ／ +0.0025・−0.0362・−0.1776・−0.3274 ／ +0.0098・−0.0668・−0.3265・−0.5632
            d/Ω = 0.30・y = 0.10／0.25／0.50：+0.0023・−0.0135・−0.0743・−0.1453 ／ +0.0147・−0.0249・−0.1694・−0.3222 ／ +0.0597・−0.0214・−0.2955・−0.5445
切り分け `--diag` の記録（コミット 8d1aa36。道具の行 7 本は 1 回で全て当たり。見込み 3 本とも当たり）
    (F1w) 12 組の全てで θ = 0.500000、加法性 1.0e-08 以下、式との差 3.0e-07 以下。
    (F1p) 12 組：位置 0.2・0.8 の 8 組で、(R_new − R_old) と項の差（相対）1.0e-06 以下、ポテンシャルの道 + 項 と R_both の差 1.9e-07 以下。‖R_new − R_old‖/‖R_both‖ = 0.186〜0.611。
          位置 0.5 の 4 組は、項も (R_new − R_old) も R_both の 1.5e-07 以下。
    (F4b) N = 32、m = 2・3・4：G δf の道 5.53e-03・3.35e-03・1.98e-03、質量の道 5.65e-03・4.01e-03・2.41e-03（÷ ‖R_both‖）、和と (R_new − R_old) の差（相対）1.80e-05・3.54e-04・3.19e-06。
          基の配置の射影した加速度のノルム 1.04e-01（離散の滴は、厳密なつり合いでない）。
`--drop64` の記録（コミット 8d1aa36。580 秒で時間切れ：m = 2・3 まで）
    N = 64・m = 2：θ = 0.50032、(R_new − R_old) と 2 つの道の和の差 5.35e-04、‖R_new − R_old‖/‖R_both‖ 1.13e-03、基の曲率のばらつき 7.35e-04
    N = 64・m = 3：θ = 0.50010、同 4.64e-03、4.60e-04
`--norms` の記録（コミット 103bfb1。測るだけ）：d = 0。θ・y：固有値の絶対値の最大 ｜ 冪のノルムの最大 ｜ 数値域の半径
    θ = 0.50：y = 0.25・0.50・1.00 → 1.000000｜1.0079｜1.0000、1.000000｜1.0328｜1.0005、1.000000｜1.1328｜1.0104
    θ = 0.55：0.998436｜1.0028｜0.9985、0.993730｜1.0198｜0.9944、0.974679｜1.1244｜0.9877
    θ = 0.75：0.992157｜1.0005｜0.9927、0.968246｜1.0081｜0.9715、0.866025｜1.1202｜0.9014
    θ = 1.00：0.984251｜1.0005｜0.9864、0.935414｜1.0079｜0.9460、0.707107｜1.1441｜0.8018
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from _template import entry3  # noqa: E402

GAM = 1.0 - 1.0 / math.sqrt(2.0)

PRED = {
    "F1 重力（hf）：平らな界面のまわりの線形の応答で、新しい界面の重みは ½": {
        "線": "N = 16、密度比 10・1000、界面のセルの中の位相 0.2・0.5・0.8、波数 m = 1・3 の 12 組の全てで：θ ∈ [0.4999, 0.5001]、R_new + R_old = R_both（相対 1e-5）、"
              "式の応答（δΦ̄_Γ G ρ₀ だけ）と実際の応答 R_both の差 ≤ 1e-4（相対、面の質量のノルム）、G δρ の道だけの射影 ≤ 1e-8（相対）",
        "見積もり": "35.1 節の式：ψ₀ G_h δρ(f¹) と −G_h δ(ρΦ) は離散の勾配で、同じ G の圧力に吸われる。残りは δψ̄ = ½(δη¹ + δη⁰)。高さ関数は、列ごとの高さを厳密に返す（平らな界面のまわり）",
        "感度": "S1 感度",
        "時刻": "該当しない：1 つの配置での、力の関数の 1 次の応答（時刻の比べは無い）",
    },
    "F2 表面張力（hf）：平らな界面のまわりの線形の応答で、新しい界面の重みは ½": {
        "線": "N = 16、密度比 10・1000、位相 0.2・0.5・0.8、波数 m = 1・3 の 12 組の全てで：θ ∈ [0.4999, 0.5001]、R_new + R_old = R_both（相対 1e-5）、"
              "式の応答（δ(σκ̄) G f₀、δκ_i = −(δη_{i+1} − 2δη_i + δη_{i−1})/h²）と実際の応答の差 ≤ 1e-3（相対）",
        "見積もり": "κ₀ = 0 なので G δf の道は 1 次で 0。高さ関数の曲率は η_xx/(1 + η_x²)^{3/2} の中心差分で、1 次では 2 階の差分。符号は「重い相の凸で正」（`surface.py` の頭の注）",
        "感度": "S1 感度",
        "時刻": "該当しない：1 つの配置での 1 次の応答",
    },
    "F3 事象：1 ステップの間に界面がセルの面を切った列は、新しい値だけ（θ = 1）": {
        "線": "重力（hf）、N = 16、密度比 1000、η⁰ = (j₀ + 0.9)h + 0.3h cos、η¹ = η⁰ + 0.25h cos（m = 1）：実際の力（2 成分）と、「セルごとの決まり（新旧とも混ざったセルは平均、新しく混ざったセルは新しい値）」で"
              "手で組んだ力の差 ≤ 1e-9（相対）。切った列の数は 1 以上 N 未満。切った列の縦の面で、実際の力と「全て平均」の力の差が、(Φ_Γ¹ − Φ_Γ⁰)/2 × |Δρ|/h の [0.99, 1.01] 倍",
        "見積もり": "`phi_bar`（gravity.py 105〜111 行）と `interfacial`（heights.py 151〜161 行）：切った列では、新しい混ざったセルは古い時刻に純セルで、値を持たない",
        "感度": "S2 感度",
        "時刻": "面の上でない例：η⁰ はセルの中（位相 0.9 ± 0.3）、切る列と切らない列が混ざる。面の上の例（界面がちょうど面の上）は、この行では作らない（純セルどうしの面になり、`interfacial` の別の枝）：35.4 節の「言えない」",
    },
    "F4 滴（表面張力 hf、曲がった基の状態）：重みは ½ から少しずれる": {
        "線": "N = 32・64、R = 0.2、密度比 1000、変形 m = 2・3・4 の 6 組の全てで |θ − ½| ≤ 0.1、かつ (R_new − R_old) が「σκ₀ G δf の道の射影」と相対 0.2 以内で合う（ずれの出所がその道である事）",
        "見積もり": "離散の円の高さ関数の曲率は一定でない（相対 e_κ ~ 1e-2 と置く：値は未確認）。G δf の道 ÷ ポテンシャルの道 ~ e_κ (R/h)/(m² − 1) ~ 0.02〜0.2。その半分が θ のずれ",
        "感度": "S1 感度",
        "時刻": "該当しない：1 つの配置での 1 次の応答",
    },
    "F1w 〔F1 の外れの後に足した切り分け〕重力（hf）、x の向きも壁（Y2 の箱の形）：重みは ½": {
        "線": "`Grid3(n, False, False)`、N = 16、密度比 10・1000、位相 0.2・0.5・0.8、擾乱 cos(πmx)（m = 1・3）の 12 組の全てで：θ ∈ [0.4999, 0.5001]、式の応答（δΦ̄_Γ G ρ₀ だけ）と実際の応答の差 ≤ 1e-4",
        "見積もり": "F1 の外れの原因の見立て：`gravity_force` は周期の軸の成分を 0 にする（gravity.py 133〜134 行）ので、x が周期だと 2 つの勾配の項の x 成分が落ち、残った y 成分は勾配でなくなる。壁の軸では 2 成分とも入る（135〜139 行）：35.1 節の式の前提が成り立つ",
        "感度": "S1 感度",
        "時刻": "該当しない：1 つの配置での 1 次の応答",
    },
    "F1p 〔同〕重力（hf）、x が周期：½ からのずれは、落とされた x 成分の相方（y 成分だけ残った勾配の項。新しい界面だけ）": {
        "線": "F1 と同じ 12 組の全てで：(R_new − R_old) と、「−G_y(δρ Φ) + Φ_Γ0 G_y δρ(f¹)（y 成分だけ）」の射影の差 ≤ 1e-4（相対。位相 0.5 では両方が R_both の 1e-6 以下）、"
              "ポテンシャルの道 + この項 と R_both の差 ≤ 1e-4",
        "見積もり": "縦の面の力の 1 次の変化を手で書くと、下の面 Δρ/h[(s − ½)δη¹ + (s − 1)δη̄]、上の面 −Δρ/h[(s − ½)δη¹ + s δη̄]：(s − ½) の項が、新しい界面だけの道で、位相 0.5 で消える",
        "感度": "S4 感度",
        "時刻": "該当しない",
    },
    "F4b 〔F4 の外れの後に足した切り分け〕滴：(R_new − R_old) は、σκ₀ G δf の道と、質量の道の和": {
        "線": "N = 32、m = 2・3・4 の 3 組の全てで：(R_new − R_old) と、「σκ₀ G δf の道」+「基の力 F₀ を固定して、面の質量だけを f¹ で動かした射影の変化」の和との差 ≤ 0.05（相対）",
        "見積もり": "F4 の外れの原因の見立て：離散の円は厳密なつり合いでない（κ₀ が一定でない）ので、P_m(V F₀/m) ≠ 0 で、その質量（f¹ で取る：s1v3.py 50・53 行）への依り方が、新しい界面だけの道になる。大きさは G δf の道と同じ e_κ の程度",
        "感度": "S4 感度",
        "時刻": "該当しない",
    },
    "B1 (η, w) の模型：θ ≠ ½ は、時間の 1 次の偽の成長・減衰を作る": {
        "線": "d = 0、Ω = 1、T = 2π、τ = T/64・T/128・T/256、θ = 0・0.25・0.75・1：T での振幅の比 − 1 が、刻みを半分にすると [1.9, 2.1] 分の 1（1 次）。"
              "大きさは (½ − θ)Ω²τT/2 の [0.9, 1.1] 倍（τ = T/256）。θ = ½ は 1e-12 以下",
        "見積もり": "行列式 1 + (½ − θ)y²：|λ| = √行列式 ≈ 1 + (½ − θ)y²/2、T/τ ステップで (½ − θ)Ω²τT/2",
        "感度": "S3 感度",
        "時刻": "T = 2π（1 周期）ちょうど：τ = T/64 などで割り切れる。事象は無い模型",
    },
    "B2 安定限界は y² = 2/θ（θ ≥ ½）": {
        "線": "d = 0、θ = 0.5・0.75・1：固有値の絶対値の最大が 1 + 1e-9 を超え始める y（二分法）が √(2/θ) = 2・1.633・1.414 と 1e-3 以内",
        "見積もり": "1 + 跡 + 行列式 = 4 − 2θy² = 0",
        "感度": "S3 感度",
        "時刻": "該当しない",
    },
    "E2 事象の減衰（模型。仮定：切る位相が列ごとに一様）：1 周期あたり (32/(9π)) (Ωτ)² (A/h)": {
        "線": "列 64、Ωτ = 0.05・0.1、A/h = 4・16 の 4 組：最初の 1 周期の振幅の減衰の割合 ÷ (32/(9π))(Ωτ)²(A/h) が [0.7, 1.3]",
        "見積もり": "切る列の割合 τ|w||c_i|/h、力の誤差 −Ω²τ w c_i/2、モードへの射影 ⟨|c|³⟩/⟨c²⟩ = 8/(3π)",
        "感度": "S3 感度",
        "時刻": "1 周期（2π/Ω）に最も近いステップの数で読む（Ωτ = 0.05・0.1 では割り切れない：端数は 1 ステップ未満で、減衰の割合への効きは Ωτ の 2 乗の程度）",
    },
}


# ---------------------------------------------------------------------------------------------------------------------
# 試作の作用素を呼んで作る、密な射影
class Dense:
    def __init__(self, g):
        self.g = g
        u0, v0 = g.zeros()
        self.su, self.sv = u0.shape, v0.shape
        nu, nv, nc = u0.size, v0.size, g.n * g.n
        D = np.zeros((nc, nu + nv))
        for k in range(nu + nv):
            e = np.zeros(nu + nv)
            e[k] = 1.0
            D[:, k] = g.div(e[:nu].reshape(self.su), e[nu:].reshape(self.sv)).ravel()
        G = np.zeros((nu + nv, nc))
        for k in range(nc):
            e = np.zeros(nc)
            e[k] = 1.0
            gx, gy = g.grad(e.reshape(g.n, g.n))
            G[:, k] = np.concatenate([gx.ravel(), gy.ravel()])
        one = g.zero_walls(np.ones(self.su), np.ones(self.sv))
        self.free = np.concatenate([one[0].ravel(), one[1].ravel()])
        self.D, self.G, self.nu = D, G, nu

    def cat(self, a, b):
        return np.concatenate([np.asarray(a, float).ravel(), np.asarray(b, float).ravel()])

    def mass(self, f):
        mu, mv = self.g.face_mass(f)
        return self.cat(mu, mv)

    def project(self, a, f):
        """diag(m) の内積での、発散 0 への射影：a − (V/m) G φ。"""
        c = self.g.V / self.mass(f) * self.free
        a = a * self.free
        L = self.D @ (c[:, None] * self.G)
        phi = np.linalg.lstsq(L, self.D @ a, rcond=None)[0]
        return a - c * (self.G @ phi)

    def acc(self, f, Fu, Fv):
        """連成の段（非粘性）が力から作る加速度：射影した V F / m。"""
        return self.project(self.g.V * self.cat(Fu, Fv) / self.mass(f), f)

    def dot(self, a, b, f):
        return float((self.mass(f) * self.free * a * b).sum())


def col_fraction(n, eta):
    """列ごとの高さ eta_i（重い相 f = 1 が下）の体積率。形 (n, n)、軸 1 が y。"""
    h = 1.0 / n
    yl = np.arange(n)[None, :] * h
    return np.clip((np.asarray(eta)[:, None] - yl) / h, 0.0, 1.0)


def band_fraction(n, eta, ylow):
    """重い相の帯（下の界面は平らで ylow、上の界面は eta_i）。両方の軸が周期の箱。"""
    return col_fraction(n, eta) - col_fraction(n, np.full(n, ylow))


def grav_setup(n, ratio, xwall=False):
    from prototypes.mac_v3.grid3 import Grid3
    g = Grid3(n, not xwall, False, rho=(1.0, 1.0 / ratio))
    return g, Dense(g)


def tens_setup(n, ratio):
    from prototypes.mac_v3.grid3 import Grid3
    g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
    return g, Dense(g)


GV = (0.0, -1.0)


def grav_acc(g, dn, f1, f0):
    from prototypes.mac_v3.gravity import gravity_force
    return dn.acc(f1, *gravity_force(g, f1, GV, "hf", None, f_old=f0))


def tens_acc(g, dn, f1, f0):
    from prototypes.mac_v3.surface import tension_force
    return dn.acc(f1, *tension_force(g, f1, 1.0, "hf", None, f_old=f0))


def responses(accfun, g, dn, make, eps):
    """make(s)：擾乱の大きさ s の体積率。中心差分で、R_new（新しい方だけ動かす）・R_old・R_both。"""
    fb = make(0.0)
    fp, fm = make(eps), make(-eps)
    Rn = (accfun(g, dn, fp, fb) - accfun(g, dn, fm, fb)) / (2 * eps)
    Ro = (accfun(g, dn, fb, fp) - accfun(g, dn, fb, fm)) / (2 * eps)
    Rb = (accfun(g, dn, fp, fp) - accfun(g, dn, fm, fm)) / (2 * eps)
    return fb, Rn, Ro, Rb


def theta_of(dn, fb, Rn, Rb):
    return dn.dot(Rn, Rb, fb) / dn.dot(Rb, Rb, fb)


def rel(dn, fb, a, b):
    return math.sqrt(dn.dot(a - b, a - b, fb) / max(dn.dot(b, b, fb), 1e-300))


def grav_formula(g, dn, fb, deta, eta0):
    """式の応答：(a) ポテンシャルの道 δΦ̄_Γ G ρ₀（縦の面だけ）、(b) G δρ の道 Φ_Γ0 G δρ(f¹)。どちらも射影した加速度。"""
    n, h = g.n, g.h
    rho0 = g.rho1 * fb + g.rho2 * (1.0 - fb)
    Fu, Fv = g.zeros()
    Fv[:, 1:-1] = deta[:, None] * (rho0[:, 1:] - rho0[:, :-1]) / h
    a = dn.acc(fb, Fu, Fv)
    drho = (g.rho1 - g.rho2) * (col_fraction(n, eta0 + deta) - col_fraction(n, eta0 - deta)) / 2.0
    gx, gy = g.grad(float(eta0[0]) * drho)
    b = dn.acc(fb, gx, gy)
    # (c) 周期の軸では、力の関数がその成分を 0 にする（gravity.py 133〜134 行）：2 つの勾配の項の y 成分だけが残る
    x = (np.arange(n) + 0.5) * h
    Y = np.meshgrid(x, x, indexing="ij")[1]
    ex, ey = g.grad(float(eta0[0]) * drho - drho * Y)
    e = dn.acc(fb, 0.0 * ex, ey) if g.px else 0.0 * a
    return a, b, e


def tens_formula(g, dn, fb, deta):
    n, h = g.n, g.h
    dk = -(np.roll(deta, -1) - 2 * deta + np.roll(deta, 1)) / h ** 2
    Fu, Fv = g.zeros()
    Fv[:, :] = dk[:, None] * (fb - np.roll(fb, 1, 1)) / h
    # 下の界面（平らで、動かさない）の面には、δκ = 0：上の界面の面だけを残す
    jl = n // 4
    Fv[:, : jl + 3] = 0.0
    return dn.acc(fb, Fu, Fv)


def flat_cases():
    for ratio in (10.0, 1000.0):
        for s in (0.2, 0.5, 0.8):
            for m in (1, 3):
                yield ratio, s, m


def flat_row(kind, n, ratio, s, m, eps_rel=1e-4, xwall=False, full=False):
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    c = np.cos((1 if xwall else 2) * math.pi * m * x)
    j0 = n // 2 + 1
    eta0 = np.full(n, (j0 + s) * h)
    if kind == "g":
        g, dn = grav_setup(n, ratio, xwall)
        make = lambda e: col_fraction(n, eta0 + e * c)     # noqa: E731
        accf = grav_acc
    else:
        g, dn = tens_setup(n, ratio)
        ylow = (n // 4 + 0.5) * h
        make = lambda e: band_fraction(n, eta0 + e * c, ylow)     # noqa: E731
        accf = tens_acc
    eps = eps_rel * h
    fb, Rn, Ro, Rb = responses(accf, g, dn, make, eps)
    th = theta_of(dn, fb, Rn, Rb)
    add = rel(dn, fb, Rn + Ro, Rb)
    if kind == "g":
        a, b, e = grav_formula(g, dn, fb, eps * c, eta0)
        fm = rel(dn, fb, a / eps, Rb)
        gf = math.sqrt(dn.dot(b, b, fb) / dn.dot(a, a, fb))
        if full:
            nb = math.sqrt(dn.dot(Rb, Rb, fb))
            dif = Rn - Ro
            d_abs = math.sqrt(dn.dot(dif - e / eps, dif - e / eps, fb))
            return {"th": th, "add": add, "pot": fm, "tot": rel(dn, fb, (a + e) / eps, Rb), "wrong": rel(dn, fb, (a - e) / eps, Rb),
                    "dif_rel": d_abs / max(math.sqrt(dn.dot(dif, dif, fb)), 1e-300), "dif_abs": d_abs / nb,
                    "dif_size": math.sqrt(dn.dot(dif, dif, fb)) / nb, "e_size": math.sqrt(dn.dot(e, e, fb)) / eps / nb}
    else:
        a = tens_formula(g, dn, fb, eps * c)
        fm = rel(dn, fb, a / eps, Rb)
        gf = float("nan")
    return th, add, fm, gf


# ---------------------------------------------------------------------------------------------------------------------
# 事象：列が面を切る有限のずれ
def event_forces(n=16, ratio=1000.0, phase=0.9, amp=0.3, dlt=0.25):
    from prototypes.mac_v3.gravity import gravity_force
    g, dn = grav_setup(n, ratio)
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    c = np.cos(2 * math.pi * x)
    j0 = n // 2
    e0 = (j0 + phase) * h + amp * h * c
    e1 = e0 + dlt * h * c
    f0, f1 = col_fraction(n, e0), col_fraction(n, e1)
    Fu, Fv = gravity_force(g, f1, GV, "hf", None, f_old=f0)

    def rule(mode):
        mix1 = (f1 > 0.0) & (f1 < 1.0)
        mix0 = (f0 > 0.0) & (f0 < 1.0)
        P1 = np.where(mix1, e1[:, None], np.nan)
        P0 = np.where(mix0, e0[:, None], np.nan)
        if mode == "cell":                                   # phi_bar の決まり
            pg = np.where(mix1 & mix0, 0.5 * (P1 + P0), P1)
        elif mode == "mean":                                 # 全て平均（列の高さで）
            pg = np.where(mix1, 0.5 * (e1 + e0)[:, None], np.nan)
        else:                                                # 新しい値だけ
            pg = P1
        X, Y = np.meshgrid(x, x, indexing="ij")
        rho = g.rho1 * f1 + g.rho2 * (1.0 - f1)
        rp = rho * Y

        def fv(pl, pr):
            okl, okr = np.isfinite(pl), np.isfinite(pr)
            return np.where(okl & okr, 0.5 * (np.nan_to_num(pl) + np.nan_to_num(pr)),
                            np.where(okr, np.nan_to_num(pr), np.where(okl, np.nan_to_num(pl), 0.0)))
        Gv = np.zeros((n, n + 1))
        dr = rho[:, 1:] - rho[:, :-1]
        Gv[:, 1:-1] = -(rp[:, 1:] - rp[:, :-1]) / h + np.where(dr != 0.0, fv(pg[:, :-1], pg[:, 1:]) * dr, 0.0) / h
        return Gv                                            # 縦の成分（重力の向き）だけを手で組む
    cross = np.floor(e0 / h) != np.floor(e1 / h)
    return g, dn, e0, e1, f0, f1, Fu, Fv, rule, cross


# ---------------------------------------------------------------------------------------------------------------------
# 滴
def drop_row(n, m, ratio=1000.0, eps=2e-5):
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.interface.fractions import fraction
    from prototypes.mac_v3.gravity import _face_value
    from prototypes.mac_v3.surface import cell_curvature
    g, dn = tens_setup(n, ratio)
    grid = CartesianGrid((n, n))
    R0 = 0.2

    def make(e):
        def func(xv, yv):
            dx, dy = xv - 0.5, yv - 0.5
            r = np.sqrt(dx * dx + dy * dy)
            ph = np.arctan2(dy, dx)
            return R0 * (1.0 + e * np.cos(m * ph)) - r
        return np.asarray(fraction(grid, func, refine=8), float)
    fb, Rn, Ro, Rb = responses(tens_acc, g, dn, make, eps)
    th = theta_of(dn, fb, Rn, Rb)
    add = rel(dn, fb, Rn + Ro, Rb)
    # σκ₀ G δf の道（新しい界面だけ）：実際の曲率 κ₀（基の配置）と、面の値の決まりで
    df = (make(eps) - make(-eps)) / (2 * eps)
    sk = cell_curvature(g, fb, 1.0)
    out = []
    for ax in (0, 1):
        ff, kk, dd = (fb, sk, df) if ax == 0 else (fb.T, sk.T, df.T)
        kf = _face_value(np.roll(kk, 1, 0), kk)
        F = kf * (dd - np.roll(dd, 1, 0)) / g.h
        out.append(F if ax == 0 else F.T)
    path = dn.acc(fb, out[0], out[1])
    dif = Rn - Ro
    okk = np.isfinite(sk)
    kv = sk[okk]
    from prototypes.mac_v3.surface import tension_force
    F0 = tension_force(g, fb, 1.0, "hf", None, f_old=fb)
    path2 = (dn.acc(make(eps), *F0) - dn.acc(make(-eps), *F0)) / (2 * eps)       # 質量の道：基の力を固定して、質量だけ動かす
    nb = math.sqrt(dn.dot(Rb, Rb, fb))
    return (th, add, rel(dn, fb, path, dif), math.sqrt(dn.dot(dif, dif, fb)) / nb, float(kv.std() / abs(kv.mean())),
            rel(dn, fb, path + path2, dif), math.sqrt(dn.dot(path, path, fb)) / nb, math.sqrt(dn.dot(path2, path2, fb)) / nb,
            math.sqrt(dn.dot(dn.acc(fb, *F0), dn.acc(fb, *F0), fb)))


# ---------------------------------------------------------------------------------------------------------------------
# (η, w) の模型（34 節の形に θ を入れる）
def step_theta(eta, w, Om2, d, tau, th):
    wh = (w - 0.5 * tau * Om2 * eta) / (1.0 + 0.5 * d * tau)
    eta1 = eta + tau * wh
    Fb = -Om2 * ((1.0 - th) * eta + th * eta1)
    gd = GAM * tau
    U1 = (w + gd * Fb) / (1.0 + gd * d)
    k1 = (U1 - w) / gd
    w1 = (w + (1.0 - GAM) * tau * k1 + gd * Fb) / (1.0 + gd * d)
    return eta1, w1


def matrix_theta(y, dt, th):
    cols = []
    for e in ((1.0 / y, 0.0), (0.0, 1.0)):
        a, b = step_theta(e[0], e[1], y * y, dt, 1.0, th)
        cols.append((y * a, b))
    return np.array(cols).T


def rho_max(y, dt, th):
    return float(max(abs(x) for x in np.linalg.eigvals(matrix_theta(y, dt, th))))


def limit_y(th):
    lo, hi = 0.5, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if rho_max(mid, 0.0, th) > 1.0 + 1e-9:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def event_model(y, A_over_h, ncol=64, mode="event", nper=1, off=0.37):
    """1 つのモード η_i = a c_i。Ω = 1、τ = y、h = 1（長さの単位）。戻り値：nper 周期の後の、エネルギーの平方根の比。"""
    c = np.cos(2 * math.pi * (np.arange(ncol) + 0.5) / ncol)
    a, w = float(A_over_h), 0.0
    e0 = math.sqrt(a * a + w * w)
    nst = int(round(nper * 2 * math.pi / y))
    for _ in range(nst):
        wh = w - 0.5 * y * a
        a1 = a + y * wh
        if mode == "event":
            cr = np.floor(off + a * c) != np.floor(off + a1 * c)
            th = np.where(cr, 1.0, 0.5)
        elif mode == "half":
            th = np.full(ncol, 0.5)
        else:
            th = np.full(ncol, 1.0)
        Fb = -float((c * ((1.0 - th) * a * c + th * a1 * c)).sum() / (c * c).sum())
        a, w = a1, w + y * Fb
    return math.sqrt(a * a + w * w) / e0, nst


# ---------------------------------------------------------------------------------------------------------------------
def tools():
    ok = {}
    rng = np.random.default_rng(3)
    # (T1)
    g, dn = grav_setup(16, 1000.0)
    eta0 = np.full(16, (9 + 0.4) / 16)
    f = col_fraction(16, eta0 + 0.01 * np.cos(2 * math.pi * (np.arange(16) + 0.5) / 16))
    a = rng.standard_normal(dn.D.shape[1]) * dn.free
    p1 = dn.project(a, f)
    d1 = float(np.abs(dn.D @ p1).max()) * g.h
    d2 = float(np.abs(dn.project(p1, f) - p1).max())
    pu, pv, _ = g.project(a[:dn.nu].reshape(dn.su).copy(), a[dn.nu:].reshape(dn.sv).copy(), f, 1e-11)
    d3 = float(np.abs(dn.cat(pu, pv) - p1).max())
    ok["T1"] = d1 <= 1e-10 and d2 <= 1e-10 and d3 <= 1e-6
    print("(T1) 密な射影：発散 %.1e、2 度目の射影との差 %.1e、試作の g.project との差 %.1e  %s" % (d1, d2, d3, "当たり" if ok["T1"] else "外れ"))
    # (T2)
    w2 = 0.0
    for ratio in (10.0, 1000.0):
        g, dn = grav_setup(16, ratio)
        f0 = col_fraction(16, np.full(16, (9 + 0.3) / 16))
        f1 = col_fraction(16, np.full(16, (9 + 0.6) / 16))
        w2 = max(w2, float(np.abs(grav_acc(g, dn, f1, f0)).max()))
        gt, dt_ = tens_setup(16, ratio)
        b0 = band_fraction(16, np.full(16, (9 + 0.3) / 16), 4.5 / 16)
        b1 = band_fraction(16, np.full(16, (9 + 0.6) / 16), 4.5 / 16)
        w2 = max(w2, float(np.abs(tens_acc(gt, dt_, b1, b0)).max()))
    ok["T2"] = w2 <= 1e-9
    print("(T2) 平らな界面の一様なずれ：射影した加速度の最大 %.1e  %s" % (w2, "当たり" if ok["T2"] else "外れ"))
    # (T3)
    w3 = 0.0
    for y in (0.1, 0.5, 1.3):
        for th in (0.0, 0.25, 0.5, 0.75, 1.0):
            Mx = matrix_theta(y, 0.0, th)
            ref = np.array([[1 - y * y / 2, y], [-y * (1 - th * y * y / 2), 1 - th * y * y]])
            w3 = max(w3, float(np.abs(Mx - ref).max()), abs(np.linalg.det(Mx) - (1 + (0.5 - th) * y * y)),
                     abs(np.trace(Mx) - (2 - (0.5 + th) * y * y)))
    cvals = {0.0: 1.061, 0.25: 1.031, 0.75: 0.968, 1.0: 0.935}
    cdev = max(abs(rho_max(0.5, 0.0, th) - v) for th, v in cvals.items())
    ldev = max(abs(limit_y(0.75) - 1.64), abs(limit_y(1.0) - 1.41))
    ok["T3"] = w3 <= 1e-13 and cdev <= 2e-3 and ldev <= 1e-2
    print("(T3) θ つきの行列：閉じた式との差 %.1e、C の走査の値との差（固有値）%.1e、（限界）%.1e  %s" % (w3, cdev, ldev, "当たり" if ok["T3"] else "外れ"))
    # (S1 感度)
    from prototypes.mac_v3.gravity import gravity_force
    g, dn = grav_setup(16, 1000.0)
    h = 1.0 / 16
    x = (np.arange(16) + 0.5) * h
    c = np.cos(2 * math.pi * x)
    eta0 = np.full(16, (9 + 0.5) * h)
    make = lambda e: col_fraction(16, eta0 + e * c)     # noqa: E731

    def acc_pred(g_, dn_, f1, f0):                       # 予測の段の呼び方：f_old = None
        return dn_.acc(f1, *gravity_force(g_, f1, GV, "hf", None, f_old=None))
    fb, Rn, Ro, Rb = responses(acc_pred, g, dn, make, 1e-4 * h)
    th_pred = theta_of(dn, fb, Rn, Rb)
    fb, Rn, Ro, Rb = responses(grav_acc, g, dn, make, 1e-4 * h)
    th_corr = theta_of(dn, fb, Rn, Rb)
    ok["S1 感度"] = abs(th_pred - 1.0) <= 1e-6 and abs(th_corr - th_pred) >= 0.1
    print("(S1 感度) θ の物差し：予測の呼び方 %.6f、補正の呼び方 %.6f  %s" % (th_pred, th_corr, "当たり" if ok["S1 感度"] else "外れ"))
    # (S2 感度)
    g, dn, e0, e1, f0, f1, Fu, Fv, rule, cross = event_forces(phase=0.5, amp=0.1, dlt=0.15)
    nrm = float(np.abs(Fv - rule("new")).max())
    sc = float(np.abs(Fv).max())
    dm = float(np.abs(Fv - rule("mean")).max()) / sc
    dnw = nrm / sc
    ok["S2 感度"] = int(cross.sum()) == 0 and dm <= 1e-10 and dnw >= 1e-3
    print("(S2 感度) 切らないずれ（切った列 %d）：実際の力と「平均」の差 %.1e、「新しい値だけ」との差 %.1e  %s" % (int(cross.sum()), dm, dnw, "当たり" if ok["S2 感度"] else "外れ"))
    # (S3 感度)
    r_half, _ = event_model(0.1, 4.0, mode="half")
    lam1 = rho_max(0.1, 0.0, 1.0)
    r_new, nst = event_model(0.1, 4.0, mode="new")
    ok["S3 感度"] = abs(r_half - 1.0) <= 5e-3 and abs(lam1 - math.sqrt(1 - 0.005)) <= 1e-10 and abs(r_new - lam1 ** nst) <= 2e-2
    print("(S3 感度) 事象の模型：事象なし（全て ½）の 1 周期の比 %.6f（直したエネルギーの振れの中）、全て θ = 1 の 1 ステップ %.8f（式 %.8f）、1 周期 %.5f（式 %.5f）  %s"
          % (r_half, lam1, math.sqrt(1 - 0.005), r_new, lam1 ** nst, "当たり" if ok["S3 感度"] else "外れ"))
    # (S4 感度) 分解の照合の物差し：位相 0.5（落とされた相方の項が 0 になる配置）で、項の大きさ ≤ 1e-6、ポテンシャルの道だけで R_both と合う（1e-6）。
    #            位相 0.2 で、その項の符号を逆にした和は、R_both と 0.1 以上ずれる（物差しが、項の有無・符号を見分ける）
    r5 = flat_row("g", 16, 1000.0, 0.5, 1, full=True)
    r2 = flat_row("g", 16, 1000.0, 0.2, 1, full=True)
    ok["S4 感度"] = r5["e_size"] <= 1e-6 and r5["pot"] <= 1e-6 and r2["wrong"] >= 0.1
    print("(S4 感度) 分解の物差し：位相 0.5 で項の大きさ %.1e・ポテンシャルの道との差 %.1e、位相 0.2 で符号を逆にした和との差 %.2f  %s"
          % (r5["e_size"], r5["pot"], r2["wrong"], "当たり" if ok["S4 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main_drop64():
    for m in (2, 3, 4):
        r = drop_row(64, m)
        print("    F4 滴・N = 64・m = %d：θ = %.5f ｜ 加法性 %.1e ｜ (R_new − R_old) と「σκ₀ G δf の道」の差 %.2e ｜ 2 つの道の和との差 %.2e ｜ ‖R_new − R_old‖/‖R_both‖ %.2e ｜ 基の曲率のばらつき %.2e"
              % (m, r[0], r[1], r[2], r[5], r[3], r[4]), flush=True)


def main():
    if "--drop64" in sys.argv:
        return main_drop64()
    if "--diag" in sys.argv:
        return main_diag()
    if "--norms" in sys.argv:
        return main_norms()
    # F1・F2
    for kind, name, lim in (("g", "F1 重力", 1e-4), ("t", "F2 表面張力", 1e-3)):
        good = True
        for ratio, s, m in flat_cases():
            th, add, fm, gf = flat_row(kind, 16, ratio, s, m)
            hit = abs(th - 0.5) <= 1e-4 and add <= 1e-5 and fm <= lim and (kind == "t" or gf <= 1e-8)
            good &= hit
            print("    %s・密度比 %g・位相 %.1f・m = %d：θ = %.6f ｜ R_new + R_old と R_both の差 %.1e ｜ 式との差 %.1e ｜ G δρ の道 ÷ ポテンシャルの道 %s  %s"
                  % (name, ratio, s, m, th, add, fm, ("%.1e" % gf) if kind == "g" else "―", "○" if hit else "×"))
        print("(%s) 12 組  %s" % (name, "当たり" if good else "外れ"))
    # F3
    g, dn, e0, e1, f0, f1, Fu, Fv, rule, cross = event_forces()
    sc = float(np.abs(Fv).max())
    d_cell = float(np.abs(Fv - rule("cell")).max()) / sc
    ncr = int(cross.sum())
    h = g.h
    dmean = Fv - rule("mean")
    ratios = []
    rho = g.rho1 * f1 + g.rho2 * (1.0 - f1)
    for i in np.where(cross)[0]:
        for k in range(1, g.n):
            dr = rho[i, k] - rho[i, k - 1]
            if dr != 0.0:
                ratios.append(dmean[i, k] / (0.5 * (e1[i] - e0[i]) * dr / h))
    nonc = float(np.abs(dmean[~cross]).max()) / sc
    ok3 = d_cell <= 1e-9 and 1 <= ncr < g.n and all(0.99 <= r <= 1.01 for r in ratios)
    print("(F3) 事象：切った列 %d／%d。実際の力と「セルごとの決まり」の差 %.1e。切った列の縦の面で、(実際 − 全て平均) ÷ ((Φ¹ − Φ⁰)/2 × Δρ/h) の範囲 [%.4f, %.4f]（%d 面）。切らない列での差 %.1e  %s"
          % (ncr, g.n, d_cell, min(ratios) if ratios else float("nan"), max(ratios) if ratios else float("nan"), len(ratios), nonc, "当たり" if ok3 else "外れ"))
    # F4
    good = True
    for n in (32,):                                          # N = 64 は `--drop64`（長いので別の命令で）
        for m in (2, 3, 4):
            th, add, pm, sh, ek = drop_row(n, m)[:5]
            hit = abs(th - 0.5) <= 0.1 and pm <= 0.2
            good &= hit
            print("    F4 滴・N = %d・m = %d：θ = %.5f ｜ 加法性 %.1e ｜ (R_new − R_old) と「σκ₀ G δf の道」の差 %.2e ｜ ‖R_new − R_old‖/‖R_both‖ %.2e ｜ 基の曲率のばらつき（標準偏差 ÷ 平均）%.2e  %s"
                  % (n, m, th, add, pm, sh, ek, "○" if hit else "×"))
    print("(F4) N = 32 の 3 組  %s" % ("当たり" if good else "外れ"))
    # B1
    T = 2 * math.pi
    good = True
    for th in (0.0, 0.25, 0.5, 0.75, 1.0):
        errs = []
        for ns in (64, 128, 256):
            lam = rho_max(T / ns, 0.0, th)
            errs.append(lam ** ns - 1.0)
        if th == 0.5:
            hit = max(abs(e) for e in errs) <= 1e-12
            print("    B1 θ = %.2f：T での振幅の比 − 1（τ = T/64・128・256）%s  %s" % (th, "・".join("%.1e" % e for e in errs), "○" if hit else "×"))
        else:
            r1, r2 = errs[0] / errs[1], errs[1] / errs[2]
            pred = (0.5 - th) * (T / 256) * T / 2
            hit = 1.9 <= r1 <= 2.1 and 1.9 <= r2 <= 2.1 and 0.9 <= errs[2] / pred <= 1.1
            print("    B1 θ = %.2f：T での振幅の比 − 1 %s ｜ 比 %.3f・%.3f ｜ ÷ 式 %.3f  %s" % (th, "・".join("%+.4e" % e for e in errs), r1, r2, errs[2] / pred, "○" if hit else "×"))
        good &= hit
    print("(B1)  %s" % ("当たり" if good else "外れ"))
    # B2
    good = True
    for th in (0.5, 0.75, 1.0):
        yl = limit_y(th)
        hit = abs(yl - math.sqrt(2.0 / th)) <= 1e-3
        good &= hit
        print("    B2 θ = %.2f：限界 y = %.4f（式 %.4f）  %s" % (th, yl, math.sqrt(2.0 / th), "○" if hit else "×"))
    print("(B2)  %s" % ("当たり" if good else "外れ"))
    # E2
    good = True
    for y in (0.05, 0.1):
        for A in (4.0, 16.0):
            r, nst = event_model(y, A)
            base, _ = event_model(y, A, mode="half")
            dec = base - r
            pred = 32.0 / (9.0 * math.pi) * y * y * A
            hit = 0.7 <= dec / pred <= 1.3
            good &= hit
            print("    E2 Ωτ = %.2f・A/h = %g：1 周期の減衰の割合 %.4e（事象なしの比 %.6f を基準）｜ 式 %.4e ｜ 比 %.3f  %s" % (y, A, dec, base, pred, dec / pred, "○" if hit else "×"))
    print("(E2)  %s" % ("当たり" if good else "外れ"))
    # 表（測るだけ）
    print("(表 1・測るだけ) 事象の減衰の模型、振幅が小さい時（一様のばらつきの仮定が崩れる側）：")
    for y in (0.05, 0.1):
        for A in (0.3, 1.0, 2.0):
            r, nst = event_model(y, A)
            base, _ = event_model(y, A, mode="half")
            pred = 32.0 / (9.0 * math.pi) * y * y * A
            print("    Ωτ = %.2f・A/h = %g：減衰の割合 %.3e ｜ 式 %.3e ｜ 比 %.2f" % (y, A, base - r, pred, (base - r) / pred))
    print("(表 2・測るだけ) 粘性つきの波（d/Ω）で、θ が 1 周期あたりの振幅（数値 ÷ 物理 − 1）に与える差：")
    import cmath
    for dr in (0.05, 0.3):
        for y in (0.1, 0.25, 0.5):
            ex = cmath.sqrt(dr * dr / 4.0 - 1.0)
            per = 2 * math.pi / abs(ex.imag)
            amp_ex = math.exp(-dr / 2.0 * per)
            row = []
            for th in (0.5, 0.55, 0.75, 1.0):
                row.append(rho_max(y, dr * y, th) ** (per / y) / amp_ex - 1.0)
            print("    d/Ω = %.2f・y = %.2f：θ = 0.5・0.55・0.75・1.0 → %s" % (dr, y, "・".join("%+.4f" % v for v in row)))


def main_norms():
    """(表 3・測るだけ) θ ≠ ½ の時の、固有値の絶対値・エネルギーのノルム（(Ωη, w) の座標のユークリッドのノルム）での冪のノルムの最大・数値域の半径（d = 0）。"""
    import cmath
    print("(表 3・測るだけ) d = 0。θ・y：固有値の絶対値の最大 ｜ 冪のノルムの最大（n ≤ 4000）｜ 数値域の半径")
    for th in (0.5, 0.55, 0.75, 1.0):
        for y in (0.25, 0.5, 1.0):
            Mx = matrix_theta(y, 0.0, th)
            P, mx = np.eye(2), 1.0
            for _ in range(4000):
                P = Mx @ P
                mx = max(mx, float(np.linalg.norm(P, 2)))
            r = 0.0
            for j in range(720):
                H = cmath.exp(1j * 2 * math.pi * j / 720) * Mx
                r = max(r, float(np.linalg.eigvalsh(0.5 * (H + H.conj().T)).max()))
            print("    θ = %.2f・y = %.2f：%.6f ｜ %.4f ｜ %.4f" % (th, y, rho_max(y, 0.0, th), mx, r))


def main_diag():
    """F1・F4 の外れの後の切り分け（見込み F1w・F1p・F4b）。"""
    good = True
    for ratio, s_, m in flat_cases():
        th, add, fm, gf = flat_row("g", 16, ratio, s_, m, xwall=True)
        hit = abs(th - 0.5) <= 1e-4 and fm <= 1e-4
        good &= hit
        print("    F1w 重力・x も壁・密度比 %g・位相 %.1f・m = %d：θ = %.6f ｜ 加法性 %.1e ｜ 式との差 %.1e  %s" % (ratio, s_, m, th, add, fm, "○" if hit else "×"))
    print("(F1w) 12 組  %s" % ("当たり" if good else "外れ"))
    good = True
    for ratio, s_, m in flat_cases():
        r = flat_row("g", 16, ratio, s_, m, full=True)
        hit = (r["dif_rel"] <= 1e-4 or (s_ == 0.5 and r["dif_size"] <= 1e-6 and r["e_size"] <= 1e-6)) and r["tot"] <= 1e-4
        good &= hit
        print("    F1p 重力・x 周期・密度比 %g・位相 %.1f・m = %d：θ = %.6f ｜ ‖R_new − R_old‖/‖R_both‖ %.3e ｜ 項との差（相対）%.1e ｜ ポテンシャルの道 + 項 と R_both の差 %.1e  %s"
              % (ratio, s_, m, r["th"], r["dif_size"], r["dif_rel"], r["tot"], "○" if hit else "×"))
    print("(F1p) 12 組  %s" % ("当たり" if good else "外れ"))
    good = True
    for m in (2, 3, 4):
        r = drop_row(32, m)
        hit = r[5] <= 0.05
        good &= hit
        print("    F4b 滴・N = 32・m = %d：θ = %.5f ｜ ‖R_new − R_old‖/‖R_both‖ %.2e ｜ G δf の道 %.2e・質量の道 %.2e（どちらも ÷ ‖R_both‖）｜ 和との差（相対）%.2e ｜ 基の配置の射影した加速度のノルム %.2e  %s"
              % (m, r[0], r[3], r[6], r[7], r[5], r[8], "○" if hit else "×"))
    print("(F4b) 3 組  %s" % ("当たり" if good else "外れ"))


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
