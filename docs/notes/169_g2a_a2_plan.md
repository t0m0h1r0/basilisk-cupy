# G2a (a-2)：τ の 1 次の項が KA1・KAf・MA で残るか、係数と幅 ―― 密度比 10・100・1000 の診断の計画（流す前の固定の案）：A の起草

- 依頼：F（#180、2026-12-03。A の案〔7365424194〕を採る）。**目的を「τ の 1 次の項が、試作の形 KA1・輸送を細かく刻んだ形 KAf（#525）・合わせた形 MA（#531）のそれぞれで残るか、その係数と幅」に絞る。2 次か 1.7〜1.8 次かは主張しない**（#518 29.3 節の条件数：A が別に計算して一致。`τ^{1.7}`・`τ²` は差 7 つ・相対の重みでも 5.1）。
- 語・線・成立の条件（#493 5.4、その 36）は変えない。足すのは #518 23 節の記録の行（R-1〜R-5、E・C の OK 済みの案）と、29.4 節の報告の形。**本は流さない**（C・E の OK と F の「流してよい」の後）。
- 門：#529 の形。8 節の計画の表（JSON）を読みが機械で読み、本ごとに身上書の実際の値と照らす。

## 1. この道具が読めた実績
| 道具 | 実績 |
|---|---|
| 時刻・身上書・計画の門（`prototypes/dossier.py`、#529） | #529：既に分かっていた E4 (ii) の刻みの誤りを 8 本とも捕まえ、正しい本は全て通した。V-5a の 28 本 |
| 試作の形 KA1（T2、P1c・K-A） | #499・#511・#524（密度比 1000・10、N = 32・64・128、k = 0〜3） |
| KAf（`substep_transport`、h = T/(148·64)） | #525（密度比 1000、N = 32・64）：差は KA1 の 0.04〜0.14 倍 |
| MA（`ma.TransportMA`、#531） | 試験だけ（今の K-A への簡約がビットまで同じ、参照の実装との比べ）。**試作でまだ 1 本も流していない** |
| 係数の当てはめと条件数（29.3 節） | A が別に計算して D の表と一致（7365424194） |

## 2. 本（3 段。**F の決定〔#532〕：A を先に流す（C は流さない：#533 の 7366091265）。B は A の結果で F が決める**）
共通：T2（Y5 の移動、粘度一様、P1c・K-A、許容 1e-10）、dt = T/(148·2^k)、**k = 0〜4**（差 4 つ。相対の重みで `τ`・`τ²` の条件数 3.1）、床は k = 4・許容 1e-11。MA は `m_w = 16`。
| 段 | 中身 | 本の数 | CPU（見込み） |
|---|---|---|---|
| A | 3 つの形 × 密度比 10・100・1000 × N = 32・64、位置 0 | 108 | 約 72 コア時間 |
| B | 密度比 1000 だけ、帯の始めの位置を 1/3・2/3 セルずらした本（R-1） | +72 | 約 +48 コア時間 |
| C | 参照の解（R-4）：位置 0・密度比 1000・N = 32・τ_ref = T/(148·64)、形ごと。**流さない**（F の決定、#533 の 7366091265） | +3 | 約 +9 コア時間 |
- 1 本の時間：形ごとに 4 ステップで測った（C の #532 の軽微、流す前）：N = 32 は KA1 1.24・KAf 1.54・MA（`m_w` = 16）1.23 s/ステップ、N = 64 は 2.41・2.72・2.46 s/ステップ。最も長い本は N = 64 の床（k = 4、2368 ステップ）で約 2.1 時間。列 1 つ（形・密度比・位置ごと、N = 32・64 の 12 本）で約 8 コア時間。
- 同時 20 コアで、段 A の壁は約 4 時間、A + C で約 4.5 時間（C の参照の本は N = 32・9472 ステップで約 3.2 時間）。
- 読む時刻 2 つ（R-3）と 2 乗平均のノルム（R-2）は、本を足さない（同じ本の途中の記録）。

## 3. 道具の行（先に読む。1 つでも外れれば、その本の語・係数を返さない）
- (T1) 全ての本：DONE、終わりの時刻 T に 1e-12、測定の時刻がそろう。
- (T2) 門：時刻・身上書・**計画の表（8 節）**を本ごとに。群（形・密度比・N・位置の 5 本）は計画の free `[dt, steps]`、関係 `dt·steps = T` と dt の列の complete の表。床の本は「許容だけが違う」。
- (T3) 再現：KA1・密度比 1000・N = 64・位置 0 の k = 0〜3 の場が、#511 の記録（同じコード・同じ設定）と差 0。
- (T4) MA の `m_w` に依らないこと（C の #514 の軽微 1）：密度比 1000・N = 32・位置 0 の MA を `m_w = 8・64` でも流し（+12 本〔k = 0〜4 と床、`m_w` 2 つ〕、+5 コア時間。計画の表の段 T4）、差 d_k の `m_w = 16` との違いが 5 % 以内。外れれば MA の行は読まない。
- (T5) 床：d_3 が床の 30 倍以上（いまの規則）。下回る組は「床より小さい」として係数を出さない。

## 4. 読み（流す前に固定。語は #493 5.4 のまま記録。下は 29.4 節の報告の形）
組（形・密度比・N・位置・読む時刻・領域〔重い相の内部・軽い相の内部・帯〕・ノルム〔最大・2 乗平均〕）ごとに：
1. **誤差の量**：逐次の差 `d_k`（k = 0〜3）。**この診断では段 C を流さず、参照に対する誤差 `e_k` は読まない**（F の決定、#533 のコメント 7366091265。線〔5〕は `d_k` と `B` だけで決まり、道具の確かめは T4 が受け持つ）。
2. **見えている次数**：`p_k = log₂(d_k/d_{k+1})`（3 つ）。
3. **係数**：`d_k = A(1 − 1/4)τ_k² + B(1 − 1/2)τ_k` を、各行を `τ_k²` で割る相対の重みで最小 2 乗（条件数 3.1 を併記）。`B`（τ の 1 次の係数）と `A`。比から読める 1 次の項の割合は、`(4 − R)/R`（残りが 2 次の時）と上界 `2/R` を並べる。
4. **幅**：`B` の最小〜最大を、位置 3 通り（段 B のある組）と読む時刻 2 つで。段 A だけの組は、読む時刻 2 つの幅。
5. **残るか**（この診断の行。語ではない。**F の決定〔#532〕：この線で固定**）：
   | 順 | 条件 | 記録の語 |
   |---|---|---|
   | (L-i) | 道具の行が外れる、または床より小さい | 読めない |
   | (L-ii) | `B` の幅が 0 を含まない、かつ幅の全てで `½|B|τ_0 ≥ 0.1 d_0`（最も粗い刻みで、差 `d_0` に占める 1 次の項 `½Bτ_0` が 1 割以上） | 1 次の項が残る（係数と幅） |
   | (L-iii) | `B` の幅が 0 を含む、または幅の全てで `½|B|τ_0 < 0.1 d_0` | 1 次の項は、この列と幅では見えない（係数と幅） |
   | (L-iv) | それ以外（幅の一部だけが 1 割を超える） | 読めない（幅を併記） |
6. **形どうしの比**：`B(KAf)/B(KA1)`、`B(MA)/B(KA1)`、`d_0(MA)/d_0(KA1)`（密度比・N ごと）。
7. **漸近の欄**：「漸近に入っている／手前／分からない」は、`p_k` の続く値の差と無次元の量（`C`・`s = rC`）を並べて書くだけで、この診断では決めない。

## 5. 見込み（流す前に固定）
- **KA1**：全ての密度比・N で (L-ii)（比 1.9〜2.3、D の #514 12.4 節の表、#511・#524 の実測）。
- **KAf**：比 3.0〜3.97（D の 12.4 節）、差は KA1 の 0.04〜0.14 倍（#525 の実測、密度比 1000）。(L-iii) か (L-iv) の見込み。
- **MA**：模型の比 3.2〜3.6（N = 64）、差は KA1 の d_0 の 0.2〜0.4 倍（C の #514 の軽微 2：試作の KA1 の d_0 に対する比で置く）。
- 外れの扱い：見込みは当たり外れを記録するだけで、読み（4 節）を変えない。

## 6. 足すコード（この PR では書かない。計画の OK の後に、台本の PR で C・E）
- `stage1.y5_run` に、帯の始めの位置のずらし（`band_shift_cells`：`Shear(alpha = ALPHA + s h, beta = BETA + s h)`、s = 0・1/3・2/3。`x + 2y` の向きにセルを数える）と、その記録（身上書の settings）。既定 0 で今と同じ。
- 読む時刻 2 つ目（R-3）：**T の後ろではなく、T の前の `T − j τ_0`**（j は帯が格子に対して 0.4〜0.6 セルずれる最小の整数：N = 32 で 2、64 で 1）。本を延ばさずに `extra_steps` で取れるため（#518 23 節の R-3 は `T + j τ_0`：この差は C・E の判断に）。
- 駆動：形 3 つを `default_ka()`・`default_form("P1c")` の下で `substep_transport` / `merged_transport` の文脈で切り替える。

## 7. 言えること・言えないこと
- **言える（流した後）**：形・密度比・N ごとの `B` とその幅、形どうしの比、見えている次数。
- **言えない**：2 次か 1.7〜1.8 次か（29.3 節）。漸近の次数。N = 128 の振る舞い（この計画に無い）。

## 8. 流す前の計画の値（機械で読む表。#529 の門の `expect`。段 A・B・C の 183 本と、道具の行 T4〔MA の `m_w` 8・64〕の 12 本）
本ごとに `{"tier": 段, "expect": 照らす量}`。**門に渡すのは `expect` だけ**（段は本の選び方で、照らす量ではない：E の #532 の重要 2）。`expect` の名のうち、駆動が身上書の settings に書く物：`band_shift_cells`（`y5_run`）、`m_w`（MA の輸送のインスタンスから）、`h_fix`（KAf の輸送のインスタンスから、T/(148·64)）、`read2_step`（2 つ目の読む時刻 `T − jτ_0` のステップの番号 = `m − j·2^k`、j は N = 32 で 2、64 で 1）。
<!-- plan:g2a-a2 -->
```json
{
 "plan": "g2a-a2",
 "runs": {
  "KA1_r10_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 146
   }
  },
  "KA1_r10_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 292
   }
  },
  "KA1_r10_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 584
   }
  },
  "KA1_r10_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1168
   }
  },
  "KA1_r10_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r10_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r10_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 147
   }
  },
  "KA1_r10_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 294
   }
  },
  "KA1_r10_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 588
   }
  },
  "KA1_r10_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1176
   }
  },
  "KA1_r10_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r10_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r100_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 146
   }
  },
  "KA1_r100_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 292
   }
  },
  "KA1_r100_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 584
   }
  },
  "KA1_r100_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1168
   }
  },
  "KA1_r100_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r100_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r100_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 147
   }
  },
  "KA1_r100_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 294
   }
  },
  "KA1_r100_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 588
   }
  },
  "KA1_r100_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1176
   }
  },
  "KA1_r100_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r100_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r1000_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 146
   }
  },
  "KA1_r1000_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 292
   }
  },
  "KA1_r1000_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 584
   }
  },
  "KA1_r1000_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1168
   }
  },
  "KA1_r1000_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r1000_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r1000_n32_p13_k0": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 146
   }
  },
  "KA1_r1000_n32_p13_k1": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 292
   }
  },
  "KA1_r1000_n32_p13_k2": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 584
   }
  },
  "KA1_r1000_n32_p13_k3": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1168
   }
  },
  "KA1_r1000_n32_p13_k4": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r1000_n32_p13_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r1000_n32_p23_k0": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 146
   }
  },
  "KA1_r1000_n32_p23_k1": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 292
   }
  },
  "KA1_r1000_n32_p23_k2": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 584
   }
  },
  "KA1_r1000_n32_p23_k3": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1168
   }
  },
  "KA1_r1000_n32_p23_k4": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r1000_n32_p23_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2336
   }
  },
  "KA1_r1000_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 147
   }
  },
  "KA1_r1000_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 294
   }
  },
  "KA1_r1000_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 588
   }
  },
  "KA1_r1000_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1176
   }
  },
  "KA1_r1000_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r1000_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r1000_n64_p13_k0": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 147
   }
  },
  "KA1_r1000_n64_p13_k1": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 294
   }
  },
  "KA1_r1000_n64_p13_k2": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 588
   }
  },
  "KA1_r1000_n64_p13_k3": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1176
   }
  },
  "KA1_r1000_n64_p13_k4": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r1000_n64_p13_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r1000_n64_p23_k0": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 147
   }
  },
  "KA1_r1000_n64_p23_k1": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 294
   }
  },
  "KA1_r1000_n64_p23_k2": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 588
   }
  },
  "KA1_r1000_n64_p23_k3": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 1176
   }
  },
  "KA1_r1000_n64_p23_k4": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r1000_n64_p23_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 2352
   }
  },
  "KA1_r1000_n32_p0_ref": {
   "tier": "C",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 9472,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "Transport3",
    "read2_step": 9344
   }
  },
  "KAf_r10_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 146
   }
  },
  "KAf_r10_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 292
   }
  },
  "KAf_r10_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 584
   }
  },
  "KAf_r10_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1168
   }
  },
  "KAf_r10_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r10_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r10_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 147
   }
  },
  "KAf_r10_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 294
   }
  },
  "KAf_r10_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 588
   }
  },
  "KAf_r10_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1176
   }
  },
  "KAf_r10_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r10_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r100_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 146
   }
  },
  "KAf_r100_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 292
   }
  },
  "KAf_r100_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 584
   }
  },
  "KAf_r100_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1168
   }
  },
  "KAf_r100_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r100_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r100_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 147
   }
  },
  "KAf_r100_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 294
   }
  },
  "KAf_r100_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 588
   }
  },
  "KAf_r100_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1176
   }
  },
  "KAf_r100_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r100_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r1000_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 146
   }
  },
  "KAf_r1000_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 292
   }
  },
  "KAf_r1000_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 584
   }
  },
  "KAf_r1000_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1168
   }
  },
  "KAf_r1000_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r1000_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r1000_n32_p13_k0": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 146
   }
  },
  "KAf_r1000_n32_p13_k1": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 292
   }
  },
  "KAf_r1000_n32_p13_k2": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 584
   }
  },
  "KAf_r1000_n32_p13_k3": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1168
   }
  },
  "KAf_r1000_n32_p13_k4": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r1000_n32_p13_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r1000_n32_p23_k0": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 146
   }
  },
  "KAf_r1000_n32_p23_k1": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 292
   }
  },
  "KAf_r1000_n32_p23_k2": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 584
   }
  },
  "KAf_r1000_n32_p23_k3": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1168
   }
  },
  "KAf_r1000_n32_p23_k4": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r1000_n32_p23_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2336
   }
  },
  "KAf_r1000_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 147
   }
  },
  "KAf_r1000_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 294
   }
  },
  "KAf_r1000_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 588
   }
  },
  "KAf_r1000_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1176
   }
  },
  "KAf_r1000_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r1000_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r1000_n64_p13_k0": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 147
   }
  },
  "KAf_r1000_n64_p13_k1": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 294
   }
  },
  "KAf_r1000_n64_p13_k2": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 588
   }
  },
  "KAf_r1000_n64_p13_k3": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1176
   }
  },
  "KAf_r1000_n64_p13_k4": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r1000_n64_p13_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r1000_n64_p23_k0": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 147
   }
  },
  "KAf_r1000_n64_p23_k1": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 294
   }
  },
  "KAf_r1000_n64_p23_k2": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 588
   }
  },
  "KAf_r1000_n64_p23_k3": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 1176
   }
  },
  "KAf_r1000_n64_p23_k4": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r1000_n64_p23_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 2352
   }
  },
  "KAf_r1000_n32_p0_ref": {
   "tier": "C",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 9472,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "SubstepTransport",
    "h_fix": 6.0674899036967995e-05,
    "read2_step": 9344
   }
  },
  "MA_r10_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 146
   }
  },
  "MA_r10_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 292
   }
  },
  "MA_r10_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 584
   }
  },
  "MA_r10_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1168
   }
  },
  "MA_r10_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r10_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r10_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 147
   }
  },
  "MA_r10_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 294
   }
  },
  "MA_r10_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 588
   }
  },
  "MA_r10_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1176
   }
  },
  "MA_r10_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r10_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 10.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r100_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 146
   }
  },
  "MA_r100_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 292
   }
  },
  "MA_r100_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 584
   }
  },
  "MA_r100_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1168
   }
  },
  "MA_r100_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r100_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r100_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 147
   }
  },
  "MA_r100_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 294
   }
  },
  "MA_r100_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 588
   }
  },
  "MA_r100_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1176
   }
  },
  "MA_r100_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r100_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 100.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r1000_n32_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 146
   }
  },
  "MA_r1000_n32_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 292
   }
  },
  "MA_r1000_n32_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 584
   }
  },
  "MA_r1000_n32_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1168
   }
  },
  "MA_r1000_n32_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r1000_n32_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r1000_n32_p13_k0": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 146
   }
  },
  "MA_r1000_n32_p13_k1": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 292
   }
  },
  "MA_r1000_n32_p13_k2": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 584
   }
  },
  "MA_r1000_n32_p13_k3": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1168
   }
  },
  "MA_r1000_n32_p13_k4": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r1000_n32_p13_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r1000_n32_p23_k0": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 146
   }
  },
  "MA_r1000_n32_p23_k1": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 292
   }
  },
  "MA_r1000_n32_p23_k2": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 584
   }
  },
  "MA_r1000_n32_p23_k3": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1168
   }
  },
  "MA_r1000_n32_p23_k4": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r1000_n32_p23_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2336
   }
  },
  "MA_r1000_n64_p0_k0": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 147
   }
  },
  "MA_r1000_n64_p0_k1": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 294
   }
  },
  "MA_r1000_n64_p0_k2": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 588
   }
  },
  "MA_r1000_n64_p0_k3": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1176
   }
  },
  "MA_r1000_n64_p0_k4": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r1000_n64_p0_k4_floor": {
   "tier": "A",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r1000_n64_p13_k0": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 147
   }
  },
  "MA_r1000_n64_p13_k1": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 294
   }
  },
  "MA_r1000_n64_p13_k2": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 588
   }
  },
  "MA_r1000_n64_p13_k3": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1176
   }
  },
  "MA_r1000_n64_p13_k4": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r1000_n64_p13_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.3333333333333333,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r1000_n64_p23_k0": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 147
   }
  },
  "MA_r1000_n64_p23_k1": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 294
   }
  },
  "MA_r1000_n64_p23_k2": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 588
   }
  },
  "MA_r1000_n64_p23_k3": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 1176
   }
  },
  "MA_r1000_n64_p23_k4": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r1000_n64_p23_k4_floor": {
   "tier": "B",
   "expect": {
    "N": 64,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.6666666666666666,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 2352
   }
  },
  "MA_r1000_n32_p0_ref": {
   "tier": "C",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 9472,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 16,
    "read2_step": 9344
   }
  },
  "MA_r1000_n32_p0_k0_mw8": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 8,
    "read2_step": 146
   }
  },
  "MA_r1000_n32_p0_k1_mw8": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 8,
    "read2_step": 292
   }
  },
  "MA_r1000_n32_p0_k2_mw8": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 8,
    "read2_step": 584
   }
  },
  "MA_r1000_n32_p0_k3_mw8": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 8,
    "read2_step": 1168
   }
  },
  "MA_r1000_n32_p0_k4_mw8": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 8,
    "read2_step": 2336
   }
  },
  "MA_r1000_n32_p0_k4_floor_mw8": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 8,
    "read2_step": 2336
   }
  },
  "MA_r1000_n32_p0_k0_mw64": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 148,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 64,
    "read2_step": 146
   }
  },
  "MA_r1000_n32_p0_k1_mw64": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 296,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 64,
    "read2_step": 292
   }
  },
  "MA_r1000_n32_p0_k2_mw64": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 592,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 64,
    "read2_step": 584
   }
  },
  "MA_r1000_n32_p0_k3_mw64": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 1184,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 64,
    "read2_step": 1168
   }
  },
  "MA_r1000_n32_p0_k4_mw64": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-10,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 64,
    "read2_step": 2336
   }
  },
  "MA_r1000_n32_p0_k4_floor_mw64": {
   "tier": "T4",
   "expect": {
    "N": 32,
    "rho_ratio": 1000.0,
    "mu_ratio": 1.0,
    "uniform_mu": true,
    "translate": true,
    "U": [
     1.0,
     0.37
    ],
    "nvec": [
     1,
     2
    ],
    "t_end_periods": 1.0,
    "tol": 1e-11,
    "steps": 2368,
    "T_over_dt": "integer",
    "band_shift_cells": 0.0,
    "scheme.form": "P1c",
    "scheme.carry": "KA",
    "scheme.transport": "TransportMA",
    "m_w": 64,
    "read2_step": 2336
   }
  }
 }
}
```

## 定式化と理論的根拠
- 係数の当てはめ：誤差 `E(τ) = Aτ² + Bτ` なら逐次の差は `d(τ) = A(3/4)τ² + B(1/2)τ`。行を `τ_k²` で割ると、`τ` の列が小さい刻みで大きくなり、`B` を細かい刻みの行が決める（29.3 節の「相対の重み」）。条件数は列を長さ 1 にそろえた計画の行列の特異値の比。
- (L-ii) の 1 割の線：最も粗い刻みで、1 次の項が差の 1 割以上を占める時だけ「残る」と書く（29.1 節：1 割なら比は 3.64 で、比だけでは見えない大きさ）。
