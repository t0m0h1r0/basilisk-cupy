"""#482 順 178（B の判断 7670723297。ユーザーの指示その 119。行：G2・G7）：斜めの平らな界面を持つ、いちばん小さい 2 次元の模型。事象（質量が大きく変わり始める・終わる時刻）が、
面ごとにそろわない時に、等分の小区間と、案 A（質量の割合で切る・全体で 1 つの切り方）が、次数を保つか・小区間の数がどう増えるか。式 (E2′) の K の、界面に沿う減り方。
`design/482_178_oblique_band.md`。門つき（`_template.entry12`）。
**方式（同一性）**：流すのは、この台本の中で組む、小さい線形の模型：N × N の周期の MAC の格子（u は x の面、v は y の面、圧力はセル）、斜めの平らな帯（重い相）が、一様な基の流れ U = (1, 0) で並進する。
  質量・質量の流束は、**帯の位置の式から、厳密に**（切られたセルの面積の式。試作のコードは呼ばない）。面の質量 ＝ 両隣のセルの質量の平均、面の制御体積の流束 ＝ セルの面の流束の同じ平均（#518 の 13.2 節の C4 の作り）。
  運ぶ値は提供側（x の向きの上流）。拘束は、離散の発散 0。時間の形は、形 P・形 Pπ（等分 q）・案 A（順 176：どの制御体積の質量も、1 つの小区間で (1 + δ) 倍より多く変わらない）。
  **CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。** 採用の提案ではない。凍結した形には入っていない。散逸は足していない。
配置：帯 ＝ `frac(m_x (x − 位置) + m_y y) ∈ [s₀, s₀ + ½)`。**斜め**：`(m_x, m_y) = (3, 1)`・N = 18（帯の縁は、行が 1 つ上がるごとに 1/3 セルずれる：事象の位相が 3 つ）。**対照（そろった配置）**：`(3, 0)`・N = 18
  （同じ本数の帯・同じ格子で、縁が格子にそろう：事象は全ての行で同時）。帯が 1 セル進む時間（1/C ステップ）で、配置は 1 セルずれた同じ物に戻る。
物差し：誤差 ＝ 帯が 1 セル進んだ時刻の解と、**共通の参照**との差（終わりの質量のノルム ÷ 始めのノルム）。**参照は、試す形とは別の族**（順 177 の教訓）：運動量の形の中点則
  `m₁u₁ − m₀u₀ = F_in ū_上流 − F ū − (圧力)`、`ū = (u₀ + u₁)/2`、`D u₁ = 0`（小区間なし・局所の閉じた解を使わない）を、細かい刻み `C_ref = 1/8192` で（時間について連続の極限。`C_ref × 密度比 = 0.12`）。
  `d_ref` ＝ 参照と、刻み `2 C_ref` の同じ形との差。誤差が `3 × d_ref` より小さい値は読まない。次数 ＝ `log₂(誤差(C = 1/4) ÷ 誤差(C = 1/16)) ÷ 2`。逐次の差の比・同じ族の参照は、使わない。
  〔流す前の試しでの直し（開示）：最初の下書きは、参照を、形 P の細かい刻み（1/1024）に置いていた。道具の行の試しで、そろった配置では、その列の差が 3.4e-3（1 次の減り）と分かった：読める誤差が無くなる。
   また、同じ族の参照は、族の床を隠す。読む行・測りを流す前に、別の族へ替えた。試しでは、もう 1 つ：質量の収支を、式の質量どうしで取ると、丸め（1e-13）が軽い相の質量に対して効く
   （一様な並進のずれ 1.5e-10）：小区間の終わりの質量を、始めの質量と流束から作る形に直した。〕
**読み方・打ち切りの条件（流す前に固定）**
  (チ) 対照（そろった配置・密度比 1e3・擾乱 L）で、案 A（δ = 1）の次数が 1.7 以上、かつ、形 P の次数が 1.5 以下、にならなければ：この模型は、既に在る帯の模型の結果（順 177：2.00 と 1.25）の型を再現していない。
       斜めの数は「読めない（模型）」と書いて、結論を出さない。
  (ツ) 斜め・密度比 1e3 で、形ごと（等分 8・等分 16・案 A δ = 1・案 A δ = 1/2）に：次数が、擾乱 L・S の両方で 1.7 以上なら「保つ」、片方でも 1.7 未満なら「保たない」。次数に使う誤差が参照の内なら「読めない（参照）」。
  (テ) 小区間の数：斜め・密度比 1e3 で、案 A（δ = 1）の、1 ステップの平均が、C = 1/4〜1/32 のどれかで 8 を超えたら：「その刻みでは、等分 8 個の方が、数が少ない」と書く。16 を超えたら、等分 16 個についても。
  (ト) 見込み P1（どの形も、ステップごとに、運動エネルギー `½Σ m u²` を増やさない）が外れたら：補題 176-1 の当て方（質量が小区間の中で 1 次式でない時）か、台本の誤り。結論を出さない。
  (ナ) K の減り方：斜め・密度比 1e3 の、質量が変わる u の制御体積どうしの `|K_ij| ÷ √(K_ii K_jj)` を、行の差 d ごとの最大で見て、d = 1 → 4 で 1/10 以下に減らなければ：「局所の方式の前提（K が近くで足りる）は、
       この模型では見えない」と書く。
**段 1 の結果と、道具の直し（開示。段 2 を流す前に書いた）**
  段 1（head 59687c3）の対照の行 `ctrl` で、読み方 (チ) が外れた：そろった配置・密度比 1e3・擾乱 L で、案 A（δ = 1）の次数 0.89（線 1.7 以上）。形 P は 0.17（線 1.5 以下：当たり）。擾乱 S では、案 A は 1.96。
  ⇒ (チ) のとおり、段 1 の斜めの行 `obl` の数からは、結論を出さない（「読めない（模型）」）。
  **道具の誤り（D の作り）**：段 1 の案 A の切り方 `part_mass0` は、事象の時刻（帯の縁が格子の角を通る時刻：質量の率が折れる）を、小区間の端に入れていなかった。案 A の定義（順 176 の 3 節・順 177 の `step_points`）は、
  「事象の時刻を端に入れ、その間を、質量の割合 (1 + δ) で切る」。段 1 の形は、折れをまたぐ小区間を持つ：定義どおりの案 A ではない。短い残りを前の小区間に足す処理（割合が (1 + δ) を少し超える）も、定義に無い。
  **直し（1 回だけの取り直し。条件は変えない）**：`part_mass` を、定義どおりに（事象を端に入れる・短い残りを足さない）。段 1 の形は `A0` の名で残す（段 1 の行 `ctrl`・`obl` は、そのまま再現できる）。
  切り分けの為に、「事象だけ」（事象の時刻だけを端に入れ、割合では切らない）の形を足す（読むだけ：線は無い）。
  (チ′) 取り直しの対照 `ctrl2`：(チ) と同じ線（そろった配置・密度比 1e3・擾乱 L で、案 A〔δ = 1・定義どおり〕の次数 1.7 以上、かつ、形 P の次数 1.5 以下）。**もう 1 度 外れたら、道具を直し続けない：
       「この模型では決まらない」と書いて、止める。** 当たれば、斜めの行 `obl2` を (ツ)(テ) で読む（(ツ)(テ) の線は、そのまま）。
  (ネ) 道具の行 K9（事象の時刻の式）：帯の縁が格子の角を通る位置を、式から。その間では、どの制御体積の質量も、位置の 2 次式（等間隔の 4 点の 3 階の差分 ≤ 1e-12：面積の式は区分的な 2 次式）。
       事象をまたぐ、非対称な 4 点（幅 0.02 セル）では、3 階の差分が 0 でない（≥ 1e-6。見積もり：1 次の折れなら 0.02 × ½ ＝ 1e-2、2 次の満ち始めなら (a/4b) × 0.02² ＝ 3e-4）。位相の数：そろった配置 1、斜め 3。
段 2（測るだけの行 `ctrl2`・`obl2`・`obl6`・`count`。読み方は、流す前に固定：段 1 の測りの後に足した）
  (ニ) `obl6`：斜め・密度比 1e4・1e6（形は、段 2 の並び。参照の刻みは同じ。`d_ref` は表に印字）。読み方は (ツ) と同じ線（次数 1.7。L・S の両方）。密度比 1e3 で「保つ」だった形が、1e4・1e6 のどちらかで「保たない」なら：
       「その形は、斜めでも、密度比とともに小区間を増やす必要が在る」と書く。「読めない（参照）」は、そのまま書く。
  (ヌ) `count`：案 A（δ = 1）の、1 ステップの小区間の数の平均（解きは無い：質量の式からの数え上げ）。斜め・そろった配置、密度比 1e2・1e3・1e4・1e6、C = 1/4〜1/32。178.1 節の見積もり
       （斜め：硬さ ＝ `C × √(密度比 × a ÷ 4b)`、そろった配置：`C × 密度比 ÷ 2`）と並べる。密度比を 1e3 → 1e6 にした時、斜めの数（C = 1/4）が、そろった配置の数の増え方より速く増えたら：見積もりの外れ、と書く。
**段 2 の結果（開示。段 3 を流す前に書いた）**：取り直しの対照 `ctrl2`（head aa8b266）で、(チ′) も外れた：案 A（δ = 1・定義どおり）の次数 0.63（擾乱 L）。擾乱 S では 1.98。斜めの行 `obl2`・`obl6` は、流していない。
  読み方 (ヌ) は外れ（斜め 3.1 倍・そろった配置 2.0 倍）：置き方の誤り（硬さは、案 A の数〔対数〕を決める量ではない。線に見積もりを書かずに向きを置いた）。報告 #482 7671274277。
**段 3（B の判断 #482 7671287327：(β) を 1 回だけ。線と打ち切りは同じ。対照が通った時だけ、斜めの数を読む。もう 1 度 外れたら、結論を出さずに閉じる）。流す前に固定**
  替える物は 2 つだけ（時間の形・切り方・参照・線は、段 2 と同じ）：
  (i) **擾乱を、既に在る帯の模型と同じ型に**（`482_74_p1c_specific_term.py` の `y7_init` の式を移した。y の波数は 1 つ：`M_Y = 2`〔9 セルで 1 波。帯の模型は 8 セルで 1 波〕）：
      `L1`：流れ関数 ＝ 帯の前の縁の 1 つ先の節点の列（行ごとに、その行の縁の先の最初の節点の、もう 1 つ先）に `cos(2π M_Y j ÷ N)`。`S1`：流れ関数 ＝ `cos(2π·2 i ÷ N) cos(2π M_Y j ÷ N)`。
  (ii) **事象の位相の平均**：帯の始めの位置を、`k ÷ 20` セル（k = 0…4）ずらした 5 本を流し、誤差は、5 本の 2 乗平均の平方根。〔5 本の理由：C = 1/4・1/8・1/16・1/32 のどれでも、事象がステップの中に在る位相が、
      等間隔の 5 つになる（`k ÷ 20 ÷ C` の小数部分 ＝ `k/5`・`2k/5`・`4k/5`・`8k/5`）。〕 `d_ref` も、5 本の 2 乗平均の平方根。次数 ＝ `log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`（平均した誤差で）。
  (チ″) 対照 `ctrl3`：そろった配置・密度比 1e3・擾乱 L1 で、案 A（δ = 1・定義どおり）の次数 1.7 以上、かつ、形 P の次数 1.5 以下。**外れたら：結論を出さずに閉じる（「この模型では決まらない」）。`obl3`・`obl6` は読まない。**
  (ツ″) 対照が通った時だけ：斜め `obl3`（密度比 1e3）を、(ツ) の線で読む（形ごとに、次数が L1・S1 の両方で 1.7 以上なら「保つ」、片方でも 1.7 未満なら「保たない」、次数に使う誤差が `3 × d_ref` より小さければ
       「読めない（参照）」）。形 P・等分 4・事象だけ にも、同じ語を付ける。(テ)：案 A（δ = 1）の小区間の数の平均（5 本の平均）が 8・16 を超えるか。(ニ)：`obl6`（密度比 1e4・1e6）を、同じ線で。
  (ノ) できあがりの語（対照が通った時）：斜め・密度比 1e3・1e4・1e6 の全てで「保つ」形が、等分（数が一定）か案 A（数が対数）に在れば「斜めでも、その形が、密度比に比例しない数で次数を保つ」。
       1e3 で、どの形も「保たない」なら「保たない」。1e3 で保ち、1e4 か 1e6 で保たない・読めないなら、その密度比までの事として書く。
  (ハ) 道具の行 K10（案 A の定義：5 本 × 全てのステップで、端の並びが、そのステップの中の全ての事象の時刻を含む。どの小区間でも、質量の比の最大 ≤ 1 + δ + 1e-9。順 177 の `step_points` と同じ定義）、
       K11（擾乱 L1・S1：離散の発散 0〔≤ 1e-12〕。L1 の節点の左のセルは、帯の外〔体積率 0〕、その 1 つ左のセルは、帯に掛かる〔体積率 > 0〕：5 本 × 全ての行 × 2 つの配置）、
       K12（参照の列が収束：L1・S1・ずらし 0 と 3/20 で、K5 と同じ線 0.6）。
道具の行（`--tools`）
  (K1) 面積の式：半平面とセルの重なりの面積の式が、細かい格子の数え上げ（400 × 400）と一致（差 ≤ 2e-3：数え上げの粗さ）。帯の体積率の和が、位置に依らず一定（N² ÷ 2。差 ≤ 1e-12）。
  (K2) 保存：セルの質量の変化 ＝ 面の流束の差（差 ≤ 1e-12：満・空のセルは丸めなし、切られたセルは面積の式の丸め）。面の制御体積（u・v）でも同じ。1 セル進むと、質量の配置が、1 セルずれた同じ物（差 ≤ 1e-12）。
       流束の最小 ＝ C ÷ 密度比（軽い相だけが通る面：正である事）。
  (K3) 一様な並進：`u ≡ 1`・`v ≡ 0` を入れると、どの形でも（参照の中点則も）、1 ステップ後も同じ（差 ≤ 1e-10。見積もり：密度比 1e3 × 丸め 2e-16 × 反復の回数 ≈ 1e-12）。発散：どの形でも、終わりの値の離散の発散 ≤ 1e-10。
  (K4) 小区間 1 個の形 Pπ ＝ 形 P（同じ式）。外の反復（入る値を閉じる）が収束している（最後の修正 ≤ 1e-12）。等分 2 個を 2 回の半分のステップで進めた物とは、一致しない事（入る値の取り方が違う：差 ≥ 1e-8）。
  (K5 参照) 参照の列が収束している事：中点則で、C = C_ref と 2 C_ref の差（＝ d_ref）が、2 C_ref と 4 C_ref の差の 0.6 倍以下（斜め・そろった配置、密度比 1e3、擾乱 L・S）。
       〔線の見積もり：差の比が r なら、参照の誤差 ≤ d_ref × r ÷ (1 − r)。r ≤ 0.6 で 1.5 d_ref 以下：「3 × d_ref より小さい誤差は読まない」の内。2 次なら r = 0.25。〕
  (K7 別の族) 形 P（C = 1/1024）と参照の差が、形 P の列の差（C = 1/512 と 1/1024）の 3 倍以下（同じ 4 つ）。〔見積もり：1 次の減りなら、誤差 ≈ 列の差。2 次なら 1/3。別の極限へ向かっていれば、列の差が減っても、差は減らない。〕
  (K6) 事象の位相：そろった配置では、1 セル進む間に、質量の変わる率が折れる時刻（面の制御体積ごとの、質量の 2 階の差分が跳ぶ時刻）が、全ての行で同じ。斜めでは、行ごとに 1/3 ずつずれる（数え上げ）。
  (K8 満ち始め) 178.1 節の式：斜め `(a, b)` の縁が、セルの角から入って、x の向きに ξ セル進んだ時（`ξ ≤ b/a`）、セルの体積率 ＝ `(a ÷ 2b) ξ²`、その右の u の制御体積の質量 ＝ `ε + (1 − ε)(a ÷ 4b) ξ²`
       （ε ＝ 1 ÷ 密度比）。模型の質量と一致（差 ≤ 1e-12：面積の式の丸め）。そろった配置では、体積率 ＝ ξ（1 次）。
  (S1 感度) 物差しが、次数の違いを見る：そろった配置・密度比 1e3・擾乱 L で、形 P の誤差（C = 1/16）が、等分 16 の誤差の 1.5 倍以上。
  (S2 感度) エネルギーの物差し：終わりの射影を、質量を入れない射影（既知の違反）に替えると、エネルギーが増えるステップが在る（増え ≥ 1e-6 × エネルギー）。
見込み：P1（エネルギー）。ほかは測るだけの行（`ctrl`・`obl`・`kdec`）：上の読み方で読む。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve, null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

NGRID = 18
S0, WID = 0.13, 0.5
CS = (0.25, 0.125, 0.0625, 0.03125)
CREF = 1.0 / 8192
NPROC = 8


# ---------------------------------------------------------------- 幾何
def half_area(a, b, d, hx, hy):
    """長方形 [0, hx] × [0, hy] の中の、`a x + b y ≤ d` の部分の面積（a > 0、b ≥ 0）。配列 d。"""
    d = np.asarray(d, float)
    if b == 0.0:
        return np.clip(d / a, 0.0, hx) * hy
    p = lambda z: np.maximum(z, 0.0) ** 2                                  # noqa: E731
    ar = (p(d) - p(d - a * hx) - p(d - b * hy) + p(d - a * hx - b * hy)) / (2.0 * a * b)
    return np.where(d >= a * hx + b * hy, hx * hy, np.where(d <= 0.0, 0.0, ar))      # 満・空は、丸めなしで


class Geo:
    """帯の配置（N × N・周期）。位置 pos（x の向きのずれ。領域の長さの単位）。"""

    def __init__(self, mx, my, ratio, n=NGRID):
        self.mx, self.my, self.n, self.h, self.ratio = float(mx), float(my), n, 1.0 / n, ratio
        i = np.arange(n)
        self.X0, self.Y0 = np.meshgrid(i * self.h, i * self.h, indexing="ij")        # セルの左下の角

    def band_area(self, x0, y0, hx, hy, pos):
        """長方形（左下 x0, y0・幅 hx, hy）の中の、帯の面積。"""
        a, b = self.mx, self.my
        base = a * (x0 - pos) + b * y0
        tot = np.zeros_like(np.asarray(base, float))
        kmin = int(math.floor(np.min(base) - 1.0))
        kmax = int(math.ceil(np.max(base) + a * hx + b * hy + 1.0))
        for k in range(kmin, kmax + 1):
            tot += half_area(a, b, S0 + WID + k - base, hx, hy) - half_area(a, b, S0 + k - base, hx, hy)
        return tot

    def frac(self, pos):
        return self.band_area(self.X0, self.Y0, self.h, self.h, pos) / (self.h * self.h)

    def cell_mass(self, pos):
        return 1.0 / self.ratio + (1.0 - 1.0 / self.ratio) * self.frac(pos)         # 重い相 1・軽い相 1/密度比。体積 1

    def face_flux(self, pa, pb):
        """位置 pa → pb（pb > pa）の間に、x の面 i（x = i h）・行 j を通る質量（体積 1 のセルの単位）。"""
        dp = pb - pa
        ar = self.band_area(self.X0 - dp, self.Y0, dp, self.h, pa) / (self.h * self.h)   # 面の左の、幅 dp の帯状の領域（時刻 pa の配置）
        return dp / self.h / self.ratio + (1.0 - 1.0 / self.ratio) * ar

    def cv_mass(self, pos):
        mc = self.cell_mass(pos)
        mu = 0.5 * (mc + np.roll(mc, 1, 0))                                  # u の制御体積 (i, j)：セル i − 1 と i
        mv = 0.5 * (mc + np.roll(mc, 1, 1))                                  # v の制御体積 (i, j)：セル j − 1 と j
        return np.concatenate([mu.ravel(), mv.ravel()])

    def cv_flux(self, pa, pb):
        """制御体積ごとの、出る流束（x の向きの下流の境を通る質量）。"""
        Fx = self.face_flux(pa, pb)                                           # 面 i・行 j
        Fu = 0.5 * (Fx + np.roll(Fx, -1, 0))                                  # u の制御体積の右の境（セル i の中心）
        Fxr = np.roll(Fx, -1, 0)                                              # 面 i + 1
        Fv = 0.5 * (Fxr + np.roll(Fxr, 1, 1))                                 # v の制御体積の右の境（面 i + 1）：行 j − 1 と j
        return np.concatenate([Fu.ravel(), Fv.ravel()])


_OPS = {}


def ops(n=NGRID):
    """(D, Z, 上流の番号)。"""
    if n not in _OPS:
        idx = np.arange(n * n).reshape(n, n)
        D = np.zeros((n * n, 2 * n * n))
        for i in range(n):
            for j in range(n):
                c = idx[i, j]
                D[c, idx[(i + 1) % n, j]] += 1.0
                D[c, idx[i, j]] -= 1.0
                D[c, n * n + idx[i, (j + 1) % n]] += 1.0
                D[c, n * n + idx[i, j]] -= 1.0
        Z = null_space(D)
        up = np.concatenate([np.roll(idx, 1, 0).ravel(), n * n + np.roll(idx, 1, 0).ravel()])   # 上流（i − 1）の制御体積の番号
        _OPS[n] = (D, Z, up)
    return _OPS[n]


def coef(m0, m1, Fin, Fout):
    """形 P の係数 (W, X)（#518 の 94.1 節）。"""
    d = m1 / m0 - 1.0
    sm = np.abs(d) < 1e-8
    Lg = np.where(sm, 1.0 - 0.5 * d, np.log1p(d) / np.where(sm, 1.0, d))
    beta = Fout / m0
    big = np.abs(beta) > 1e-12
    W = np.where(big, -np.expm1(-beta * Lg) / np.where(big, beta, 1.0), Lg)
    return W, (1.0 - W) / Fin


# ---------------------------------------------------------------- 切り方
def part_uniform(q):
    return np.linspace(0.0, 1.0, q + 1)


def part_mass0(G, p0, p1, delta):
    """段 1 の形（事象を端に入れていない：定義どおりの案 A ではない。記録の再現の為に残す）：位置 p0 → p1 の 1 ステップを、どの制御体積の質量も、1 つの小区間で (1 + δ) 倍より多く変わらないように。θ の並び。"""
    out, th = [0.0], 0.0
    while th < 1.0 - 1e-13:
        m = G.cv_mass(p0 + th * (p1 - p0))

        def ok(s):
            m2 = G.cv_mass(p0 + (th + s) * (p1 - p0))
            return float(np.max(np.maximum(m2 / m, m / m2))) <= 1.0 + delta + 1e-12

        s = 1.0 - th
        if not ok(s):
            lo, hi = 0.0, s
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if ok(mid):
                    lo = mid
                else:
                    hi = mid
            s = lo
        if 1.0 - th - s < 0.25 * s:
            s = 1.0 - th
        th = min(1.0, th + s)
        out.append(th)
    return np.array(out)


def event_phases(G):
    """帯の縁が、格子の角を通る位置の、セルの中の位相（セルの単位。[0, 1) の並び）。"""
    out = set()
    for j in range(G.n):
        for se in (S0, S0 + WID):
            for k in range(int(G.mx)):
                out.add(round((((G.my * j * G.h - se - k) / G.mx) / G.h) % 1.0, 9) % 1.0)
    return sorted(out)


def events_between(G, p0, p1):
    """位置 p0 → p1 の間の、事象の位置（端は含まない）。"""
    out = []
    for ph in event_phases(G):
        c = math.floor(p0 / G.h - ph) - 1
        while (c + ph) * G.h < p1 - 1e-12 * G.h:
            x = (c + ph) * G.h
            if x > p0 + 1e-12 * G.h:
                out.append(x)
            c += 1
    return sorted(out)


def part_mass(G, p0, p1, delta):
    """案 A の切り方（全体で 1 つ。定義どおり）：事象の位置を端に入れ、その間を、どの制御体積の質量も、1 つの小区間で (1 + δ) 倍より多く変わらないように。θ の並び。delta = None：事象だけ。"""
    knots = [p0] + events_between(G, p0, p1) + [p1]
    pts = [p0]
    for a, b in zip(knots[:-1], knots[1:]):
        x = a
        while delta is not None and x < b:
            m = G.cv_mass(x)

            def ok(y):
                m2 = G.cv_mass(y)
                return float(np.max(np.maximum(m2 / m, m / m2))) <= 1.0 + delta + 1e-12

            if ok(b):
                break
            lo, hi = x, b
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if ok(mid):
                    lo = mid
                else:
                    hi = mid
            x = lo
            pts.append(x)
        pts.append(b)
    th = (np.array(pts) - p0) / (p1 - p0)
    th[0], th[-1] = 0.0, 1.0
    return th


def partition_for(G, p0, p1, form, par):
    if form == "P":
        return part_uniform(1)
    if form == "U":
        return part_uniform(par)
    if form == "A0":
        return part_mass0(G, p0, p1, par)
    return part_mass(G, p0, p1, par)


# ---------------------------------------------------------------- 1 ステップ
def step(G, u0, p0, p1, ths, bad_proj=False, info=None):
    """形 Pπ の 1 ステップ（小区間の端 ths。1 個なら形 P）。入る値は、上流の渡す値の、流束の重みの時間平均（外の反復で閉じる）。"""
    _D, Z, up = ops(G.n)
    q = len(ths) - 1
    pre = []
    Fsum = np.zeros(u0.size)
    mn = G.cv_mass(p0)
    for j in range(q):
        pa, pb = p0 + ths[j] * (p1 - p0), p0 + ths[j + 1] * (p1 - p0)
        F = G.cv_flux(pa, pb)
        Fin = F[up]
        mj, mn = mn, mn + Fin - F                                             # 小区間の終わりの質量は、流束から（収支が丸めなしで閉じる。式の質量との差は道具の行 K2）
        W, X = coef(mj, mn, Fin, F)
        Kc = cho_factor((Z.T / X[None, :]) @ Z)
        Mc = cho_factor(Z.T @ Z if bad_proj else (Z.T * mn[None, :]) @ Z)
        pre.append((mj, mn, F, Fin, W, X, Kc, Mc))
        Fsum += F
    c = u0[up].copy()
    for it in range(200):
        u, acc = u0.copy(), np.zeros(u0.size)
        for (mj, mn, F, Fin, W, X, Kc, Mc) in pre:
            v = Z @ cho_solve(Kc, Z.T @ ((W * u + (1.0 - W) * c) / X))
            acc += F * v
            rhs = mj * u + Fin * c - F * v
            u = Z @ cho_solve(Mc, Z.T @ (rhs / mn if bad_proj else rhs))
        cn = (acc / Fsum)[up]
        dc = float(np.abs(cn - c).max())
        c = cn
        if dc <= 1e-13 * max(1.0, float(np.abs(c).max())):
            break
    if info is not None:
        info["its"], info["dc"], info["m1"] = it + 1, dc, mn
    return u


_ZUP = {}


def step_mid(G, u0, p0, p1):
    """参照（別の族）：運動量の形の中点則。`m₁u₁ − m₀u₀ = F_in ū[上流] − F ū − 圧力`、`ū = (u₀ + u₁)/2`、`D u₁ = 0`。"""
    _D, Z, up = ops(G.n)
    if G.n not in _ZUP:
        _ZUP[G.n] = Z[up, :].copy()
    Zup = _ZUP[G.n]
    m0 = G.cv_mass(p0)
    F = G.cv_flux(p0, p1)
    Fin = F[up]
    m1 = m0 + Fin - F
    A = (Z.T * (m1 + 0.5 * F)[None, :]) @ Z - (Z.T * (0.5 * Fin)[None, :]) @ Zup
    b = Z.T @ ((m0 - 0.5 * F) * u0 + 0.5 * Fin * u0[up])
    return Z @ np.linalg.solve(A, b)


def march(mx, my, ratio, C, ic, form, par, off=0.0, n=NGRID, bad_proj=False):
    """帯が 1 セル進むまで（始めの位置は off セル）。返す：dict（終わりの値・エネルギーの列・小区間の数）。"""
    G = Geo(mx, my, ratio, n)
    nst = int(round(1.0 / C))
    u = init(G, ic, off * G.h)
    E0 = 0.5 * float(u @ (G.cv_mass(off * G.h) * u))
    cnt, dE, inf = [], [], {}
    for k in range(nst):
        p0, p1 = (off + k * C) * G.h, (off + (k + 1) * C) * G.h
        if form == "M":
            u = step_mid(G, u, p0, p1)
            continue
        ths = partition_for(G, p0, p1, form, par)
        cnt.append(len(ths) - 1)
        Ea = 0.5 * float(u @ (G.cv_mass(p0) * u))
        u = step(G, u, p0, p1, ths, bad_proj, inf)
        dE.append((0.5 * float(u @ (inf["m1"] * u)) - Ea) / E0)               # ステップの中の増え（終わりの質量は、そのステップの流束から）
    return {"u": u, "dE": dE, "cnt": cnt, "norm0": math.sqrt(2.0 * E0), "m1": G.cv_mass((off + nst * C) * G.h)}


M_Y = 2
OFFS = (0.0, 0.05, 0.10, 0.15, 0.20)


def front_node(G, pos, j):
    """行 j（節点の行 y = j h）で、帯の前の縁の先の、最初の節点の番号（縁の位置 ≤ 節点）。"""
    xf = pos + (S0 + WID - G.my * j * G.h) / G.mx
    return int(math.ceil(xf / G.h - 1e-9)) % G.n


def psi_band(G, ic, pos):
    """帯の模型（`482_74` の `y7_init`）と同じ型の擾乱の、流れ関数（節点）。"""
    n, h = G.n, G.h
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    cy = np.cos(2 * math.pi * M_Y * J / n)
    if ic == "S1":
        return np.cos(2 * math.pi * 2 * I / n) * cy * h
    psi = np.zeros((n, n))
    for j in range(n):
        psi[(front_node(G, pos, j) + 1) % n, j] = cy[0, j] * h
    return psi


def init(G, ic, pos=0.0):
    """始めの擾乱（離散の流れ関数から：発散 0）。S：滑らか。L：帯の前の縁の 1 つ先の節点の渦。L1・S1：帯の模型と同じ型（段 3）。"""
    n, h = G.n, G.h
    if ic in ("L1", "S1"):
        psi = psi_band(G, ic, pos)
        return np.concatenate([((np.roll(psi, -1, 1) - psi) / h).ravel(), (-(np.roll(psi, -1, 0) - psi) / h).ravel()])
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")                           # 節点 (i, j)
    if ic == "S":
        psi = np.sin(2 * math.pi * X) * np.cos(2 * math.pi * Y) / (2 * math.pi)
    else:
        f = G.frac(pos)
        j0 = n // 2
        row = f[:, j0]
        ii = [k for k in range(n) if row[k] > 1e-9 and row[(k + 1) % n] < 1e-9][0]     # 行 j0 の、帯の前の縁のセル
        psi = np.zeros((n, n))
        psi[(ii + 2) % n, j0] = h
    u = (np.roll(psi, -1, 1) - psi) / h                                       # u(i, j) = (ψ(i, j + 1) − ψ(i, j))/h
    v = -(np.roll(psi, -1, 0) - psi) / h
    return np.concatenate([u.ravel(), v.ravel()])


def werr(a, b):
    return float(np.sqrt(np.sum(a["m1"] * (a["u"] - b["u"]) ** 2)) / a["norm0"])


# ---------------------------------------------------------------- 並べて流す
def _job(args):
    return args, march(*args)


def run_many(jobs):
    import multiprocessing as mp
    jobs = [j for j in dict.fromkeys(jobs)]
    with mp.get_context("fork").Pool(min(NPROC, max(1, len(jobs)))) as pool:
        return dict(pool.imap_unordered(_job, jobs, chunksize=1))


def order(e):
    return math.log(e[0] / e[2]) / (2.0 * math.log(2.0)) if min(e[0], e[2]) > 0 else float("nan")


FORMS = (("形 P", ("P", None)), ("等分 4", ("U", 4)), ("等分 8", ("U", 8)), ("等分 16", ("U", 16)), ("案 A δ=1", ("A0", 1.0)), ("案 A δ=1/2", ("A0", 0.5)))   # 段 1（案 A は、事象を端に入れていない形）
FORMS2 = (("形 P", ("P", None)), ("等分 4", ("U", 4)), ("等分 8", ("U", 8)), ("等分 16", ("U", 16)), ("事象だけ", ("A", None)), ("案 A δ=1", ("A", 1.0)), ("案 A δ=1/2", ("A", 0.5)))


def table(mx, my, ratio, ics=("L", "S"), forms=FORMS):
    jobs = []
    for ic in ics:
        jobs += [(mx, my, ratio, CREF, ic, "M", None), (mx, my, ratio, 2 * CREF, ic, "M", None)]
        for _nm, fm in forms:
            jobs += [(mx, my, ratio, C, ic) + fm for C in CS]
    res = run_many(jobs)
    worstE = -1.0
    out = {}
    for ic in ics:
        ref = res[(mx, my, ratio, CREF, ic, "M", None)]
        dr = werr(res[(mx, my, ratio, 2 * CREF, ic, "M", None)], ref)
        print("（%g, %g）・密度比 %g・擾乱 %s（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (mx, my, ratio, ic, dr, 3.0 * dr))
        for nm, fm in forms:
            rs = [res[(mx, my, ratio, C, ic) + fm] for C in CS]
            e = [werr(r, ref) for r in rs]
            for r in rs:
                worstE = max(worstE, max(r["dE"]))
            od = float("nan") if min(e[0], e[2]) < 3.0 * dr else order(e)
            out[(ic, nm)] = (e, od, [float(np.mean(r["cnt"])) for r in rs], [int(max(r["cnt"])) for r in rs])
            print("    %-12s｜誤差 %s｜次数 %s｜小区間の数（平均）%s・（最大）%s" % (
                nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), "読めない（参照）" if od != od else "%.2f" % od,
                "・".join("%.2f" % float(np.mean(r["cnt"])) for r in rs), "・".join("%d" % max(r["cnt"]) for r in rs)), flush=True)
    print("    ステップごとのエネルギーの増え（÷ 始めのエネルギー）の最大：%+.2e" % worstE)
    return out, worstE


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def table3(mx, my, ratio, ics=("L1", "S1"), forms=FORMS2, offs=OFFS):
    """段 3 の表：帯の模型と同じ型の擾乱、始めの位置を 5 つずらした 5 本の、2 乗平均の平方根の誤差。"""
    jobs = []
    for ic in ics:
        for off in offs:
            jobs += [(mx, my, ratio, CREF, ic, "M", None, off), (mx, my, ratio, 2 * CREF, ic, "M", None, off)]
            for _nm, fm in forms:
                jobs += [(mx, my, ratio, C, ic) + fm + (off,) for C in CS]
    res = run_many(jobs)
    worstE, out = -1.0, {}
    for ic in ics:
        refs = [res[(mx, my, ratio, CREF, ic, "M", None, off)] for off in offs]
        dr = rms([werr(res[(mx, my, ratio, 2 * CREF, ic, "M", None, off)], rf) for off, rf in zip(offs, refs)])
        print("（%g, %g）・密度比 %g・擾乱 %s・ずらし %d 本の 2 乗平均（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (mx, my, ratio, ic, len(offs), dr, 3.0 * dr))
        for nm, fm in forms:
            per = [[werr(res[(mx, my, ratio, C, ic) + fm + (off,)], rf) for C in CS] for off, rf in zip(offs, refs)]
            e = [rms([pp[c] for pp in per]) for c in range(len(CS))]
            cn = [float(np.mean([np.mean(res[(mx, my, ratio, C, ic) + fm + (off,)]["cnt"]) for off in offs])) for C in CS]
            for C in CS:
                for off in offs:
                    worstE = max(worstE, max(res[(mx, my, ratio, C, ic) + fm + (off,)]["dE"]))
            od = float("nan") if min(e[0], e[2]) < 3.0 * dr else order(e)
            out[(ic, nm)] = (e, od, cn)
            print("    %-12s｜誤差 %s｜次数 %s｜小区間の数（平均）%s｜ずらしごとの次数 %s" % (
                nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), "読めない（参照）" if od != od else "%.2f" % od,
                "・".join("%.2f" % x for x in cn), "・".join("%.2f" % order(pp) for pp in per)), flush=True)
    print("    ステップごとのエネルギーの増え（÷ 始めのエネルギー）の最大：%+.2e" % worstE)
    return out, worstE


def measure_ctrl3():
    """測るだけ（段 3。読み方 (チ″)）：対照（そろった配置 (3, 0)）。擾乱 L1・S1（帯の模型と同じ型）、ずらし 5 本の平均。密度比 1e3。"""
    table3(3, 0, 1e3)


def measure_obl3():
    """測るだけ（段 3。読み方 (ツ″)(テ)。**対照 `ctrl3` が通った時だけ読む**）：斜め (3, 1)。擾乱 L1・S1、ずらし 5 本の平均。密度比 1e3・1e2。"""
    for ratio in (1e3, 1e2):
        table3(3, 1, ratio)


def measure_obl6():
    """測るだけ（段 3。読み方 (ニ)。**対照 `ctrl3` が通った時だけ読む**）：斜め (3, 1)。擾乱 L1・S1、ずらし 5 本の平均。密度比 1e4・1e6。"""
    for ratio in (1e4, 1e6):
        table3(3, 1, ratio)


TOOLS = {
    "K1": {"長さ": "該当しない：面積の式と数え上げ"},
    "K2": {"長さ": "N = 18、斜め・そろった配置、密度比 1e3、C = 1/4、全てのステップ"},
    "K3": {"長さ": "N = 18、斜め、密度比 1e3、C = 1/4、1 ステップ（形 P・等分 4・案 A）"},
    "K4": {"長さ": "N = 18、斜め、密度比 1e3、C = 1/4、1 ステップ"},
    "K5 参照": {"長さ": "N = 18、斜め・そろった配置、密度比 1e3、C = 1/2048・1/4096・1/8192（中点則）、1 セル"},
    "K7 別の族": {"長さ": "N = 18、斜め・そろった配置、密度比 1e3、形 P の C = 1/512・1/1024 と、中点則の C = 1/8192、1 セル"},
    "K6": {"長さ": "N = 18、斜め・そろった配置、1 セル（位置を 600 等分して数え上げ）"},
    "K8 満ち始め": {"長さ": "N = 18、斜め・そろった配置、密度比 1e3、ξ = 0.05・0.1・0.2・0.3（セル 1 つ）"},
    "K9 事象": {"長さ": "N = 18、斜め・そろった配置、密度比 1e3、1 セル進む間の全ての事象"},
    "K10 案 A の定義": {"長さ": "N = 18、斜め・そろった配置、密度比 1e3、C = 1/4・1/16、ずらし 5 本、全てのステップ、δ = 1・1/2"},
    "K11 擾乱": {"長さ": "N = 18、斜め・そろった配置、ずらし 5 本、全ての行"},
    "K12 参照（段 3）": {"長さ": "N = 18、斜め・そろった配置、密度比 1e3、擾乱 L1・S1、ずらし 0・3/20、C = 1/2048・1/4096・1/8192（中点則）"},
    "S1 感度": {"長さ": "N = 18、そろった配置、密度比 1e3、C = 1/16、1 セル"},
    "S2 感度": {"長さ": "N = 18、斜め、密度比 1e3、C = 1/4、全てのステップ"},
}

TY = "斜めの平らな帯の並進の、小さい 2 次元の模型（N = 18・周期の MAC・提供側・拘束つき。形 P・形 Pπ・案 A）"

PRED = {
    "P1（順 176 の補題 176-1：小区間の端は何でもよい。小区間の中の質量が 1 次式でなくても、式は、端の質量と流束だけで決まる）どの形も、ステップごとに、運動エネルギー `½Σ m u²` を増やさない": {
        "線": "斜め (3, 1)・そろった配置 (3, 0)、密度比 1e2・1e3・1e6、C = 1/4・1/16、形 P・等分 8・段 1 の形 A0（δ = 1・1/2）・事象だけ・案 A（δ = 1・1/2）、擾乱 L・S（と、密度比 1e3・擾乱 L1・ずらし 3/20 の、形 P・事象だけ・案 A）：全てのステップで、ステップの中のエネルギーの増え（終わりの質量は、そのステップの流束から）÷ 始めのエネルギー ≤ 1e-8",
        "見積もり": "補題 127-1・128-1・176-1 の収支（小区間ごとに圧力の仕事 0・射影は直交・入る値は流束の重みの時間平均で Jensen）。丸めは、密度比（1e6）× ε（2e-16）＝ 2e-10 の程度、外の反復の打ち切り（入る値の修正 1e-13）は、それより小さい。線 1e-8（既知の違反 S2 は、試しで 0.76）",
        "感度": "S2 感度",
        "時刻": "該当しない（ステップごとの量）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": {"格子": "N = 18", "帯": "幅 1/2 周期・3 本", "運ぶ値": "提供側", "粘性": "0"},
        "軸": {"密度比": [1e2, 1e6], "配置": [0, 1]},
        "最小": {TY: "該当しない：見積もりではなく、補題（収支の式）"},
        "参照": "無い：エネルギーそのもの（参照の解を使わない）",
        "切り方": "無い：全ての制御体積の和",
    },
}


def tools():
    ok = {}
    rng = np.random.default_rng(3)
    w = 0.0
    g = (np.arange(400) + 0.5) / 400
    GX, GY = np.meshgrid(g, g, indexing="ij")
    for _ in range(6):
        a, b = rng.uniform(0.5, 3.0), rng.uniform(0.0, 3.0)
        d = rng.uniform(-0.5, a + b + 0.5)
        w = max(w, abs(float(half_area(a, b, d, 1.0, 1.0)) - float(np.mean(a * GX + b * GY <= d))))
    G = Geo(3, 1, 1e3)
    w2 = max(abs(float(G.frac(p).sum()) - G.n * G.n * WID) for p in (0.0, 0.0131, 0.0277))
    ok["K1"] = w <= 2e-3 and w2 <= 1e-12 * G.n * G.n
    print("(K1) 面積の式 − 数え上げ %.1e、体積率の和 − N²/2 %.1e  %s" % (w, w2, "当たり" if ok["K1"] else "外れ"))
    w, w3, w4 = 0.0, 0.0, 1e9
    _D, Z, up = ops()
    for mx, my in ((3, 1), (3, 0)):
        G = Geo(mx, my, 1e3)
        for k in range(4):
            p0, p1 = k * 0.25 * G.h, (k + 1) * 0.25 * G.h
            Fx = G.face_flux(p0, p1)
            w = max(w, float(np.abs(G.cell_mass(p1) - G.cell_mass(p0) - (Fx - np.roll(Fx, -1, 0))).max()))
            F = G.cv_flux(p0, p1)
            w = max(w, float(np.abs(G.cv_mass(p1) - G.cv_mass(p0) - (F[up] - F)).max()))
            w4 = min(w4, float(F.min()) * 1e3 / 0.25)
        w3 = max(w3, float(np.abs(G.cell_mass(G.h) - np.roll(G.cell_mass(0.0), 1, 0)).max()))
    ok["K2"] = w <= 1e-12 and w3 <= 1e-12 and w4 >= 0.999
    print("(K2) 保存：式の質量の変化 − 流束の差 %.1e、1 セル進んだ配置 − 1 セルずらした配置 %.1e、流束の最小 ÷（C ÷ 密度比）%.6f  %s" % (w, w3, w4, "当たり" if ok["K2"] else "外れ"))
    G = Geo(3, 1, 1e3)
    n2 = G.n * G.n
    one = np.concatenate([np.ones(n2), np.zeros(n2)])
    w, wd = 0.0, 0.0
    u0 = init(G, "L")
    D = ops()[0]
    for fm in (("P", None), ("U", 4), ("A", 1.0)):
        ths = partition_for(G, 0.0, 0.25 * G.h, *fm)
        w = max(w, float(np.abs(step(G, one, 0.0, 0.25 * G.h, ths) - one).max()))
        wd = max(wd, float(np.abs(D @ step(G, u0, 0.0, 0.25 * G.h, ths)).max()))
    w = max(w, float(np.abs(step_mid(G, one, 0.0, 0.25 * G.h) - one).max()))
    wd = max(wd, float(np.abs(D @ step_mid(G, u0, 0.0, 0.25 * G.h)).max()))
    ok["K3"] = w <= 1e-10 and wd <= 1e-10
    print("(K3) 一様な並進のずれ %.1e、終わりの値の発散 %.1e  %s" % (w, wd, "当たり" if ok["K3"] else "外れ"))
    inf = {}
    a = step(G, u0, 0.0, 0.25 * G.h, part_uniform(1), info=inf)
    b = step(G, u0, 0.0, 0.25 * G.h, partition_for(G, 0.0, 0.25 * G.h, "P", None))
    two = step(G, u0, 0.0, 0.25 * G.h, part_uniform(2))
    half = step(G, step(G, u0, 0.0, 0.125 * G.h, part_uniform(1)), 0.125 * G.h, 0.25 * G.h, part_uniform(1))
    dd = float(np.abs(two - half).max())
    ok["K4"] = float(np.abs(a - b).max()) <= 1e-14 and inf["dc"] <= 1e-12 and dd >= 1e-8
    print("(K4) 小区間 1 個 − 形 P %.1e、外の反復 %d 回・最後の修正 %.1e、等分 2 個 − 半分のステップ 2 回 %.1e（0 でない）  %s" % (
        float(np.abs(a - b).max()), inf["its"], inf["dc"], dd, "当たり" if ok["K4"] else "外れ"))
    jobs = [(mx, my, 1e3, c, ic, "M", None) for mx, my in ((3, 1), (3, 0)) for ic in ("L", "S") for c in (CREF, 2 * CREF, 4 * CREF)]
    jobs += [(mx, my, 1e3, c, ic, "P", None) for mx, my in ((3, 1), (3, 0)) for ic in ("L", "S") for c in (1.0 / 512, 1.0 / 1024)]
    jobs += [(3, 0, 1e3, 0.0625, "L", "P", None), (3, 0, 1e3, 0.0625, "L", "U", 16)]
    res = run_many(jobs)
    conv, cross, outs, outs7 = True, True, [], []
    for mx, my in ((3, 1), (3, 0)):
        for ic in ("L", "S"):
            r1, r2, r4 = (res[(mx, my, 1e3, c, ic, "M", None)] for c in (CREF, 2 * CREF, 4 * CREF))
            d2, d1 = werr(r2, r1), werr(r4, r2)
            conv = conv and d2 <= 0.6 * d1
            outs.append("（%d, %d）・%s %.2e → %.2e" % (mx, my, ic, d1, d2))
            pa, pb = res[(mx, my, 1e3, 1.0 / 512, ic, "P", None)], res[(mx, my, 1e3, 1.0 / 1024, ic, "P", None)]
            dP, eP = werr(pa, pb), werr(pb, r1)
            cross = cross and eP <= 3.0 * dP
            outs7.append("（%d, %d）・%s 列の差 %.2e・参照との差 %.2e" % (mx, my, ic, dP, eP))
    ok["K5 参照"] = bool(conv)
    print("(K5 参照) 中点則の列の差（C = 1/2048 と 1/4096 → 1/4096 と 1/8192 ＝ d_ref）：%s  %s" % ("｜".join(outs), "当たり" if conv else "外れ"))
    ok["K7 別の族"] = bool(cross)
    print("(K7 別の族) 形 P（C = 1/1024）：%s  %s" % ("｜".join(outs7), "当たり" if cross else "外れ"))
    ph = {}
    for mx, my in ((3, 1), (3, 0)):
        G = Geo(mx, my, 1e3)
        ps = np.linspace(0.0, G.h, 601)
        M = np.array([G.cv_mass(p)[:n2].reshape(G.n, G.n) for p in ps])       # u の制御体積
        d2 = np.abs(M[2:] - 2 * M[1:-1] + M[:-2])
        jump = np.abs(np.diff(d2, axis=0))                                    # 2 階の差分の跳び ＝ 率の折れ
        thr = 0.2 * jump.max()
        rows = []
        for j in range(G.n):
            t = np.nonzero(jump[:, :, j].max(axis=1) > thr)[0]
            rows.append(tuple(sorted(set(int(round(3 * (x + 1.5) / 600.0 * 2)) % 6 for x in t))))   # 位相を 1/6 の刻みで
        ph[(mx, my)] = len(set(rows))
    ok["K6"] = ph[(3, 0)] == 1 and ph[(3, 1)] == 3
    print("(K6) 率が折れる位相の、行ごとの型の数：そろった配置 %d（1 のはず）、斜め %d（3 のはず）  %s" % (ph[(3, 0)], ph[(3, 1)], "当たり" if ok["K6"] else "外れ"))
    w, wl = 0.0, 0.0
    G = Geo(3, 1, 1e3)
    i0, j0, eps = 7, 4, 1e-3
    pe = (i0 * G.h + (j0 * G.h - S0 - WID) / 3.0) % (1.0 / 3.0)               # セル (i0, j0) の左下の角に、前の縁が着く位置
    for xi in (0.05, 0.1, 0.2, 0.3):
        w = max(w, abs(float(G.frac(pe + xi * G.h)[i0, j0]) - 1.5 * xi * xi))
        mu = G.cv_mass(pe + xi * G.h)[:n2].reshape(G.n, G.n)[i0 + 1, j0]
        w = max(w, abs(float(mu) - (eps + (1.0 - eps) * 0.75 * xi * xi)))
    G0 = Geo(3, 0, 1e3)
    pe0 = (i0 * G0.h - (S0 + WID) / 3.0) % (1.0 / 3.0)
    for xi in (0.05, 0.1, 0.2, 0.3):
        wl = max(wl, abs(float(G0.frac(pe0 + xi * G0.h)[i0, j0]) - xi))
    ok["K8 満ち始め"] = w <= 1e-12 and wl <= 1e-12
    print("(K8 満ち始め) 斜め：体積率 − (a/2b)ξ²・質量 − (ε + (1 − ε)(a/4b)ξ²) の最大 %.1e、そろった配置：体積率 − ξ の最大 %.1e  %s" % (w, wl, "当たり" if ok["K8 満ち始め"] else "外れ"))
    w_in, w_x, nph = 0.0, 1e9, []
    for mx, my in ((3, 1), (3, 0)):
        Gk = Geo(mx, my, 1e3)
        nph.append(len(event_phases(Gk)))
        kn = [0.0] + events_between(Gk, 0.0, Gk.h) + [Gk.h]
        for a_, b_ in zip(kn[:-1], kn[1:]):
            xs = a_ + (b_ - a_) * np.array([0.1, 0.35, 0.6, 0.85])
            mm = np.array([Gk.cv_mass(x) for x in xs])
            w_in = max(w_in, float(np.abs(mm[3] - 3 * mm[2] + 3 * mm[1] - mm[0]).max()))
        for e_ in kn[1:-1]:
            dd = 0.02 * Gk.h
            mm = np.array([Gk.cv_mass(e_ + t * dd) for t in (-1.0, 0.0, 1.0, 2.0)])           # 折れに対して非対称な 4 点（対称だと、1 次の折れの 3 階の差分は 0）
            w_x = min(w_x, float(np.abs(mm[3] - 3 * mm[2] + 3 * mm[1] - mm[0]).max()))
    ok["K9 事象"] = w_in <= 1e-12 and w_x >= 1e-6 and nph == [3, 1]
    print("(K9 事象) 事象の間の、質量の 3 階の差分の最大 %.1e（2 次式なら 0）、事象をまたぐ 3 階の差分の最小 %.1e（0 でない）、位相の数：斜め %d・そろった配置 %d  %s" % (
        w_in, w_x, nph[0], nph[1], "当たり" if ok["K9 事象"] else "外れ"))
    okA, wr, nchk = True, 0.0, 0
    for mx, my in ((3, 1), (3, 0)):
        Gk = Geo(mx, my, 1e3)
        for C in (0.25, 0.0625):
            for off in OFFS:
                for k in range(int(round(1.0 / C))):
                    p0, p1 = (off + k * C) * Gk.h, (off + (k + 1) * C) * Gk.h
                    ev = [(x - p0) / (p1 - p0) for x in events_between(Gk, p0, p1)]
                    for dl in (1.0, 0.5):
                        ths = part_mass(Gk, p0, p1, dl)
                        okA = okA and all(float(np.min(np.abs(ths - t))) <= 1e-9 for t in ev) and bool(np.all(np.diff(ths) > 0))
                        ms = [Gk.cv_mass(p0 + t * (p1 - p0)) for t in ths]
                        wr = max(wr, max(float(np.max(np.maximum(b_ / a_, a_ / b_))) - (1.0 + dl) for a_, b_ in zip(ms[:-1], ms[1:])))
                        nchk += 1
    ok["K10 案 A の定義"] = bool(okA) and wr <= 1e-9
    print("(K10 案 A の定義) %d 個のステップ：端の並びが、全ての事象の時刻を含む %s、質量の比 − (1 + δ) の最大 %+.1e  %s" % (nchk, "はい" if okA else "いいえ", wr, "当たり" if ok["K10 案 A の定義"] else "外れ"))
    wdv, okL, nrow = 0.0, True, 0
    Dm = ops()[0]
    for mx, my in ((3, 1), (3, 0)):
        Gk = Geo(mx, my, 1e3)
        for off in OFFS:
            for ic in ("L1", "S1"):
                wdv = max(wdv, float(np.abs(Dm @ init(Gk, ic, off * Gk.h)).max()))
            fr = Gk.frac(off * Gk.h)
            for j in range(Gk.n):
                i_f = front_node(Gk, off * Gk.h, j)
                okL = okL and fr[i_f, j] == 0.0 and fr[(i_f - 1) % Gk.n, j] > 0.0
                nrow += 1
    ok["K11 擾乱"] = wdv <= 1e-12 and bool(okL)
    print("(K11 擾乱) L1・S1 の発散の最大 %.1e、L1 の節点の位置（%d 行：左のセルは帯の外・その左は帯に掛かる）%s  %s" % (wdv, nrow, "はい" if okL else "いいえ", "当たり" if ok["K11 擾乱"] else "外れ"))
    jobs3 = [(mx, my, 1e3, c, ic, "M", None, off) for mx, my in ((3, 1), (3, 0)) for ic in ("L1", "S1") for off in (0.0, 0.15) for c in (CREF, 2 * CREF, 4 * CREF)]
    res3 = run_many(jobs3)
    conv3, outs3 = True, []
    for mx, my in ((3, 1), (3, 0)):
        for ic in ("L1", "S1"):
            for off in (0.0, 0.15):
                r1, r2, r4 = (res3[(mx, my, 1e3, c, ic, "M", None, off)] for c in (CREF, 2 * CREF, 4 * CREF))
                d2, d1 = werr(r2, r1), werr(r4, r2)
                conv3 = conv3 and d2 <= 0.6 * d1
                outs3.append("（%d, %d）・%s・%.2f %.2e → %.2e" % (mx, my, ic, off, d1, d2))
    ok["K12 参照（段 3）"] = bool(conv3)
    print("(K12 参照（段 3）) 中点則の列の差（→ の右が d_ref）：%s  %s" % ("｜".join(outs3), "当たり" if conv3 else "外れ"))
    ref = res[(3, 0, 1e3, CREF, "L", "M", None)]
    eP, eU = werr(res[(3, 0, 1e3, 0.0625, "L", "P", None)], ref), werr(res[(3, 0, 1e3, 0.0625, "L", "U", 16)], ref)
    ok["S1 感度"] = eP >= 1.5 * eU
    print("(S1 感度) そろった配置・密度比 1e3・L・C = 1/16：形 P の誤差 %.3e、等分 16 の誤差 %.3e（比 %.2f）  %s" % (eP, eU, eP / eU, "当たり" if ok["S1 感度"] else "外れ"))
    r = march(3, 1, 1e3, 0.25, "L", "P", None, bad_proj=True)
    v = max(r["dE"])
    ok["S2 感度"] = v >= 1e-6
    print("(S2 感度) 質量を入れない射影：エネルギーの増え ÷ 始めのエネルギー の最大 %+.3e  %s" % (v, "当たり" if ok["S2 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    jobs = []
    for mx, my in ((3, 1), (3, 0)):
        for ratio in (1e2, 1e3, 1e6):
            for C in (0.25, 0.0625):
                for ic in ("L", "S"):
                    for fm in (("P", None), ("U", 8), ("A0", 1.0), ("A0", 0.5), ("A", None), ("A", 1.0), ("A", 0.5)):
                        jobs.append((mx, my, ratio, C, ic) + fm)
    for mx, my in ((3, 1), (3, 0)):                                           # 段 3 の擾乱・ずらし
        for C in (0.25, 0.0625):
            for fm in (("P", None), ("A", None), ("A", 1.0), ("A", 0.5)):
                jobs.append((mx, my, 1e3, C, "L1") + fm + (0.15,))
    res = run_many(jobs)
    worst = max(max(r["dE"]) for r in res.values())
    for mx, my in ((3, 1), (3, 0)):
        for ratio in (1e2, 1e3, 1e6):
            ws = [max(r["dE"]) for k, r in res.items() if k[0] == mx and k[1] == my and k[2] == ratio]
            w = max(ws)
            print("    （%d, %d）・密度比 %-6g：エネルギーの増え ÷ 始めのエネルギー の最大 %+.2e（%d 本）" % (mx, my, ratio, w, len(ws)), flush=True)   # 本数は数える（head aa8b266 までの印字「56 本」「32 本」は誤り：28 本・16 本）
    print("P1：エネルギーの増えの最大 %+.2e（線 1e-8）  %s" % (worst, "当たり" if worst <= 1e-8 else "外れ"))
    return {keys[0]: bool(worst <= 1e-8)}


def measure_ctrl():
    """測るだけ（178.2 節。読み方 (チ)）：対照（そろった配置 (3, 0)・N = 18）。密度比 1e3・1e2、擾乱 L・S。誤差（共通の参照に対して。C = 1/4・1/8・1/16・1/32）、次数、小区間の数。"""
    for ratio in (1e3, 1e2):
        table(3, 0, ratio)


def measure_obl():
    """測るだけ（178.3 節。読み方 (ツ)(テ)）：斜め (3, 1)・N = 18。密度比 1e3・1e2、擾乱 L・S。誤差（共通の参照に対して）、次数、小区間の数（1 ステップの平均・最大）。"""
    for ratio in (1e3, 1e2):
        table(3, 1, ratio)


def measure_ctrl2():
    """測るだけ（段 2。読み方 (チ′)）：対照（そろった配置 (3, 0)）の取り直し。案 A は定義どおり（事象を端に入れる）。密度比 1e3・1e2、擾乱 L・S。"""
    for ratio in (1e3, 1e2):
        table(3, 0, ratio, forms=FORMS2)


def measure_obl2():
    """測るだけ（段 2。読み方 (ツ)(テ)）：斜め (3, 1) の取り直し。案 A は定義どおり。密度比 1e3・1e2、擾乱 L・S。"""
    for ratio in (1e3, 1e2):
        table(3, 1, ratio, forms=FORMS2)


def measure_count():
    """測るだけ（178.3 節。読み方 (ヌ)）：案 A（δ = 1・1/2）の、1 ステップの小区間の数の平均・最大（帯が 1 セル進む間）。解きは無い。見積もりの硬さも印字。"""
    for mx, my in ((3, 1), (3, 0)):
        for ratio in (1e2, 1e3, 1e4, 1e6):
            G = Geo(mx, my, ratio)
            stiff = math.sqrt(ratio * mx / (4.0 * my)) if my else 0.5 * ratio
            outs = []
            for C in CS:
                nst = int(round(1.0 / C))
                for delta in (1.0, 0.5):
                    cn = [len(part_mass(G, k * C * G.h, (k + 1) * C * G.h, delta)) - 1 for k in range(nst)]
                    outs.append("C=1/%d δ=%g 平均 %.2f 最大 %d" % (nst, delta, float(np.mean(cn)), max(cn)))
                ev = [len(events_between(G, k * C * G.h, (k + 1) * C * G.h)) for k in range(nst)]
                outs.append("C=1/%d 事象 平均 %.2f" % (nst, float(np.mean(ev))))
            print("（%d, %d）・密度比 %-6g（見積もりの硬さ ÷ C ＝ %.1f）｜%s" % (mx, my, ratio, stiff, "｜".join(outs)), flush=True)


def measure_kdec():
    """測るだけ（178.4 節。読み方 (ナ)）：式 (E2′) の `K = Eᵀ𝒫_ref E`（基準の質量 ＝ ステップの始め。斜め・密度比 1e3・C = 1/4 の最初のステップ）。S ＝ そのステップで質量が 1e-9 より多く変わる u の制御体積。
    `|K_ij| ÷ √(K_ii K_jj)` の、行の差 d（周期で折り返した）ごとの最大。対照：そろった配置。S の大きさも。"""
    for mx, my in ((3, 1), (3, 0)):
        G = Geo(mx, my, 1e3)
        _D, Z, _up = ops()
        n, n2 = G.n, G.n * G.n
        m0, m1 = G.cv_mass(0.0), G.cv_mass(0.25 * G.h)
        Pr = Z @ np.linalg.solve((Z.T * m0[None, :]) @ Z, Z.T)
        S = np.nonzero(np.abs(m1 - m0)[:n2] > 1e-9 * m0[:n2])[0]
        K = Pr[np.ix_(S, S)]
        dg = np.sqrt(np.diag(K))
        Kn = np.abs(K) / dg[:, None] / dg[None, :]
        jj = S % n
        ii = S // n
        row = {}
        for a in range(len(S)):
            for b in range(len(S)):
                if a == b:
                    continue
                d = min((jj[a] - jj[b]) % n, (jj[b] - jj[a]) % n)
                row[d] = max(row.get(d, 0.0), float(Kn[a, b]))
        same = max((float(Kn[a, b]) for a in range(len(S)) for b in range(len(S)) if a != b and jj[a] == jj[b]), default=0.0)
        print("（%d, %d）：S の大きさ %d（u の制御体積 %d 個のうち）｜同じ行の中の最大 %.3f｜行の差 d ごとの最大：%s" % (
            mx, my, len(S), n2, same, "・".join("d=%d %.3f" % (d, row[d]) for d in sorted(row) if d >= 1)), flush=True)
        _ = ii


if __name__ == "__main__":
    entry12(tools, main, {"ctrl": measure_ctrl, "obl": measure_obl, "kdec": measure_kdec, "ctrl2": measure_ctrl2, "obl2": measure_obl2, "obl6": measure_obl6, "count": measure_count, "ctrl3": measure_ctrl3, "obl3": measure_obl3}, PRED, TOOLS, __file__)
