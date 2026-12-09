"""#482 順 131（B 7470793905、#145 の B 7470789413 の 3 の (ii)。行：G2）：形 P ＋ 帯だけの小区間の圧力（形 Ploc）を、「全体の圧力の解き + 帯の小さい系」に分けて解いた時の費用。#518 の 96 節。門つき（`_template.entry10`）。
**模型まで。採用の提案ではない。凍結した形（時間の重みを含む）には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物：**CCD ではない**。
分けて解く作り（96.1 節。1 ステップ）
  未知数：入る値 c（制御体積ごと）と、帯の外の圧力 p̄（外のセル）。帯のセルの圧力（小区間ごと）は、c・p̄ を与えた時の「掃き」の中で、帯の小さい系として解く。
  掃き S(c, p̄)：q 個の小区間を順に進める（小区間ごとに、帯の小さい系の解きが 2 回：拘束つきの解き + 帯への射影）。出す物：渡す値の時間平均 `⟨u⟩`、流束の重みつきの和 `Σ_j F_j v_j`、終わりの値。
  閉じる式：`c = (上流の Σ_j F_j v_j) ÷ F_in`、`D_外⟨u⟩ = 0`。c・p̄ について線形（掃きがアフィン）。
  反復：この線形の式を、前処理つきの GMRES で解く。前処理：c の塊は恒等、p̄ の塊は、**ステップの係数 X の、ふつうの変数係数の Poisson の作用素 `D_外 X D_外ᵀ` の逆**（＝ 全体の圧力の解き 1 回）。
    1 回の反復 ＝ 掃き 1 回（帯の小さい系 `2q` 回）＋ 全体の圧力の解き 1 回。ステップの終わりに、全体の射影（全体の圧力の解き 1 回）。
  **1 ステップの全体の圧力の解きの回数 ＝ 反復の回数 + 1。** 形 P（帯が空・q = 1）も、同じ作りで数える（形 P の連立の式も、入る値と圧力の結びを反復で解く事になる）。
  〔p̄ の定数の分（`D_外ᵀ` の零空間）は、`D_外ᵀ` の像の正規直交の基底 U の上で解く：`f̄ = U z`、拘束は `Uᵀ⟨u⟩ = 0`。前処理は `−(UᵀXU)⁻¹`。〕
読む物：反復の回数（**止める基準：その反復の解から作った 1 ステップの終わりの値と、直接の解の終わりの値の差〔質量のノルム・相対〕が、線以下**。線は、1 セル分の解の誤差が、直接解いた時の 1.1 倍以下になる、いちばん粗い値）、1 セル進む間の全体の圧力の解きの回数、同じ誤差に届く時の、形 P（刻みを細かくする）との比。密度比 100・1e3、擾乱 L、a = 0。小区間・帯は順 130 の規則 R（q = 8・16、w = 2）。
道具の行（`--tools`）
  (K1) この台本の部品（`pieces`）から直接解いた 1 ステップの写像 ＝ `482_c_band_book_spec.py` の `p_loc_g`（密度比 100・C = 1/4・q = 8・w = 2 と、帯が空・q = 1：差 ≤ 丸めの線 × q）。
  (K2) 形 P（帯が空・q = 1）では、p̄ の塊が `−UᵀXU` に厳密に等しい（前処理が、その塊の厳密な逆：差 ≤ 1e-10 相対）。
  (K3 感度) GMRES の数え方の既知の答え（反復の回数の物差しが、1 回と 3 回を見分ける）（前処理した残りの線 1e-10 で）：恒等の式（前処理が厳密な逆）で、反復 1 回。対角の式（固有値が 3 種）で、3 回。
  (K4) 反復の解の確かめ：前処理した残りの線 1e-10 で解いた c・p̄ から作った 1 ステップの終わりの値が、直接の解と一致（相対 ≤ 1e-7。密度比 100・C = 1/4・全てのステップ・乱数の u₀）。
  (M0) 最小の組（印字）：密度比 100。形 P（C = 1/4〜1/256）と、形 Ploc(8, 2)（C = 1/4〜1/32）の費用の点：反復を止める線は、「1 セル分の解の誤差が、直接解いた時の誤差の 1.1 倍以下」になる、いちばん粗い線
       （1e-2・1e-3・…・1e-8 の中から）。反復の回数、1 セル進む間の全体の圧力の解きの回数、定常の反復の収束の率（`I − P⁻¹M` のスペクトル半径）。同じ誤差に届く時の、形 P ÷ 形 Ploc の回数の比（形 P の表を両対数で内挿）。
見込み：下の PRED。**段 1（dc7b8b4〜d69c78f）は、作りの見込み S0 だけ。段 2（このコミット）で、M0（密度比 100：低下の在る升目）の後に、密度比 1e3 の見込み T1・T2 を足して固定した。**

実行の記録
  2026-12-07 段 1（dc7b8b4）`--tools`（3 秒）：**K4 が外れ**（「届いたか」の印が偽）。K1 4.4e-14、K2 2.2e-17、K3 1 回・3 回は当たり。
    **原因：D の道具の誤り**。「届いたか」を scipy の GMRES の戻りの印で判定していた：その印は、前処理した残りでの判定で、線の境で偽になる事が在る
    （密度比 100・C = 1/4・k = 0 の 1 組で確かめた：線 1e-10 で 19 回、本当の残り 9.0e-11、直接の解との差 8.2e-11 なのに印は真、線 1e-8 では本当の残り 1.0e-08 で印は偽）。解そのものは合っている。
    直し（段 1b）：届いたかを、前処理しない本当の残り `‖M x − b‖ ÷ ‖b‖ ≤ 2 × 線` で判定する。反復の数え方（K3）は変えていない。**読む行は、まだ 1 度も流していない。**
    〔M0 の印字（段 1 の版。届いたかの判定の前の数え方は同じ）は、段 1b の流し直しの値を記録する。〕
  2026-12-07 段 1b（ba02511）`--tools`：K1〜K4 は当たり（K4 8.0e-12）。**M0 の途中で止まった**（形 P の反復で、本当の残りが `2 × 線` を越えるステップが在る：scipy の GMRES は前処理した残りで止まり、
    前処理しない残りは、それより大きく成り得る）。**「どの残りで止めるか」が、費用の読みの定義そのもの**：段 1c で、止める基準を「その反復の解から作った、1 ステップの終わりの値の誤差」に替えた
    （自前の Arnoldi で、反復ごとの解を取り出す。数え方の既知の答え K3 は同じ）。見込み S0 の線の語も、この基準に合わせた（読む前）。
  2026-12-07 段 1c（ebcb007）`--tools`：K1〜K4 は当たり、M0 も印字された（密度比 100：線 1e-3・1e-6 の反復の回数は、形 P と形 Ploc(8, 2) でほぼ同じ：ステップの平均 3.5・2.1・2.0・1.0 と 3.2・2.1・2.0・1.0〔線 1e-3〕）。
    **門が止めた**：感度の行（鍵の名に「感度」）が無かった（K3 を、見込みの「感度」に名指していた）。段 1d：K3 を「K3 感度」に。
    あわせて、**止める線の選び方を、費用の読みに合わせた**（段 1c の「線 1e-3・1e-6 の 2 通り」は、誤差との対応が無かった：ステップごとの終わりの値の線 1e-3 では、1 セル分の誤差が、時間の誤差より大きくなる）：
    線を粗い方から試し、1 セル分の解の誤差が、直接解いた時の誤差の 1.1 倍以下になる最初の線を採る（`cost_point`）。読む行は、まだ 1 度も流していない。
  2026-12-07 段 1d（d69c78f）`--tools`（17 秒）：4 行とも当たり（K1 4.4e-14、K2 2.2e-17、K3 感度 1 回・3 回、K4 8.0e-12）。
    M0（密度比 100。誤差｜止める線｜反復のステップの平均｜1 セル進む間の全体の圧力の解き）
      形 P：C = 1/4 2.210e-03｜1e-03｜3.50｜18。1/8 7.514e-04｜1e-04｜3.38｜35。1/16 2.694e-04｜1e-04｜2.06｜49。1/32 7.239e-05｜1e-04｜2.00｜96。1/64 1.334e-05｜1e-06｜2.56｜228。1/128 2.358e-06｜1e-07｜2.87｜495。1/256 5.004e-07｜1e-08｜3.01｜1026。
      形 Ploc(8, 2)：C = 1/4 1.431e-03｜1e-03｜3.25｜17。1/8 4.039e-04｜1e-04｜3.12｜33。1/16 1.143e-04｜1e-05｜3.06｜65。1/32 3.116e-05｜1e-06｜3.16｜133。定常の反復の率：形 P 0.39〜0.045、形 Ploc 0.29〜0.20。
      同じ誤差での、形 P ÷ 形 Ploc の全体の圧力の解きの回数：1.38・1.30・1.17・1.11（C = 1/4・1/8・1/16・1/32）。
  2026-12-07 段 2（136ddf2）`--tools`（4 行とも当たり）。`--read`（34 秒）：見込み 3 本、外れ 0 本。`--ack … 0`。
    S0：差の最大 1.4e-09、GMRES は全て届いた：当たり。
    密度比 1e3（誤差｜止める線｜反復のステップの平均・最大｜全体の圧力の解き）
      形 P：C = 1/4 1.626e-03｜1e-03｜3.75・6｜19。1/8 6.076e-04｜1e-04｜3.38・6｜35。1/16 3.120e-04｜1e-04｜2.19・5｜51。1/32 1.702e-04｜1e-04｜2.03・3｜97。1/64 8.158e-05｜1e-05｜2.02・3｜193。1/128 3.402e-05｜1e-05｜2.00・2｜384。1/256 1.052e-05｜1e-06｜2.00・2｜768。
      形 Ploc(16, 2)：C = 1/4 1.100e-03｜1e-03｜3.25・4｜17。1/8 3.007e-04｜1e-04｜3.25・5｜34。1/16 7.829e-05｜1e-05｜3.12・5｜66。1/32 2.184e-05｜1e-06｜3.06・4｜130。
    T1：同じ誤差での 形 P ÷ 形 Ploc ＝ 1.42・1.56・3.02・3.84（形 P の回数 24・53・199・499）：当たり。T2：反復のステップの平均の最大 3.75（形 P）・3.25（形 Ploc）：当たり。
  2026-12-07 `--measure a23`（24 秒。形 Ploc〔規則 R〕・止める線 1e-6）：反復のステップの平均：密度比 100：a = 2/3 6.75・5.38・4.44・3.75、a = 0 7.00・5.25・4.06・3.16。1e3：a = 2/3 6.75・5.50・4.44・3.44、a = 0 6.75・5.38・4.06・3.06。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import null_space, svd  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P130 = _load("p130", "482_130_q_w_rule.py")
PCS, P129, P127 = P130.PCS, P130.P129, P130.P127
tol, coef, CP, getA, q_rule = PCS.tol, PCS.coef, PCS.CP, PCS.getA, P130.q_rule
WR = P130.WR
TY = "帯の並進の模型（拘束つき・提供側。形 P・形 Ploc を、全体の圧力の解き + 帯の小さい系に分けて、前処理つきの GMRES で解く）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・平らな帯）", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0", "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形・縁の近く（L）",
       "反復": "前処理つきの GMRES（再始動なし）。前処理：ステップの係数 X の Poisson の逆", "始めの推定": "0"}

TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K2": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K3 感度": {"長さ": "該当しない：小さい行列の式"},
    "K4": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "N = 32、密度比 100、C = 1/4〜1/32、1 セル（印字だけ）"},
}

PRED = {
    "S0（作りから）分けて解いた解で進めた 1 セル分の解は、1 つの式として直接解いた解と同じ": {
        "線": "N = 32・密度比 100・1e3・擾乱 L・a = 0、C = 1/4・1/16：形 Ploc（規則 R）と形 P を、終わりの値の線 1e-9 の GMRES で進めた 1 セル分の解 − 直接解いた解（質量のノルム、÷ 始めのノルム）≤ 1e-7",
        "見積もり": "分けて解く式は、直接解く式と同じ線形の式（未知数の取り方が違うだけ）。ステップごとの終わりの値の差が 1e-9 なら、1 セル分（4〜16 ステップ、ノルムは増えない）で、差は 1e-8 の程度",
        "感度": "K3 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "GMRES が線に届かなかったステップが在れば、読まない（外れと数える）",
        "床": "該当しない：同じ式の 2 つの解き方の一致",
        "型": [TY],
        "固定": dict(FIX, 形="Ploc(規則 R)・P", 終わりの値の線="1e-9"),
        "軸": {"密度比": [100.0, 1e3]},
        "最小": {TY: "該当しない：見積もりではなく、作り（同じ線形の式）"},
    },
    "T1 密度比 1e3 でも、分けて解いた時に、同じ誤差に要る全体の圧力の解きの回数は、形 Ploc の方が少ない（C = 1/16・1/32 では、形 P の半分以下）": {
        "線": "N = 32・密度比 1e3・擾乱 L・a = 0・形 Ploc(16, 2)：C = 1/4・1/8・1/16・1/32 の 4 点で、`形 P が同じ誤差に届く時の回数 ÷ 形 Ploc の回数 ≥ 1.0`。C = 1/16・1/32 の 2 点では ≥ 2.0（形 P の表は C = 1/4〜1/256、両対数の内挿）",
        "見積もり": "M0（密度比 100・q = 8）：比は 1.38・1.30・1.17・1.11。反復の回数は、形 Ploc が 1 ステップに 3.1〜3.3、形 P が 2.0〜3.5 で、ほぼ同じ。"
                    "直接解く数え方での得（93.3 節：同じ刻みの誤差の比）は、密度比 100 で 0.70〜0.46、1e3 で 0.74・0.50・0.27・0.14：1e3 は、細かい側で形 P の減り方が遅い（刻みを 4〜6 倍）ので、反復を数えても 2 倍以上残ると見る",
        "感度": "K3 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "形 P の表の、いちばん細かい刻み（C = 1/256）でも同じ誤差に届かない点は、比を「表の外」と書き、≥ の線は満たした物と数える",
        "床": 10.0,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 形="Ploc(16, 2) と P", 止める線="1 セル分の誤差が、直接解いた時の 1.1 倍以下になる、いちばん粗い線（1e-2〜1e-8）"),
        "軸": {"C": [0.25, 0.03125]},
        "最小": {TY: {"組": "M0：密度比 100、形 Ploc(8, 2) と P、C = 1/4〜1/32（比の最小：C = 1/32）", "値": 1.11, "式": 1.11, "軸の値": {"C": [0.25, 0.125, 0.0625, 0.03125]}}},
    },
    "T2 密度比 1e3 でも、反復の回数は、1 ステップに 7 回以下（形 P・形 Ploc とも）": {
        "線": "N = 32・密度比 1e3・擾乱 L・a = 0：形 P（C = 1/4〜1/256）・形 Ploc(16, 2)（C = 1/4〜1/32）の全ての費用の点で、反復の回数のステップの平均 ≤ 7",
        "見積もり": "M0（密度比 100）：ステップの平均は 2.0〜3.5、最大 5。定常の反復の率 0.39 以下。密度比を 10 倍にした時の増え方の記録は無い：2 倍までと置く",
        "感度": "K3 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "無い",
        "床": 10.0,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 形="P・Ploc(16, 2)"),
        "軸": {"C": [0.25, 0.00390625]},
        "最小": {TY: {"組": "M0：密度比 100、形 P（C = 1/4〜1/256）・形 Ploc(8, 2)：反復のステップの平均の最大（形 P・C = 1/4）", "値": 3.5, "式": 3.5, "軸の値": {"C": [0.25, 0.00390625]}}},
    },
}


# ---------------------------------------------------------------- 部品
def pieces(B, Bq, k, q, w):
    """1 ステップの、c・f̄ についてアフィンな掃きの行列。`p_loc_g` と同じ式（道具の行 K1 で照らす）。"""
    n, nz, Z, D = B.n, 4 * B.n, B.Z, B.D
    R = np.kron(np.eye(4), np.roll(np.eye(n), 1, axis=0))
    ms = [Bq.mass(k * q + j) for j in range(q + 1)]
    Fs = [Bq.flux(k * q + j) for j in range(q)]
    Fins = [R @ F for F in Fs]
    Fin_tot, F_tot = sum(Fins), sum(Fs)
    rows = PCS.band_rows_g(B, k, w) if w >= 0 else np.zeros(2 * n, bool)
    DB, Do = D[rows], D[~rows]
    ZB = null_space(DB) if DB.shape[0] else np.eye(nz)
    I = np.eye(nz)
    Uu, Uc, Uf = I.copy(), np.zeros((nz, nz)), np.zeros((nz, nz))
    Au, Ac, Af = (np.zeros((nz, nz)) for _ in range(3))
    Bu, Bc, Bf = (np.zeros((nz, nz)) for _ in range(3))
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
    Rc = lambda M: (R @ M) / Fin_tot[:, None]                              # noqa: E731
    Uo = svd(Do.T, full_matrices=False)
    r = int((Uo[1] > 1e-10 * Uo[1][0]).sum())
    U = Uo[0][:, :r]                                                       # `D_外ᵀ` の像の正規直交の基底
    _W, _W2, Xs = coef(ms[0], ms[q], Fin_tot, F_tot)                       # ステップの係数 X（前処理に使う）
    return {"Au": Au, "Ac": Ac, "Af": Af, "RBu": Rc(Bu), "RBc": Rc(Bc), "RBf": Rc(Bf), "Uu": Uu, "Uc": Uc, "Uf": Uf, "U": U, "Xs": Xs,
            "Z": Z, "m1": ms[q], "m0": ms[0], "nz": nz, "r": r}


def system(pc):
    """(M, rhs の行列 Bm〔rhs = Bm u₀〕, 前処理の逆 Pi)。未知数 x = (c, z)、`f̄ = U z`。"""
    nz, r, U = pc["nz"], pc["r"], pc["U"]
    M = np.zeros((nz + r, nz + r))
    M[:nz, :nz] = np.eye(nz) - pc["RBc"]
    M[:nz, nz:] = -pc["RBf"] @ U
    M[nz:, :nz] = U.T @ pc["Ac"]
    M[nz:, nz:] = U.T @ pc["Af"] @ U
    Bm = np.vstack([pc["RBu"], -U.T @ pc["Au"]])
    Pi = np.eye(nz + r)
    Pi[nz:, nz:] = -np.linalg.inv((U.T * pc["Xs"][None, :]) @ U)
    return M, Bm, Pi


def finish(pc, u0, x):
    """c・z から、1 ステップの終わりの値（全体の射影の後）。"""
    nz, Z, m1 = pc["nz"], pc["Z"], pc["m1"]
    uq = pc["Uu"] @ u0 + pc["Uc"] @ x[:nz] + pc["Uf"] @ (pc["U"] @ x[nz:])
    return Z @ np.linalg.solve((Z.T * m1[None, :]) @ Z, Z.T @ (m1 * uq))


def gm(M, b, Pi, done):
    """前処理つきの GMRES（左から前処理・再始動なし・始めの推定 0。自前の Arnoldi：反復ごとの解を取り出して、`done(x)` で止める）。
    返す：(解, 反復の回数, 届いたか)。1 回の反復 ＝ M を 1 回（掃き）＋ 前処理を 1 回（全体の圧力の解き）。"""
    n = b.size
    K, r0 = Pi @ M, Pi @ b
    beta = float(np.linalg.norm(r0))
    V = np.zeros((n, n + 1))
    H = np.zeros((n + 1, n))
    V[:, 0] = r0 / beta
    x = np.zeros(n)
    for m in range(1, n + 1):
        w = K @ V[:, m - 1]
        for i in range(m):
            H[i, m - 1] = V[:, i] @ w
            w = w - H[i, m - 1] * V[:, i]
        H[m, m - 1] = float(np.linalg.norm(w))
        e1 = np.zeros(m + 1)
        e1[0] = beta
        y = np.linalg.lstsq(H[:m + 1, :m], e1, rcond=None)[0]
        x = V[:, :m] @ y
        if done(x):
            return x, m, True
        if H[m, m - 1] <= 1e-14 * beta:
            return x, m, done(x)
        V[:, m] = w / H[m, m - 1]
    return x, n, False


def res_done(M, b, Pi, rtol):
    """前処理した残りの相対の線（K3 の既知の答えの行で使う）。"""
    nb = float(np.linalg.norm(Pi @ b))
    return lambda x: float(np.linalg.norm(Pi @ (M @ x - b))) <= rtol * nb


def end_done(pc, u0, xd, tol_):
    """**止める基準（読む行・M0）**：その反復の解から作った 1 ステップの終わりの値と、直接の解から作った終わりの値の差（質量のノルム、相対）が、線以下。"""
    s1 = np.sqrt(pc["m1"])
    ud = finish(pc, u0, xd)
    nd = float(np.linalg.norm(s1 * ud))
    return lambda x: float(np.linalg.norm(s1 * (finish(pc, u0, x) - ud))) <= tol_ * nd


_PC = {}


def get_pc(ratio, C, k, q, w, a=0.0):
    key = (ratio, C, k, q, w, a)
    if key not in _PC:
        if len(_PC) > 400:
            _PC.clear()
        pc = pieces(getA(ratio, C, a), getA(ratio, C / q, a), k, q, w)
        pc["sys"] = system(pc)
        _PC[key] = pc
    return _PC[key]


def march_split(ratio, C, q, w, rtol, a=0.0, ic="L"):
    """分けて解いて進める。返す：(1 セル分の解〔g ÷ 始めのノルム〕, ステップごとの反復の回数, 全て届いたか)。"""
    B = getA(ratio, C, a)
    u = B.x0(ic)
    n0 = float(np.linalg.norm(np.sqrt(B.mass(0)) * u))
    its, good = [], True
    for k in range(B.nc):
        pc = get_pc(ratio, C, k, q, w, a)
        M, Bm, Pi = pc["sys"]
        b = Bm @ u
        x, it, okk = gm(M, b, Pi, end_done(pc, u, np.linalg.solve(M, b), rtol))
        its.append(it)
        good = good and okk
        u = finish(pc, u, x)
    return B.Sb @ (np.sqrt(B.mass(B.nc)) * u) / n0, its, good


def march_direct(ratio, C, q, w, a=0.0, ic="L"):
    B = getA(ratio, C, a)
    u = B.x0(ic)
    n0 = float(np.linalg.norm(np.sqrt(B.mass(0)) * u))
    for k in range(B.nc):
        pc = get_pc(ratio, C, k, q, w, a)
        M, Bm, _Pi = pc["sys"]
        u = finish(pc, u, np.linalg.solve(M, Bm @ u))
    return B.Sb @ (np.sqrt(B.mass(B.nc)) * u) / n0


def rho(ratio, C, q, w):
    """定常の反復 `x ← x + P⁻¹(b − M x)` の収束の率（`I − P⁻¹M` のスペクトル半径の、ステップの最大）。"""
    B = getA(ratio, C)
    out = 0.0
    for k in range(B.nc):
        M, _Bm, Pi = get_pc(ratio, C, k, q, w)["sys"]
        out = max(out, float(np.abs(np.linalg.eigvals(np.eye(M.shape[0]) - Pi @ M)).max()))
    return out


TOLS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)


def err_ref(ratio, x):
    return float(np.linalg.norm(x - P129.ref(ratio)))


_CC = {}


def cost_point(ratio, C, q, w):
    """分けて解いた時の費用の 1 点。反復を止める線（終わりの値の誤差）を粗い方から試し、**1 セル分の解の誤差（参照：形 P・C = 1/2048）が、直接解いた時の誤差の 1.1 倍以下**になる最初の線を採る。
    返す：dict(誤差〔直接〕, 誤差〔分けて〕, 線, 反復の合計, ステップの数, 全体の圧力の解き〔反復 + 射影〕)。"""
    key = (ratio, C, q, w)
    if key not in _CC:
        ed = err_ref(ratio, march_direct(ratio, C, q, w))
        got = None
        for t in TOLS:
            x, its, okk = march_split(ratio, C, q, w, t)
            e = err_ref(ratio, x)
            if okk and e <= 1.1 * ed:
                got = {"ed": ed, "es": e, "tol": t, "its": sum(its), "steps": len(its), "solves": sum(its) + len(its), "max": max(its)}
                break
        assert got is not None, "どの線でも、直接の解の誤差の 1.1 倍に届かない"
        _CC[key] = got
    return _CC[key]


def cost_rows(ratio, q, w, Cs, tag, name):
    out = {}
    for C in Cs:
        g = cost_point(ratio, C, q, w)
        out[C] = g
        print("%s密度比 %.0e・%s・C = 1/%d：誤差 %.3e（直接解いた時 %.3e）｜止める線 %.0e｜反復の回数：ステップの平均 %.2f・最大 %d｜1 セル進む間の全体の圧力の解き %d 回（＝ 反復 %d + 射影 %d）｜定常の反復の率 %.3f"
              % (tag, ratio, name, int(round(1 / C)), g["es"], g["ed"], g["tol"], g["its"] / g["steps"], g["max"], g["solves"], g["its"], g["steps"], rho(ratio, C, q, w)))
    return out


def equal_error(pl, pp):
    """形 Ploc の各点 (C, 誤差, 解きの回数) に対して、形 P が同じ誤差に届く時の解きの回数（形 P の (誤差, 回数) の表を、両対数で内挿）。返す：{C: (形 P の回数, 比)}。"""
    Cp = sorted(pp, reverse=True)
    le, ls = [math.log(pp[C]["es"]) for C in Cp], [math.log(pp[C]["solves"]) for C in Cp]
    out = {}
    for C, g in pl.items():
        t = math.log(g["es"])
        if t >= le[0]:
            sp = math.exp(ls[0])
        elif t <= le[-1]:
            sp = float("inf")                                              # 形 P の表の、いちばん細かい刻みでも届かない
        else:
            j = next(i for i in range(len(le) - 1) if le[i] >= t >= le[i + 1])
            sp = math.exp(ls[j] + (ls[j + 1] - ls[j]) * (le[j] - t) / (le[j] - le[j + 1]))
        out[C] = (sp, sp / g["solves"])
    return out


CPW = tuple(2.0 ** -j for j in range(2, 9))                                # 形 P の表：C = 1/4 … 1/256


def cost_table(ratio, tag=""):
    q = q_rule(ratio)
    pp = cost_rows(ratio, 1, -1, CPW, tag, "形 P")
    pl = cost_rows(ratio, q, WR, CP, tag, "形 Ploc(%d, %d)" % (q, WR))
    eq = equal_error(pl, pp)
    for C in CP:
        print("%s密度比 %.0e・同じ誤差（%.3e）：形 Ploc・C = 1/%d は %d 回、形 P は %s 回｜形 P ÷ 形 Ploc ＝ %s"
              % (tag, ratio, pl[C]["es"], int(round(1 / C)), pl[C]["solves"], "%.0f" % eq[C][0] if math.isfinite(eq[C][0]) else "（表の外：C = 1/256 でも届かない）",
                 "%.2f" % eq[C][1] if math.isfinite(eq[C][1]) else "―"))
    return pp, pl, eq


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    B = getA(100.0, 0.25)
    e1 = e2 = 0.0
    for k in range(B.nc):
        for (q, w) in ((8, 2), (1, -1)):
            pc = get_pc(100.0, 0.25, k, q, w)
            M, Bm, _Pi = pc["sys"]
            X = np.linalg.solve(M, Bm)
            nz = pc["nz"]
            uq = pc["Uu"] + pc["Uc"] @ X[:nz] + pc["Uf"] @ (pc["U"] @ X[nz:])
            T = pc["Z"] @ np.linalg.solve((pc["Z"].T * pc["m1"][None, :]) @ pc["Z"], (pc["Z"].T * pc["m1"][None, :]) @ uq)
            e1 = max(e1, float(np.abs(T - PCS.p_loc_g(B, getA(100.0, 0.25 / q), k, q, w)).max()) / q)
        pc = get_pc(100.0, 0.25, k, 1, -1)
        U = pc["U"]
        Zb = U.T @ pc["Af"] @ U
        Xb = (U.T * pc["Xs"][None, :]) @ U
        e2 = max(e2, float(np.abs(Zb + Xb).max() / np.abs(Xb).max()))
    ok["K1"] = e1 <= tol(100.0)
    print("(K1) 部品から直接解いた写像 − `p_loc_g`（q = 8・w = 2 と、帯が空・q = 1。÷ q）：差の最大 %.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    ok["K2"] = e2 <= 1e-10
    print("(K2) 形 P：p̄ の塊 + `UᵀXU`（相対）%.1e  %s" % (e2, "当たり" if ok["K2"] else "外れ"))
    rng = np.random.default_rng(1310)
    A1 = rng.standard_normal((30, 30)) + 30 * np.eye(30)
    b = rng.standard_normal(30)
    _x, i1, g1 = gm(A1, b, np.linalg.inv(A1), res_done(A1, b, np.linalg.inv(A1), 1e-10))
    A3 = np.diag(np.repeat([1.0, 2.0, 5.0], 10))
    _x, i3, g3 = gm(A3, b, np.eye(30), res_done(A3, b, np.eye(30), 1e-10))
    ok["K3 感度"] = g1 and g3 and i1 == 1 and i3 == 3
    print("(K3 感度) GMRES の数え方（反復の物差し）：前処理が厳密な逆 → %d 回、固有値が 3 種の対角の式 → %d 回  %s" % (i1, i3, "当たり" if ok["K3 感度"] else "外れ"))
    e4 = 0.0
    for k in range(B.nc):
        pc = get_pc(100.0, 0.25, k, 8, 2)
        M, Bm, Pi = pc["sys"]
        for _ in range(3):
            u0 = B.Z @ rng.standard_normal(B.Z.shape[1])
            b_ = Bm @ u0
            x, _it, okk = gm(M, b_, Pi, res_done(M, b_, Pi, 1e-10))
            ud = finish(pc, u0, np.linalg.solve(M, b_))
            e4 = max(e4, float(np.linalg.norm(finish(pc, u0, x) - ud) / np.linalg.norm(ud)) if okk else 1.0)
    ok["K4"] = e4 <= 1e-7
    print("(K4) 残りの線 1e-10 の反復の解から作った終わりの値 − 直接の解（相対）：%.1e  %s" % (e4, "当たり" if ok["K4"] else "外れ"))
    cost_table(100.0, "(M0) ")
    ok["M0"] = True
    return ok


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    worst, good = 0.0, True
    for ratio in (100.0, 1e3):
        for C in (0.25, 0.0625):
            for (q, w) in ((q_rule(ratio), WR), (1, -1)):
                xs, _its, okk = march_split(ratio, C, q, w, 1e-9)
                good = good and okk
                worst = max(worst, float(np.linalg.norm(xs - march_direct(ratio, C, q, w))))
    hit = good and worst <= 1e-7
    print("S0：分けて解いた解（終わりの値の線 1e-9）− 直接解いた解（1 セル分。密度比 100・1e3、C = 1/4・1/16、形 Ploc・形 P）：差の最大 %.1e、GMRES は全て届いた：%s  %s" % (worst, good, "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    pp, pl, eq = cost_table(1e3, "    ")
    r = [eq[C][1] for C in CP]
    hit = all(x >= 1.0 for x in r) and all(x >= 2.0 for x in r[2:])
    print("T1：密度比 1e3：同じ誤差での、形 P ÷ 形 Ploc(16, 2) の全体の圧力の解きの回数（C = 1/4・1/8・1/16・1/32）：%s  %s" % ("・".join("%.2f" % x if math.isfinite(x) else "表の外" for x in r), "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    mx = max(max(g["its"] / g["steps"] for g in pp.values()), max(g["its"] / g["steps"] for g in pl.values()))
    hit = mx <= 7.0
    print("T2：密度比 1e3：反復の回数のステップの平均の最大 %.2f（形 P %.2f、形 Ploc %.2f）  %s" % (mx, max(g["its"] / g["steps"] for g in pp.values()), max(g["its"] / g["steps"] for g in pl.values()), "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    return res


def measure_a23():
    """測るだけ（見込みは置いていない）：帯の位置 a = 2/3 の、反復の回数（形 Ploc〔規則 R〕。密度比 100・1e3、C = 1/4〜1/32。止める線 1e-6）。"""
    for ratio in (100.0, 1e3):
        q = q_rule(ratio)
        for C in CP:
            _x, its, okk = march_split(ratio, C, q, WR, 1e-6, a=PCS.A23)
            _x0, its0, ok0 = march_split(ratio, C, q, WR, 1e-6)
            print("密度比 %.0e・形 Ploc(%d, %d)・C = 1/%d・止める線 1e-6：反復の回数（ステップの平均・最大）：a = 2/3 %.2f・%d（届いた：%s）、a = 0 %.2f・%d（%s）"
                  % (ratio, q, WR, int(round(1 / C)), np.mean(its), max(its), okk, np.mean(its0), max(its0), ok0))


if __name__ == "__main__":
    entry10(tools, main, {"a23": measure_a23}, PRED, TOOLS, __file__)
