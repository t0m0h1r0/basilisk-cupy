"""#482 順 128（B 7464459829、#145 の B 7464459563 の 3。行：G2。1 項目だけ）：拘束つきで、縁の近くの擾乱の時間の次数の低下が残る理由。#518 の 91 節。門つき（`_template.entry10`）。
**模型まで。新しい方式の採用の提案ではない。凍結した形には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物（`482_125_source.py` の `BandF`）：**CCD ではない**。
確かめる見立て（90 節。未確認だった物）：形 P（`482_127_closed_form_constrained.py`）が、圧力の力 π をステップの間 一定と置いている事が、低下の出所。
切り分けの作り（2 × 2。形 P が置いている近似は 2 つ：(A) 入る値 c を、ステップの間 一定〔上流の渡す値＝時間平均〕と置く、(B) 圧力の力 π を、ステップの間 一定と置く）
  形 P        ：(A) も (B) も置く（90 節の形 P そのもの）。
  形 Pπ(q)    ：**(B) だけを外す**。ステップを q 個の小区間に分け、小区間ごとに圧力の力 π_j（一定）と拘束（小区間の時間平均 `v_j ∈ Z`、`π_j ⊥ Z`）と、小区間の終わりの射影（質量の内積）。
                入る値 c は、ステップの間 一定のまま（`c = R⟨u⟩`、`⟨u⟩ = (1/q)Σ v_j`：ステップ全体の時間平均）。q → ∞ で、圧力はステップの中で連続に動く。
  形 Pc(q)    ：**(A) だけを外す**。運ぶ項（拘束なしの局所の閉じた解：89 節）を q 個の小区間で進め（入る値は小区間ごとに取り直す）、圧力の力はステップの間 一定（小区間ごとに π/q）。
                拘束はステップ全体の時間平均（`⟨u⟩ ∈ Z`、`π ⊥ Z`）、終わりに射影。
  どちらも q = 1 で形 P に一致する（道具の行 K1）。小区間の質量は、ステップの両端の質量の 1 次式（帯の並進では、厳密：道具の行 K2）。流束は F/q。
  補題 128-1（91.2 節）：形 Pπ(q)・Pc(q) の 1 ステップは、質量のノルムを増やさない（補題 127-1 と同じ収支。圧力の仕事は、Pπ では小区間ごとに 0、Pc ではステップの和で 0。Jensen は、ステップ全体の時間平均で）。
道具の行（`--tools`）
  (K1) q = 1 の既知の答え：形 Pπ(1)・Pc(1) の 1 ステップの写像 − 形 P の写像（密度比 100・C = 1/4・全てのステップ）≤ 丸めの線 `tol(密度比)`（`482_127` と同じ）。
  (K2) 模型の作り：C/2 の質量の列が、C の質量の列の 1 次の内挿に一致（`m(2k+1; C/2) = ½(m(k; C) + m(k+1; C))`。相対 ≤ 1e-12）、C/2 の流束が C の流束の半分（相対 ≤ 1e-10）。密度比 100、C = 1/4。
  (K3) 密度比 1 の既知の答え：圧力は働かない。形 Pπ(4) の写像 ＝ 形 P の写像、形 Pc(4) の写像 ＝ 拘束なしの式を 4 つの小区間で進めた物（どちらも、発散 0 の場の上で ≤ 1e-9）。
  (K4) 両方を外した時の既知の答え：形 Pc(2) の「運ぶ項の小区間」と、形 Pπ(2) の「圧力の小区間」を両方入れた物は、形 P を刻み C/2 で 2 ステップ進めた物：
       ここでは、その代わりに、**形 P の刻み C/2 の 2 ステップの合成が、Pπ(2)・Pc(2) のどちらとも違う**（差 ≥ 1e-6：2 つの形が、別々の近似を残している事の確かめ。密度比 100・C = 1/4）。
  (S1 感度) 次数の物差しが 1 次を見る：陰的 Euler の比（密度比 10・擾乱 S）が 3 以下。
  (S2 感度) ノルムの物差しが増幅を見る：質量を入れない射影（既知の違反）のノルム − 1 が 1e-3 以上。
  (M0) 最小の組（印字）：密度比 10・30。擾乱 L・S。形 P、Pπ(q)・Pc(q)（q = 4・16）の比（C = 1/4 → 1/32）、逐次の差。
見込み：下の PRED。**段 1（e0da572）は、補題の見込み F0 だけ。段 2（このコミット）で、M0（密度比 10・30）の後に、切り分けの見込み F1・F2（密度比 100・1e3）を足して固定した。**
  **M0 を見て、D の見立て（圧力）とは逆の向きの見込みにした**：M0 では、圧力だけを小区間に分けても、比も逐次の差も、形 P とほとんど変わらなかった（下の記録）。
  小区間の数：密度比 100 は q = 16・64、密度比 1e3 は q = 64・256（`C × 密度比 ÷ q` が、C = 1/4 で 1.6・0.4／3.9・1.0：小区間の中では、速い変化を解像している）。

実行の記録
  2026-12-06 段 1（e0da572）`--tools`（47 秒）：6 行とも当たり。K1 2.8e-14、K2 1.1e-16・1.1e-15、K3 1.7e-15、K4 7.88e-03・2.34e-03、S1 1.92、S2 +2.604。
    M0（比：(1/4→1/8→1/16)・(1/8→1/16→1/32)｜逐次の差 3 つ）
      密度比 10・L：形 P 4.01・4.02｜1.914e-03・4.769e-04・1.188e-04。Pπ(4) 3.98・3.99｜1.875e-03・4.717e-04・1.183e-04。Pπ(16) 3.98・3.99｜1.875e-03・4.717e-04・1.183e-04。
                    Pc(4) 5.68・6.24｜4.311e-04・7.592e-05・1.217e-05。Pc(16) 6.00・7.17｜4.381e-04・7.300e-05・1.018e-05。
      密度比 10・S：形 P 4.00・4.01｜1.671e-03・4.181e-04・1.042e-04。Pπ(16) 3.97・3.99｜1.641e-03・4.137e-04・1.036e-04。Pc(16) 5.53・6.90｜1.256e-04・2.272e-05・3.293e-06。
      密度比 30・L：形 P 3.68・4.05｜1.690e-03・4.589e-04・1.134e-04。Pπ(4) 3.73・3.81｜1.490e-03・3.997e-04・1.049e-04。Pπ(16) 3.73・3.81｜1.495e-03・4.010e-04・1.052e-04。
                    Pc(4) 3.49・4.61｜1.011e-03・2.899e-04・6.285e-05。Pc(16) 3.54・4.63｜1.048e-03・2.961e-04・6.402e-05。
      密度比 30・S：形 P 3.97・4.03｜1.663e-03・4.191e-04・1.041e-04。Pπ(16) 3.96・3.99｜1.599e-03・4.033e-04・1.011e-04。Pc(16) 3.14・4.44｜2.052e-04・6.525e-05・1.470e-05。
  2026-12-06 段 2（76f22b1）`--tools`（20 秒）：6 行とも当たり（段 1 と同じ値）。`--read`（113 秒）：**見込み 3 本、外れ 1 本（F1）**。
    F0：形 Pπ(q)・Pc(q) のノルムの最大 − 1（÷ q）：密度比 10・1e2・1e3・1e6 で +1.1e-16・+2.2e-16・+1.7e-16・+2.8e-16：当たり。
    擾乱 L（比：(1/4→1/8→1/16)・(1/8→1/16→1/32)｜逐次の差｜÷ 形 P）
      密度比 100：形 P 2.82・2.79｜1.429e-03・5.073e-04・1.820e-04。**Pπ(16) 3.63・3.52｜1.090e-03・3.006e-04・8.539e-05｜0.76・0.59・0.47。Pπ(64) 3.62・3.52｜1.091e-03・3.009e-04・8.545e-05**。
                  Pc(16) 2.46・2.61｜1.209e-03・4.912e-04・1.881e-04｜0.85・0.97・1.03。Pc(64) 2.47・2.61｜1.213e-03・4.919e-04・1.883e-04。
      密度比 1e3：形 P 3.14・2.44｜1.106e-03・3.525e-04・1.446e-04。**Pπ(64) 4.09・4.00｜9.138e-04・2.237e-04・5.588e-05｜0.83・0.63・0.39。Pπ(256) 4.08・4.00｜9.126e-04・2.235e-04・5.587e-05**。
                  Pc(64) 2.99・2.25｜9.981e-04・3.334e-04・1.480e-04｜0.90・0.95・1.02。Pc(256) 2.99・2.25｜9.984e-04・3.334e-04・1.480e-04。
    **F1 外れ**（形 Pπ の比は 3.5 を越えた：圧力だけをステップの中で動かすと、比が戻る。q について収束している）＝ **90 節の D の見立て（圧力の力をステップの間 一定と置く事が出所）は、当たり。M0（密度比 10・30）から逆の向きに見込みを置いた事が、誤り**：
      密度比 10・30 は、低下の無い升目で、そこでは、差の大きさを決めているのが入る値の側だった。低下の在る升目（密度比 100 以上）とは、効く近似が違う。F2 当たり（入る値だけを動かしても、比も差も変わらない）。
  2026-12-06 `--measure qscan`（fb293d6。`--tools`〔6 行とも当たり〕・`--read`〔段 2 と同じ印字：見込み 3 本、外れ 1 本〕・`--ack … 1` の後。37 秒）：形 Pπ(q)・擾乱 L の比
    密度比 100：q = 1 2.82・2.79、q = 2 3.51・3.63、q = 4 3.68・3.56、q = 8 3.64・3.52、q = 16 3.63・3.52。密度比 1e3：q = 1 3.14・2.44、q = 2 3.60・2.71、q = 4 3.83・3.28、q = 8 3.98・3.82、q = 16 4.06・4.01。
    ノルムの最大 − 1（C = 1/4）≤ 1.8e-15。擾乱 S：密度比 100：形 P 3.94・3.91、Pπ(16) 3.97・3.99。1e3：形 P 4.00・3.97、Pπ(16) 3.98・3.99。
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10, rlab  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P127 = _load("p127", "482_127_closed_form_constrained.py")
P125 = P127.P125
tol, coef = P127.tol, P127.coef
TY = "帯の並進の模型（拘束つき・提供側・局所の閉じた解の時間平均を渡す式。小区間に分けた形）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）1 つ", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0",
       "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形"}

TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "K2": {"長さ": "N = 32、密度比 100、C = 1/4・1/8、全てのステップ"},
    "K3": {"長さ": "N = 32、密度比 1、C = 1/4、全てのステップ"},
    "K4": {"長さ": "N = 32、密度比 100、C = 1/4、最初のステップ"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "N = 32、密度比 10・30、C = 1/4〜1/32（印字だけ）"},
}

PRED = {
    "F0（補題 128-1）形 Pπ(q)・Pc(q) の 1 ステップは、質量のノルムを増やさない": {
        "線": "N = 32・密度比 10・1e2・1e3・1e6、C = 1/4・1/16、q = 4・16、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` の q 倍以下（密度比ごと）",
        "見積もり": "補題 127-1 と同じ収支。Pπ：小区間ごとに `v_j ∈ Z`・`π_j ⊥ Z` で圧力の仕事 0、射影は直交、出て行くエネルギー `Σ_j ½(F/q)⟨u²⟩_j = ½F⟨u²⟩` と、入るエネルギー `½F c²`（c ＝ ステップの時間平均）の差は Jensen。"
                    "Pc：小区間ごとに補題 126-2、圧力の仕事の和は `−⟨u⟩ᵀπ = 0`（91.2 節）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TY],
        "固定": dict(FIX, 形="Pπ(q)・Pc(q)"),
        "軸": {"密度比": [10.0, 1e6], "q": [4, 16]},
        "最小": {TY: "該当しない：見積もりではなく、補題（収支の式）"},
    },
    "F1 圧力だけをステップの中で動かしても（形 Pπ）、縁の近くの擾乱の比は戻らず、逐次の差も半分にならない（＝ 見立て「圧力の力を一定と置く事が出所」は、外れ）": {
        "線": "N = 32・擾乱 L・密度比 100（q = 64）・1e3（q = 256）：形 Pπ(q) の、C = 1/4 → 1/8 → 1/16 → 1/32 の比 2 つ（計 4 つ）が全て 3.5 以下、かつ、逐次の差 3 つ（計 6 つ）が全て、形 P の同じ差の 0.5 倍以上。"
              "読める条件：q を 1/4 にした時（16・64）との比の差が 0.3 以内（q について収束）",
        "見積もり": "M0（擾乱 L）：密度比 10 で、形 Pπ(16) の比 3.98・3.99（形 P 4.01・4.02）、逐次の差 ÷ 形 P = 0.98・0.99・1.00。密度比 30 で 3.73・3.81（形 P 3.68・4.05）、0.88・0.87・0.93。q = 4 と 16 は同じ値。"
                    "形 P の密度比 100・1e3 の比は 2.82・2.79／3.14・2.44（90.3 節）：形 Pπ も、その近くに留まると見る。式は持っていない（密度比 10 → 30 の向きを当てる）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組、q について収束していない組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 形="Pπ(q)", 擾乱の形="L の 1 つ", 刻み="C = 1/4〜1/32", 小区間="密度比 100 は q = 16・64、1e3 は q = 64・256"),
        "軸": {"密度比": [100.0, 1e3]},
        "最小": {TY: {"組": "M0：密度比 10・30、擾乱 L、形 Pπ(16)：逐次の差 ÷ 形 P の最小（密度比 30）", "値": 0.87, "式": 0.87, "軸の値": {"密度比": [10.0, 30.0]}}},
    },
    "F2 入る値だけをステップの中で動かしても（形 Pc）、縁の近くの擾乱の逐次の差は、半分にならない（密度比 100・1e3）": {
        "線": "N = 32・擾乱 L・密度比 100（q = 64）・1e3（q = 256）：形 Pc(q) の逐次の差 3 つ（計 6 つ）が全て、形 P の同じ差の 0.5 倍以上。読める条件：q を 1/4 にした時との、逐次の差の比が [0.7, 1.4]",
        "見積もり": "M0（擾乱 L）：形 Pc(16) の逐次の差 ÷ 形 P は、密度比 10 で 0.23・0.15・0.09、30 で 0.62・0.65・0.56（密度比とともに 1 へ向かう）：100・1e3 では 0.5 以上と見る。式は持っていない",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組、q について収束していない組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 形="Pc(q)", 擾乱の形="L の 1 つ", 刻み="C = 1/4〜1/32", 小区間="密度比 100 は q = 16・64、1e3 は q = 64・256"),
        "軸": {"密度比": [100.0, 1e3]},
        "最小": {TY: {"組": "M0：密度比 10・30、擾乱 L、形 Pc(16)：逐次の差 ÷ 形 P の最大（密度比 30）", "値": 0.65, "式": 0.65, "軸の値": {"密度比": [10.0, 30.0]}}},
    },
}


# ---------------------------------------------------------------- 式
class Sub:
    """1 ステップ（B, k）を q 個の小区間に分けた時の部品。"""

    def __init__(self, B, k, q):
        st = P127.Step(B, k)
        self.st, self.q, self.n = st, q, st.n
        self.Z, self.R = st.Z, st.R
        self.m = [st.m0 + (j / q) * (st.m1 - st.m0) for j in range(q + 1)]
        self.Fin, self.F = st.Fin / q, st.F / q
        self.GF = st.GF / q

    def _proj(self, m):
        Z = self.Z
        return Z @ np.linalg.solve((Z.T * m[None, :]) @ Z, Z.T)           # 質量の内積での射影 × M⁻¹：u = _proj(m) @ (運動量)

    def p_pi(self):
        """形 Pπ(q)：返す：T（u₁ = T u₀）。"""
        Z, q, nz = self.Z, self.q, 4 * self.n
        Uu, Uc = np.eye(nz), np.zeros((nz, nz))                           # u_j = Uu u₀ + Uc c
        Au, Ac = np.zeros((nz, nz)), np.zeros((nz, nz))                   # ⟨u⟩ = Au u₀ + Ac c
        for j in range(q):
            W, _W2, X = coef(self.m[j], self.m[j + 1], self.Fin, self.F)
            K = (Z.T / X[None, :]) @ Z
            Yu = np.linalg.solve(K, Z.T * (W / X)[None, :])
            Yc = np.linalg.solve(K, Z.T * ((1.0 - W) / X)[None, :])
            Vu, Vc = Z @ Yu @ Uu, Z @ (Yu @ Uc + Yc)                      # v_j = Vu u₀ + Vc c
            Au += Vu / q
            Ac += Vc / q
            Pj = self._proj(self.m[j + 1])
            Uu, Uc = (Pj @ (self.m[j][:, None] * Uu - self.F[:, None] * Vu),
                      Pj @ (self.m[j][:, None] * Uc + np.diag(self.Fin) - self.F[:, None] * Vc))
        Cm = self.R @ np.linalg.solve(np.eye(nz) - Ac @ self.R, Au)       # c = R⟨u⟩ = Cm u₀
        return Uu + Uc @ Cm

    def p_c(self):
        """形 Pc(q)：返す：T。"""
        Z, q, nz = self.Z, self.q, 4 * self.n
        I = np.eye(nz)
        Uu, Up = I.copy(), np.zeros((nz, nz))                             # u_j = Uu u₀ − Up π
        Au, Ap = np.zeros((nz, nz)), np.zeros((nz, nz))                   # ⟨u⟩ = Au u₀ − Ap π
        for j in range(q):
            W, _W2, X = coef(self.m[j], self.m[j + 1], self.Fin, self.F)
            Av = I - np.diag(1.0 - W) @ self.R
            Vm, Vx = np.linalg.solve(Av, np.diag(W)), np.linalg.solve(Av, np.diag(X)) / q   # 小区間の力は π/q
            T0 = (np.diag(self.m[j]) - self.GF @ Vm) / self.m[j + 1][:, None]
            Bm = (I / q - self.GF @ Vx) / self.m[j + 1][:, None]
            Au += Vm @ Uu / q
            Ap += (Vm @ Up + Vx) / q
            Uu, Up = T0 @ Uu, T0 @ Up + Bm
        Ai = np.linalg.inv(Ap)
        Y = np.linalg.solve(Z.T @ Ai @ Z, Z.T @ Ai @ Au)
        Pi = Ai @ (Au - Z @ Y)
        us = Uu - Up @ Pi
        return self._proj(self.m[q]) @ (self.m[q][:, None] * us)

    def free_sub(self):
        """拘束なしの式を、q 個の小区間で進めた物（K3 の既知の答え）。"""
        nz = 4 * self.n
        I, U = np.eye(nz), np.eye(nz)
        for j in range(self.q):
            W, _W2, _X = coef(self.m[j], self.m[j + 1], self.Fin, self.F)
            Vm = np.linalg.solve(I - np.diag(1.0 - W) @ self.R, np.diag(W))
            U = ((np.diag(self.m[j]) - self.GF @ Vm) / self.m[j + 1][:, None]) @ U
        return U


def umap(B, k, form, q=1):
    if form == "P":
        return P127.Step(B, k).parts("P")["T"]
    sb = Sub(B, k, q)
    return sb.p_pi() if form == "Ppi" else sb.p_c()


def gmap(B, k, form, q=1):
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * umap(B, k, form, q) / s0[None, :]


def march(ratio, C, ic, form, q=1, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    g = np.sqrt(B.mass(0)) * B.x0(ic)
    n0 = float(np.linalg.norm(g))
    for k in range(B.nc):
        g = gmap(B, k, form, q) @ g
    return B.Sb @ g / n0


def seq(ratio, ic, form, Cs, q=1):
    xs = [march(ratio, C, ic, form, q) for C in Cs]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]


def norm_max(ratio, C, form, q, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    return max(float(np.linalg.norm(gmap(B, k, form, q), 2)) for k in range(B.nc))


CP = P127.CP                                                               # C = 1/4・1/8・1/16・1/32
NAMES = (("P", 1, "形 P"), ("Ppi", 4, "形 Pπ(4)"), ("Ppi", 16, "形 Pπ(16)"), ("Pc", 4, "形 Pc(4)"), ("Pc", 16, "形 Pc(16)"))


def table(ratio, tag=""):
    out = {}
    for ic in ("L", "S"):
        for form, q, nm in NAMES:
            d = seq(ratio, ic, form, CP, q)
            out[(ic, form, q)] = d
            print("%s密度比 %.0e・擾乱 %s・%s：比 %s｜逐次の差 %s" % (tag, ratio, ic, nm, rlab(CP, d), "・".join("%.3e" % x for x in d)))
    return out


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    B = P125.get(32, 100.0, 4, 0.25)
    e1 = 0.0
    for k in range(B.nc):
        T = umap(B, k, "P")
        e1 = max(e1, float(np.abs(umap(B, k, "Ppi", 1) - T).max()), float(np.abs(umap(B, k, "Pc", 1) - T).max()))
    ok["K1"] = e1 <= tol(100.0)
    print("(K1) q = 1：形 Pπ(1)・Pc(1) − 形 P の写像の差の最大 %.1e（線 %.1e）  %s" % (e1, tol(100.0), "当たり" if ok["K1"] else "外れ"))

    B2 = P125.get(32, 100.0, 4, 0.125)
    e2m, e2f = 0.0, 0.0
    for k in range(B.nc):
        mm = float(B.mass(k).max())
        e2m = max(e2m, float(np.abs(B2.mass(2 * k) - B.mass(k)).max()) / mm,
                  float(np.abs(B2.mass(2 * k + 1) - 0.5 * (B.mass(k) + B.mass(k + 1))).max()) / mm)
        for j in (0, 1):
            e2f = max(e2f, float(np.abs(B2.flux(2 * k + j) - 0.5 * B.flux(k)).max()) / float(B.flux(k).max()))
    ok["K2"] = e2m <= 1e-12 and e2f <= 1e-10
    print("(K2) C/2 の質量 − C の質量の 1 次の内挿（相対）%.1e、C/2 の流束 − C の流束の半分（相対）%.1e  %s" % (e2m, e2f, "当たり" if ok["K2"] else "外れ"))

    B1 = P125.get(32, 1.0, 4, 0.25)
    e3 = 0.0
    for k in range(B1.nc):
        sb = Sub(B1, k, 4)
        e3 = max(e3, float(np.abs((sb.p_pi() - umap(B1, k, "P")) @ B1.Z).max()), float(np.abs((sb.p_c() - sb.free_sub()) @ B1.Z).max()))
    ok["K3"] = e3 <= 1e-9
    print("(K3) 密度比 1：形 Pπ(4) − 形 P、形 Pc(4) − 拘束なしの式の 4 小区間（発散 0 の場の上）の差の最大 %.1e  %s" % (e3, "当たり" if ok["K3"] else "外れ"))

    T2 = umap(B2, 1, "P") @ umap(B2, 0, "P")                               # 形 P・刻み C/2 の 2 ステップ
    d4 = (float(np.abs((umap(B, 0, "Ppi", 2) - T2) @ B.Z).max()), float(np.abs((umap(B, 0, "Pc", 2) - T2) @ B.Z).max()))
    ok["K4"] = min(d4) >= 1e-6
    print("(K4) 形 P の刻み C/2 の 2 ステップ − 形 Pπ(2)：%.2e、− 形 Pc(2)：%.2e（どちらも 1e-6 以上：別々の近似が残っている）  %s" % (d4[0], d4[1], "当たり" if ok["K4"] else "外れ"))

    d = P127.seq(10.0, "S", "IE", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    nb = P127.norm_max(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = nb >= 1e-3
    print("(S2 感度) 質量を入れない射影（既知の違反）・密度比 100・C = 1/4：ノルムの最大 − 1 = %+.3e  %s" % (nb, "当たり" if ok["S2 感度"] else "外れ"))

    table(10.0, "(M0) ")
    table(30.0, "(M0) ")
    ok["M0"] = True
    return ok


# ---------------------------------------------------------------- 読む行
def main():
    keys = list(PRED)
    res = {}
    hit, rows = True, []
    for ratio in (10.0, 1e2, 1e3, 1e6):
        w = -9.0
        for q in (4, 16):
            for form in ("Ppi", "Pc"):
                w = max(w, max(norm_max(ratio, C, form, q) - 1.0 for C in (0.25, 0.0625)) / q)
        hit = hit and w <= tol(ratio)
        rows.append("%.0e：%+.1e（線 %.1e）" % (ratio, w, tol(ratio)))
    print("F0：形 Pπ(q)・Pc(q)（q = 4・16、C = 1/4・1/16）の 1 ステップの質量のノルムの最大 − 1（÷ q）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[0]] = hit
    QS = {100.0: (16, 64), 1e3: (64, 256)}
    D = {}
    for ratio, (qa, qb) in QS.items():
        D[(ratio, "P", 1)] = seq(ratio, "L", "P", CP)
        print("    密度比 %.0e・擾乱 L・形 P：比 %s｜逐次の差 %s" % (ratio, rlab(CP, D[(ratio, "P", 1)]), "・".join("%.3e" % x for x in D[(ratio, "P", 1)])))
        for form, nm in (("Ppi", "Pπ"), ("Pc", "Pc")):
            for q in (qa, qb):
                d = D[(ratio, form, q)] = seq(ratio, "L", form, CP, q)
                print("    密度比 %.0e・擾乱 L・形 %s(%d)：比 %s｜逐次の差 %s｜÷ 形 P：%s"
                      % (ratio, nm, q, rlab(CP, d), "・".join("%.3e" % x for x in d), "・".join("%.2f" % (d[i] / D[(ratio, "P", 1)][i]) for i in range(3))))
    rt = lambda d: [d[0] / d[1], d[1] / d[2]]                              # noqa: E731
    hit, conv = True, True
    for ratio, (qa, qb) in QS.items():
        ra, rb = rt(D[(ratio, "Ppi", qa)]), rt(D[(ratio, "Ppi", qb)])
        conv = conv and max(abs(ra[i] - rb[i]) for i in (0, 1)) <= 0.3
        hit = hit and all(x <= 3.5 for x in rb) and all(D[(ratio, "Ppi", qb)][i] >= 0.5 * D[(ratio, "P", 1)][i] for i in range(3))
    print("F1：形 Pπ：q について収束 %s。比が全て 3.5 以下、かつ逐次の差が形 P の 0.5 倍以上  %s" % ("している" if conv else "していない（読めない）", "当たり" if (hit and conv) else "外れ"))
    res[keys[1]] = hit and conv
    hit, conv = True, True
    for ratio, (qa, qb) in QS.items():
        conv = conv and all(0.7 <= D[(ratio, "Pc", qb)][i] / D[(ratio, "Pc", qa)][i] <= 1.4 for i in range(3))
        hit = hit and all(D[(ratio, "Pc", qb)][i] >= 0.5 * D[(ratio, "P", 1)][i] for i in range(3))
    print("F2：形 Pc：q について収束 %s。逐次の差が形 P の 0.5 倍以上  %s" % ("している" if conv else "していない（読めない）", "当たり" if (hit and conv) else "外れ"))
    res[keys[2]] = hit and conv
    return res


def measure_qscan():
    """測るだけ（見込みは置いていない）：形 Pπ(q) の、小区間の数 q への依り（擾乱 L：q = 1〔＝ 形 P〕・2・4・8・16）と、滑らかな擾乱 S を損なわないか（q = 16）。密度比 100・1e3。ノルムも。"""
    for ratio in (100.0, 1e3):
        for q in (1, 2, 4, 8, 16):
            d = seq(ratio, "L", "Ppi", CP, q)
            print("密度比 %.0e・擾乱 L・形 Pπ(%d)：比 %s｜逐次の差 %s｜1 ステップのノルムの最大 − 1（C = 1/4）%+.1e" % (ratio, q, rlab(CP, d), "・".join("%.3e" % x for x in d), norm_max(ratio, 0.25, "Ppi", q) - 1.0))
        for form, q, nm in (("P", 1, "形 P"), ("Ppi", 16, "形 Pπ(16)")):
            d = seq(ratio, "S", form, CP, q)
            print("密度比 %.0e・擾乱 S・%s：比 %s｜逐次の差 %s" % (ratio, nm, rlab(CP, d), "・".join("%.3e" % x for x in d)))


if __name__ == "__main__":
    entry10(tools, main, {"qscan": measure_qscan}, PRED, TOOLS, __file__)
