"""#482 順 125（B 7462877705・#145 の B 7462875118 の 4。行：G2・G7）：界面の近くで、(A1m) の時間の次数が密度比とともに下がる事の、出所の切り分け（模型）。#518 の 88 節。門つき（`_template.entry10`）。
**試作の `Grid3`・`Transport3Box` を呼んで、体積率の列・面の質量・離散の発散を読むだけ**（`482_74` の `Mode` を通す）。その上の (A1m)（#507 の形）は、順 123 の (c)・順 124 と同じ、線形の作用素の模型。**新しい方式は作っていない。**
順 124 との作りの違い（速くする為）：質量の流束 F を、試作の輸送の行列からではなく、**質量の差の積み上げ**から読む：`F_i = F_{i−1} + m₀_i − m₂_i`、軽い相の奥で `F = C × 質量`
  （一様な流れが 1 ステップに運ぶ体積 = C × 制御体積）。道具の行 K1 で、順 124 の読み（輸送の行列から）と同じ値である事を確かめる。これで、刻みを C = 1/2048 まで細かくできる。
配置：Y7 の型（N = 32・周期、帯 [N/8, 3N/8)、U = (1, 0)、粘性 0、y の波数 4）、帯の位置のずれ a = 0（縁が、いつもステップの境で面を越える：質量の折れはステップの中に無い）。
切り分けの 3 つ（B の (i)(ii)(iii)）
  (i) 刻みを `C × 密度比 ≲ 1` まで細かくした時の、逐次の差の比（C = 1/2 → 1/4 → …）。**拘束つき**（発散 0。順 124 の作り）と、**拘束なし**（運ぶ項だけ：u・v の線ごとの 1 次元の式。C の 1 次元の模型〔#482 7462862120〕に当たる）の両方。
  (ii) 逐次の差の、界面のセルへの局在：`‖差‖²` のうち、縁（2 つ）から ±2 個の制御体積に在る割合。
  (iii) 硬い成分の物差し：1 ステップの写像 Φ（刻み Δt）と、同じ時間を 64 分した細かい写像の積 Φ_細 を比べる。**Φ_細 の特異値が 0.1 以下の向き（正しい解が強く減らす成分）v について、`‖Φ v‖`（残り）**。
      中点則が硬い成分を減らさなければ、残りが 1 の近くになる。既知の違反の行：密度比 1 に、人工の粘性（下の `visc`）を強く入れた時の中点則（`R(∞) = −1`）。
  (iii′) (A3) の 1 行：人工の粘性つきで、中点則を丸ごと（A1m）と、粘性を S-a の半ステップで挟む（A3）の、逐次の差の比。
  人工の粘性（**模型の為の物：試作の粘性の作用素ではない**）：`V = −μ × (重い相の制御体積の質量) × [K/h² + (2πm)²]`（K：x の向きの輪のラプラシアン。成分ごと。対称）。
    〔直し（8bcee13 の後）：はじめは、行ごとにその制御体積の質量を掛けていた（`−μ × 質量_i × …`）。密度の跳びが在ると対称でなくなり、散逸の作用素にならない：
     その版の `--measure a3`（密度比 100）は読まない。密度比 1 の道具の行 K2 は、どちらの作りでも同じ値〕
道具の行（`--tools`）
  (K1) 流束の読み：質量の差の積み上げ − 輸送の行列からの読み（`482_123c_band.py` の `Band.flux`）：N = 32、密度比 10・1e3、C = 1/4・1/8、相対の差 ≤ 1e-10。(A1m) の写像も同じ（≤ 1e-10）。
  (K2) 硬い成分の物差しの、既知の違反の行：密度比 1・人工の粘性 μ = 5・C = 1/4（`μΔt ×` 粘性の最大の固有値 ≈ 185：中点則の `|R| = 0.98`）：中点則の残りの最大 ≥ 0.9。
       同じ組で、陰的 Euler（L 安定）の残りの最大 ≤ 0.4（硬い向き＝正しい解が 0.1 倍以下にする向き＝ `z ≥ 2.3`：陰的 Euler は `1/(1 + z) ≤ 0.30`）。硬い向きの数 ≥ 4。
  (K3) 局在の物差しの既知の答え：縁の ±2 個だけに台の在る場で 1、全体に一様な大きさの場で（界面のセルの数 ÷ 全体）±1e-12。
  (S1 感度) 次数の物差しが 1 次を見る：同じ模型に陰的 Euler（g の形）を当てると、逐次の差の比（C = 1/8 → 1/16 → 1/32）が 3 以下（密度比 10、擾乱 S）。
  (M0) 最小の組（印字）：密度比 100、擾乱 L・S、θ = 1・0、拘束つき・なし、C = 1/2〜1/512。
見込み：下の PRED。**段 1（cf779a6）は、既知の型の見込み X0 だけ。段 2（このコミット）で、M0（密度比 100）の後に、密度比 400 の見込み X1〜X3 を足して固定した。**

実行の記録
  2026-12-06 段 1（cf779a6）`--tools`（13 秒）：K1 1.3e-13、K2 硬い向き 64 個・中点則 0.971・陰的 Euler 0.039、K3 1.000・0.3125、S1 1.92：5 行とも当たり。
    M0（密度比 100。比：C = 1/2 → … → 1/512 の 7 つ｜局在の割合）
      擾乱 L・θ = 1：拘束つき 2.58・2.26・2.41・2.76・3.18・3.55・3.78｜0.72〜0.95。拘束なし 2.71・2.23・2.30・2.62・3.07・3.52・3.82｜0.97〜0.98
      擾乱 L・θ = 0：拘束つき 1.75・1.71・2.13・3.02・4.39・5.92・6.83｜0.60〜0.87。拘束なし 2.96・3.23・3.47・3.68・3.84・3.94・3.98｜0.49〜0.56
      擾乱 S・θ = 1：拘束つき 3.98・3.61・3.10・2.99・3.24・3.56・3.78｜0.68〜0.89。拘束なし 3.85・3.49・3.03・2.93・3.19・3.57・3.83｜0.64〜0.96
      擾乱 S・θ = 0：拘束つき 2.70・2.04・2.22・3.05・4.41・5.90・6.61｜0.78〜0.93。拘束なし 3.35・3.46・3.59・3.74・3.87・3.95・3.98｜0.86〜0.93
  段 2（8bcee13）`--read`（37 秒）：**見込み 4 本、外れ 1 本（X1）**。`--ack … 1`。X0 3.958〜4.000（拘束つき・なしとも）：当たり。
    擾乱 L・提供側：密度比 400（C = 1/8〜）拘束つき 1.89・2.04・2.33・2.71・3.15・3.53・3.77、拘束なし 1.84・1.95・2.20・2.58・3.05・3.51・3.81、局在 0.67〜0.74
    擾乱 S・提供側：密度比 400 拘束つき 3.64・2.85・2.50・2.71・3.12・3.50・3.76、拘束なし 3.46・2.80・2.51・2.69・3.09・3.53・3.82、局在 0.69〜0.91
    **X1 外れ**（密度比 100 との差：粗い側で最大 0.69〔L〕・0.76〔S〕。細かい側は、L の 5 段が 0.08 以下、S の 3 段が 0.12 以下）。X2 当たり（最大 0.18）。X3 当たり。
  測るだけの行（8bcee13）`stiff`・`central`・`fine`：数は #518 の 88.1 節（硬い向き：12 組のうち 11 組で 0 個、1 組で 2 個・残り 0.073）。
  `a3`：8bcee13 の版は、人工の粘性が対称でなかった（読まない）。703e7c1（対称な形）で流し直した：A1m 1.35・0.73・3.41・123.84・155.61・3.55・3.72（L）、0.72・1.87・29.83・16.57・4.00・4.00・4.00（S）。
    A3 4.27・3.63・1.53・1.45・2.08・2.93・3.60（L）、4.45・4.27・3.97・3.42・3.17・3.44・3.79（S）。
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
from _template import entry10  # noqa: E402

_spec = importlib.util.spec_from_file_location("p123c", os.path.join(_here, "482_123c_band.py"))
PC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PC)
P74 = PC.P74
GAM = 1.0 - 1.0 / math.sqrt(2.0)
TY = "Y7 の型の帯の並進（試作の格子・質量。a = 0）・格子を固定して刻みを細かく"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）1 つ", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0（質量の折れはステップの境だけ）", "粘性": "0（人工の粘性の行を除く）",
       "読む時刻": "帯が 1 セル進んだ時刻", "流束": "質量の差の積み上げ（軽い相の奥で C × 質量）", "擾乱": "線形。L（縁の 1 つ先の節の列の渦）・S（滑らかな渦）"}

TOOLS = {
    "K1": {"長さ": "N = 32、C = 1/4・1/8、全てのステップ"},
    "K2": {"長さ": "N = 32、C = 1/4 の 1 ステップ目"},
    "K3": {"長さ": "N = 32（場 2 つ）"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "M0": {"長さ": "N = 32、C = 1/2〜1/512、1 セル（印字だけ）"},
}

PRED = {
    "X0（既知の型）密度比 1 では、拘束つき・なしとも、(A1m) の比は 4 の近く（刻みを細かくしても変わらない）": {
        "線": "N = 32・密度比 1・擾乱 S・θ = 1：逐次の差の比（C = 1/2 → … → 1/64 の 5 つ）が、拘束つき・拘束なしとも、全て [3.6, 4.4]",
        "見積もり": "質量が一様なら、定数係数の線形の式に中点則：2 次（順 124 の W0：3.93〜3.99）",
        "感度": "S1 感度",
        "時刻": "帯（密度比 1 では印だけ）が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": "該当しない：既知の型の確かめ",
        "型": [TY],
        "固定": dict(FIX, 密度比="1"),
        "軸": {"拘束": ["つき", "なし"]},
        "最小": {TY: "該当しない：見積もりではなく、既知の型（定数係数の線形の式に中点則）"},
    },
    "X1 提供側の値：比の並びは `C × 密度比` で決まる（密度比を 4 倍にすると、同じ並びが、刻みで 2 段ずれて出る）＝ 刻みに対して硬い": {
        "線": "N = 32・提供側（θ = 1）・拘束つき、擾乱 L・S：密度比 400 の比（C = 1/8 → … → 1/2048 の 7 つ）が、密度比 100 の比（C = 1/2 → … → 1/512 の 7 つ：同じ `C × 密度比` = 50〜0.2）と、段ごとに ±0.4 以内",
        "見積もり": "M0（密度比 100）：比は `C × 密度比` が 10〜25 の所で 2.3〜3.0 に下がり、1 以下で 3.6〜3.8 に戻る（L：2.58・2.26・2.41・2.76・3.18・3.55・3.78。S：3.98・3.61・3.10・2.99・3.24・3.56・3.78）。"
                  "界面のセルの率は `F/m_軽` = `C × 密度比 ÷ Δt` の程度：`C × 密度比` が同じなら、1 ステップの中の硬さが同じ",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,   # 逐次の差の最小（M0：1e-6 の程度）÷ 丸め（1e-12 の程度）は 1e6
        "型": [TY],
        "固定": dict(FIX, 運ぶ値="提供側", 拘束="つき"),
        "軸": {"擾乱": ["L", "S"], "密度比": [400.0]},
        "最小": {TY: {"組": "M0：密度比 100・θ = 1・拘束つき、擾乱 L と S、C = 1/2〜1/512（比の最小：擾乱 L）", "値": 2.26, "式": 2.26,
                      "軸の値": {"擾乱": ["L", "S"], "密度比": [100.0]}}},
    },
    "X2 提供側の値：拘束（発散 0）は、出所ではない（拘束なしの 1 次元の式でも、同じ比の並び）": {
        "線": "N = 32・密度比 400・提供側、擾乱 L・S：拘束つきの比と、拘束なしの比（C = 1/8 → … → 1/2048 の 7 つ）が、段ごとに ±0.4 以内",
        "見積もり": "M0（密度比 100）：拘束つき・なしの比の差は、擾乱 L で 0.13 以下、S で 0.13 以下（7 段）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 運ぶ値="提供側", 密度比="400"),
        "軸": {"擾乱": ["L", "S"], "拘束": ["つき", "なし"]},
        "最小": {TY: {"組": "M0：密度比 100・θ = 1、擾乱 L と S、拘束つき・なし（比の差の最大）", "値": 0.13, "式": 0.4,
                      "軸の値": {"擾乱": ["L", "S"], "拘束": ["つき", "なし"]}}},
    },
    "X3 逐次の差は、界面のセルに局在している": {
        "線": "N = 32・密度比 400・提供側・拘束つき、擾乱 L・S：縁から ±2 個の制御体積（全体の 31 %）に在る `‖差‖²` の割合が、C = 1/8 → … → 1/2048 の 8 つの差の全てで 0.6 以上",
        "見積もり": "M0（密度比 100）：0.72〜0.95（L）、0.68〜0.89（S）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "無い",
        "床": "該当しない：割合を読む行（道具の行 K3 で、一様な場は 0.3125）",
        "型": [TY],
        "固定": dict(FIX, 運ぶ値="提供側", 拘束="つき", 界面のセル="縁から ±2 個（u・v とも）"),
        "軸": {"擾乱": ["L", "S"], "密度比": [400.0]},
        "最小": {TY: {"組": "M0：密度比 100・θ = 1・拘束つき、擾乱 L と S（局在の割合の最小）", "値": 0.68, "式": 0.6,
                      "軸の値": {"擾乱": ["L", "S"], "密度比": [100.0]}}},
    },
}


def ring_K(n):
    I = np.eye(n)
    return 2 * I - np.roll(I, 1, axis=0) - np.roll(I, -1, axis=0)


class BandF:
    """帯の並進（a = 0）。質量は試作から、流束は質量の差の積み上げから。"""

    def __init__(self, n, ratio, m, C, mu=0.0):
        self.n, self.ratio, self.m, self.C, self.mu = n, ratio, m, C, mu
        self.md = P74.Mode(n, ratio, m, carry="donor", C=C)
        self.nc = self.md.ncyc
        D, _G = self.md.DG()
        self.D = D
        self.Z = null_space(D)
        self.Sb = self.md.shift_back()
        self._m = {}
        h = 1.0 / n
        Kb = ring_K(n) / (h * h) + (2 * math.pi * m) ** 2 * np.eye(n)
        self.Kv = np.kron(np.eye(4), Kb)                                  # 人工の粘性の形（質量を掛ける前）

    def mass(self, k):
        if k not in self._m:
            self._m[k] = self.md.mass(k) if k < self.nc else self.Sb.T @ self.md.mass(0)
        return self._m[k]

    def flux(self, k):
        n = self.n
        m0, m2 = self.mass(k), self.mass(k + 1)
        F = np.zeros(4 * n)
        i0 = (3 * n) // 4                                                 # 軽い相の奥
        for b in range(4):
            mb0, mb2 = m0[b * n:(b + 1) * n], m2[b * n:(b + 1) * n]
            Fb = np.zeros(n)
            Fb[i0] = self.C * mb0[i0]
            for j in range(1, n):
                i = (i0 + j) % n
                Fb[i] = Fb[(i - 1) % n] + mb0[i] - mb2[i]
            F[b * n:(b + 1) * n] = Fb
        return F

    def Lfull(self, k, theta):
        n = self.n
        F = self.flux(k)
        L = np.zeros((4 * n, 4 * n))
        for b in range(4):
            L[b * n:(b + 1) * n, b * n:(b + 1) * n] = PC.ring_L(F[b * n:(b + 1) * n], theta)
        return L

    def step(self, k, theta, kind="A1m", constrained=True):
        """g の上の 1 ステップの写像。kind："A1m"（中点則。粘性つきなら丸ごと）・"IE"（陰的 Euler）・"A3"（粘性を S-a の半ステップで挟む）。"""
        s0, s2 = np.sqrt(self.mass(k)), np.sqrt(self.mass(k + 1))
        nz, Z = 4 * self.n, self.Z
        L = self.Lfull(k, theta)
        tau = self.C / self.n                                             # U = 1、h = 1/n
        mref = float(self.mass(0).max())                                  # 重い相の制御体積の質量（一様な粘性の係数の基準）
        V0 = V2 = -self.mu * tau * mref * self.Kv                         # 時間で積分した粘性（L と同じ単位）。**対称**（粘性の係数が一様）

        def proj(s):
            return (s[:, None] * Z) @ np.linalg.solve((Z.T * (s * s)[None, :]) @ Z, Z.T * s[None, :])

        def mid(Lop, S):
            if not constrained:
                U = np.linalg.solve(2.0 * np.diag(S * S) - Lop, 2.0 * np.diag(S))
                return 2.0 * S[:, None] * U - np.eye(nz)
            My = 2.0 * (Z.T * (S * S)[None, :]) @ Z - Z.T @ Lop @ Z
            Y = np.linalg.solve(My, 2.0 * Z.T * S[None, :])
            return proj(s2) @ (2.0 * (S[:, None] * Z) @ Y - np.eye(nz))

        def visc_half(s, Vop):                                            # 質量を止めた、粘性 + 拘束の半ステップ（S-a）
            Mz = (Z.T * (s * s)[None, :]) @ Z
            B = np.linalg.solve(Mz, Z.T @ (0.5 * Vop) @ Z)                # y′ = B y（半ステップの時間で積分済み）
            A1 = np.linalg.inv(np.eye(B.shape[0]) - GAM * B)
            R = A1 @ (np.eye(B.shape[0]) + (1 - GAM) * B @ A1)            # S-a の 1 ステップ：y₂ = A1 (y + (1 − γ) B A1 y)
            return (s[:, None] * Z) @ R @ np.linalg.solve(Mz, Z.T * s[None, :])

        Sm = 0.5 * (s0 + s2)
        if kind == "A1m":
            return mid(L + 0.5 * (V0 + V2), Sm)
        if kind == "A3":
            return visc_half(s2, V2) @ mid(L, Sm) @ visc_half(s0, V0)
        if kind == "IE":                                                  # [S₂² − L]U = S₂ g、ĝ = S₂U
            Lop = L + V2
            if not constrained:
                return s2[:, None] * np.linalg.solve(np.diag(s2 * s2) - Lop, np.diag(s2))
            My = (Z.T * (s2 * s2)[None, :]) @ Z - Z.T @ Lop @ Z
            return (s2[:, None] * Z) @ np.linalg.solve(My, Z.T * s2[None, :])
        raise ValueError(kind)

    def x0(self, ic):
        z = self.md.coords(*self.md.y7_init(ic))
        return self.Z @ (self.Z.T @ z)

    def march(self, theta, ic, kind="A1m", constrained=True):
        g = np.sqrt(self.mass(0)) * self.x0(ic)
        n0 = float(np.linalg.norm(g))
        for k in range(self.nc):
            g = self.step(k, theta, kind, constrained) @ g
        return self.Sb @ g / n0

    def iface(self):
        """縁（帯の 2 つの端）から ±2 個の制御体積の印（4n）。"""
        n = self.n
        mk = np.zeros(n, bool)
        for e in (n // 8, 3 * n // 8):
            for j in range(-2, 3):
                mk[(e + j) % n] = True
        return np.tile(mk, 4)


_BF = {}


def get(n, ratio, m, C, mu=0.0):
    """同じ起動の中だけの控え（ファイルには残さない）。"""
    key = (n, ratio, m, C, mu)
    if key not in _BF:
        if len(_BF) > 60:
            _BF.clear()
        _BF[key] = BandF(n, ratio, m, C, mu)
    return _BF[key]


def seq(ratio, ic, theta, Cs, kind="A1m", constrained=True, mu=0.0, n=32, m=4):
    """C の列の解。返す：(逐次の差の並び, 界面のセルへの局在の割合の並び)。"""
    xs, B = [], None
    for C in Cs:
        B = get(n, ratio, m, C, mu)
        xs.append(B.march(theta, ic, kind, constrained))
    mk = B.iface()
    d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]
    loc = [float(((xs[j] - xs[j + 1])[mk] ** 2).sum() / max(((xs[j] - xs[j + 1]) ** 2).sum(), 1e-300)) for j in range(len(Cs) - 1)]
    return d, loc


def rat(d):
    return [d[j] / d[j + 1] if d[j + 1] > 0 else float("inf") for j in range(len(d) - 1)]


def _r(v, f="%.2f"):
    return "・".join(f % x for x in v)


def stiff_meter(B, k, theta, kind, sub=64):
    """硬い成分の物差し。返す：(Φ_細 の特異値 ≤ 0.1 の向きの数, その向きでの `‖Φ v‖` の最大, 特異値の最小)。"""
    Bf = get(B.n, B.ratio, B.m, B.C / sub, B.mu)
    Pref = np.eye(4 * B.n)
    for j in range(sub):
        Pref = Bf.step(k * sub + j, theta, "A1m") @ Pref
    s0 = np.sqrt(B.mass(k))
    Q0, _ = np.linalg.qr(s0[:, None] * B.Z)
    _U, sv, Vt = np.linalg.svd(Pref @ Q0)
    idx = np.where(sv <= 0.1)[0]
    Phi = B.step(k, theta, kind) @ Q0
    res = [float(np.linalg.norm(Phi @ Vt[i])) for i in idx]
    return int(idx.size), (max(res) if res else 0.0), float(sv.min())


CS = tuple(2.0 ** -j for j in range(1, 10))                               # 1/2 … 1/512


def tools():
    ok = {}
    w = 0.0
    for ratio in (10.0, 1e3):
        for C in (0.25, 0.125):
            Bf, Bo = BandF(32, ratio, 4, C), PC.Band.__new__(PC.Band)
            Bo.n, Bo.ratio, Bo.m = 32, ratio, 4
            Bo.md, Bo.nc, Bo.D, Bo.Z, Bo.Sb, Bo._td = Bf.md, Bf.nc, Bf.D, Bf.Z, Bf.Sb, {}
            for k in range(Bf.nc):
                Fo = Bo.flux(k)[0]
                w = max(w, float(np.abs(Bf.flux(k) - Fo).max() / np.abs(Fo).max()))
                for th in (0.0, 1.0):
                    w = max(w, float(np.abs(Bf.step(k, th) - Bo.a1m(k, th)[0]).max()))
    ok["K1"] = w <= 1e-10
    print("(K1) 流束（質量の差の積み上げ）と (A1m) の写像：順 123 の (c) の作りとの差の最大 %.1e  %s" % (w, "当たり" if ok["K1"] else "外れ"))
    Bv = get(32, 1.0, 4, 0.25, 5.0)
    nm, rm, smin = stiff_meter(Bv, 0, 1.0, "A1m")
    _n2, ri, _s = stiff_meter(Bv, 0, 1.0, "IE")
    ok["K2"] = nm >= 4 and rm >= 0.9 and ri <= 0.4
    print("(K2) 既知の違反（密度比 1・人工の粘性 μ = 5・C = 1/4）：硬い向き %d 個（Φ_細 の特異値の最小 %.1e）。残りの最大：中点則 %.3f、陰的 Euler %.3f  %s" % (nm, smin, rm, ri, "当たり" if ok["K2"] else "外れ"))
    B = get(32, 100.0, 4, 0.25)
    mk = B.iface()
    f1 = np.where(mk, 1.0, 0.0)
    f2 = np.ones(mk.size)
    l1, l2 = float((f1[mk] ** 2).sum() / (f1 ** 2).sum()), float((f2[mk] ** 2).sum() / (f2 ** 2).sum())
    ok["K3"] = abs(l1 - 1.0) <= 1e-12 and abs(l2 - mk.sum() / mk.size) <= 1e-12
    print("(K3) 局在の物差し：縁の場 %.3f、一様な場 %.4f（界面のセルの割合 %.4f）  %s" % (l1, l2, mk.sum() / mk.size, "当たり" if ok["K3"] else "外れ"))
    d, _ = seq(10.0, "S", 1.0, (0.125, 0.0625, 0.03125), kind="IE")
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler（g の形）・密度比 10・擾乱 S：逐次の差の比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    for ic in ("L", "S"):
        for th in (1.0, 0.0):
            for con in (True, False):
                d, loc = seq(100.0, ic, th, CS, constrained=con)
                print("(M0) 密度比 100・擾乱 %s・θ = %.0f・拘束%s：比（C = 1/2 → … → 1/512）%s｜局在 %s｜差の最後 %.2e" % (ic, th, "つき" if con else "なし", _r(rat(d)), _r(loc), d[-1]))
    ok["M0"] = True
    return ok


def main():
    hit, rows = True, []
    for con in (True, False):
        d, _ = seq(1.0, "S", 1.0, CS[:7], constrained=con)
        r = rat(d)
        hit = hit and min(d) >= 1e-11 and all(3.6 <= x <= 4.4 for x in r)
        rows.append("拘束%s：%s" % ("つき" if con else "なし", _r(r, "%.3f")))
    print("X0：密度比 1・(A1m) の比：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    keys = list(PRED)
    res = {keys[0]: hit}
    C4 = tuple(2.0 ** -j for j in range(3, 12))                           # 1/8 … 1/2048
    h1 = h2 = h3 = True
    for ic in ("L", "S"):
        d1, _ = seq(100.0, ic, 1.0, CS)
        d4, l4 = seq(400.0, ic, 1.0, C4)
        d4n, _ = seq(400.0, ic, 1.0, C4, constrained=False)
        r1, r4, r4n = rat(d1), rat(d4), rat(d4n)
        h1 = h1 and min(d4) >= 1e-11 and all(abs(r4[j] - r1[j]) <= 0.4 for j in range(7))
        h2 = h2 and all(abs(r4[j] - r4n[j]) <= 0.4 for j in range(7))
        h3 = h3 and min(l4) >= 0.6
        print("    擾乱 %s・提供側：密度比 100（C = 1/2〜）%s｜密度比 400（C = 1/8〜）拘束つき %s、拘束なし %s｜局在（400）%s" % (ic, _r(r1), _r(r4), _r(r4n), _r(l4)))
    print("X1：密度比 400 の比 − 密度比 100 の比（同じ C × 密度比）が ±0.4 以内  %s" % ("当たり" if h1 else "外れ"))
    print("X2：拘束つき − 拘束なし が ±0.4 以内  %s" % ("当たり" if h2 else "外れ"))
    print("X3：局在の割合が 0.6 以上  %s" % ("当たり" if h3 else "外れ"))
    res[keys[1]], res[keys[2]], res[keys[3]] = h1, h2, h3
    return res


def measure_fine():
    """測るだけ：密度比 1e3・提供側と両側の平均、C = 1/2 〜 1/2048（C × 密度比 = 500 〜 0.5）。拘束つき・なし。"""
    C11 = tuple(2.0 ** -j for j in range(1, 12))
    for ic in ("L", "S"):
        for th in (1.0, 0.0):
            for con in (True, False):
                d, loc = seq(1e3, ic, th, C11, constrained=con)
                print("密度比 1e3・擾乱 %s・θ = %.0f・拘束%s：比（C = 1/2 → … → 1/2048）%s｜局在 %s｜差の最後 %.2e" % (ic, th, "つき" if con else "なし", _r(rat(d)), _r(loc), d[-1]))


def measure_central():
    """測るだけ：両側の平均（θ = 0）の、密度比 400 の比（C = 1/8 〜 1/2048）と、密度比 100 との比べ。"""
    C4 = tuple(2.0 ** -j for j in range(3, 12))
    for ic in ("L", "S"):
        for con in (True, False):
            d1, _ = seq(100.0, ic, 0.0, CS, constrained=con)
            d4, l4 = seq(400.0, ic, 0.0, C4, constrained=con)
            print("両側の平均・擾乱 %s・拘束%s：密度比 100 %s｜密度比 400 %s｜局在（400）%s" % (ic, "つき" if con else "なし", _r(rat(d1)), _r(rat(d4)), _r(l4)))


def measure_stiff():
    """測るだけ：硬い成分の物差し（既知の違反の行 K2 の後）。密度比・C・運ぶ値ごとに、帯が 1 セル進む間の全てのステップで：硬い向きの数の最大、残りの最大。"""
    for ratio in (10.0, 100.0, 1e3):
        for C in (0.25, 0.0625):
            row = []
            for th in (1.0, 0.0):
                B = get(32, ratio, 4, C)
                cnt, res = 0, 0.0
                for k in range(B.nc):
                    nk, rk, _s = stiff_meter(B, k, th, "A1m", sub=32)
                    cnt, res = max(cnt, nk), max(res, rk)
                row.append("θ = %.0f：硬い向き %d 個・残りの最大 %.3f" % (th, cnt, res))
            print("密度比 %.0e・C = 1/%d（C × 密度比 = %.1f）：%s" % (ratio, int(round(1 / C)), C * ratio, "、".join(row)))


def measure_a3():
    """測るだけ（(A3) の 1 行）：人工の粘性つき（μ = 0.05）で、中点則を丸ごと（A1m）と、粘性を S-a の半ステップで挟む（A3）。密度比 100・提供側・擾乱 L・S。"""
    for ic in ("L", "S"):
        for kind in ("A1m", "A3"):
            d, loc = seq(100.0, ic, 1.0, CS, kind=kind, mu=0.05)
            print("人工の粘性 μ = 0.05・密度比 100・擾乱 %s・%s：比（C = 1/2 → … → 1/512）%s｜局在 %s｜差 %.2e → %.2e" % (ic, kind, _r(rat(d)), _r(loc), d[0], d[-1]))


if __name__ == "__main__":
    entry10(tools, main, {"fine": measure_fine, "central": measure_central, "stiff": measure_stiff, "a3": measure_a3}, PRED, TOOLS, __file__)
