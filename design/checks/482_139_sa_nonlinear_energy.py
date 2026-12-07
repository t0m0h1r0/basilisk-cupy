"""#482 自選 順 139（#482 の 7482417360 では「自選 順 137」と書いた：B の順 137〔7482453542〕と番号が重なるので、139 に直した。行：G1）：いまの時間の形（S-a）の「直した量 `Ẽ` の不等式」（補題 117-1：線形）は、運ぶ場が解（段の値）の非線形でも成り立つか。#518 の 104 節。門つき（`_template.entry11`）。
**方式（同一性）**：100 節と同じ（A の `prototypes/g1/advect_steady.py` の作用素：差分・補間は CCD から導いた作用素、粘性は CCD の `D₂`。歪対称の分けた形 `N_s`。運ぶ場＝段の値。時間は S-a）。
  **新しい方式は作っていない**（不等式の証明と、その残差の確かめ）。台本は、100 節の台本（`482_134_nonlinear_advection_spec.py`）の段の解き（Newton 法）を呼ぶ。
補題 139-1（104.1 節：証明。右辺なし）：発散 0 の空間の上で `z′ = A(z)z`、`A(w)q = P(νLq − N_s(w)q)`（P：離散の射影。`A(w)` の対称な部分は、どの w でも `νPLP ≤ 0`：補題 115-1）。
  S-a（γ = 1 − 1/√2、μ = γ²）：`Z₁ = z + γτK₁`、`K₁ = A(Z₁)Z₁`、`z⁺ = Z₂ = z + (1 − γ)τK₁ + γτK₂`、`K₂ = A(z⁺)z⁺`。`Ẽ(w) = ‖w‖² + μτ²‖A(w)w‖²` と置くと、
  (i) 恒等式 `‖z⁺‖² − ‖z‖² = 2τ[(1 − γ)(Z₁, K₁) + γ(Z₂, K₂)] + μτ²(‖K₁‖² − ‖K₂‖²)`（方式の代数：`K_i` が何であっても）。
  (ii) **`Ẽ(z⁺) ≤ Ẽ(z) + μτ²(‖A(Z₁)z‖² − ‖A(z)z‖²)`**（`(Z_i, K_i) ≤ 0`、`K₁ = (I − γτA(Z₁))⁻¹A(Z₁)z` で、対称な部分 ≤ 0 の作用素の解きは縮小）。**線形の補題 117-1 と同じ形：`A(t_n + γτ)` が `A(Z₁)` に替わるだけ。解の滑らかさの仮定は要らない**（段の式が解けている事だけ）。
  (iii) 増えの項の上限：`A(Z₁)z − A(z)z = −γτ P N_s(K₁)z`（運ぶ場について 1 次）なので、`μτ²(‖A(Z₁)z‖² − ‖A(z)z‖²) ≤ B := 2μγτ³‖P N_s(K₁)z‖‖A(z)z‖ + μγ²τ⁴‖P N_s(K₁)z‖²`。
道具の行（`--tools`）
  (K1) 段の値の読み：台本の S-a の 1 ステップ（段の値つき）＝ 100 節の台本の `NL.step` の解（差 ≤ 1e-12）。`K₁`・`K₂` が `P(νLU − N_s(U)U)` に等しい（差 ≤ 1e-10）。
  (K2) μ = γ² の確かめ：S-a の `M = BA + AᵀB − bbᵀ` が `diag(−γ², +γ²)`（差 ≤ 1e-15）。
  (K3) 作用素の式：`A(w)` の対称な部分が ≤ 0（乱数の w・q で `(q, A(w)q) ≤ 1e-12‖q‖²`）、`A(Z₁)z − A(z)z + γτ P N_s(K₁)z` の残り ≤ 1e-10。
  (S1 感度) 物差しが外れを見る：既知の違反＝補題の式の `A(Z₁)` を落とした式（`Ẽ(z⁺) ≤ Ẽ(z) − μτ²‖A(z)z‖²`：増えの項を、根拠なく負に置いた物）が、少なくとも 1 ステップで 1e-8 以上外れる。
  (M0) 最小の組（印字。N = 8・滑らかな始めの値・ν = 0・CFL 2・4 ステップ）：恒等式の残差だけ（不等式の残差は、読む行まで見ない）。
見込み：下の PRED（補題からの堅い行 H0 だけ。段 1 で固定）。測るだけの行 `sum`：増えの項の和（上限）と、実際の `Ẽ`・ノルムの動き。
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
from _template import entry11  # noqa: E402

_spec = importlib.util.spec_from_file_location("p134", os.path.join(_here, "482_134_nonlinear_advection_spec.py"))
P134 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P134)
AS, GAM = P134.AS, P134.GAM
MU = GAM * GAM
TY = "単相・周期・非線形（運ぶ場＝段の値）・歪対称の形・S-a・右辺なし"
FIX = {"配置": "2 次元・周期・一辺 1・密度 1", "格子": "N = 12", "ステップ数": "16", "右辺": "無い", "運ぶ形": "歪対称", "時間の形": "S-a",
       "始めの値（滑らか）": "100 節の製造解の t = 0 の点の値の射影", "始めの値（粗い）": "乱数（種 5）の場の射影を、最大 1.9 にそろえた物"}


def start(n, kind):
    O = AS.ops(n)
    if kind == "滑らか":
        return AS.project(O, P134.exact(n, 0.0))
    u = AS.project(O, np.random.default_rng(5).standard_normal(2 * n * n))
    return u * (1.9 / float(np.abs(u).max()))


class SA:
    def __init__(self, n, nu):
        self.S = P134.NL(n, nu, "s")
        self.O, self.nu, self.n = self.S.O, nu, n

    def A(self, w, q):
        return AS.project(self.O, self.nu * (self.O["L"] @ q) - AS.adv(self.O, w, "s") @ q)

    def PN(self, F, q):
        return AS.project(self.O, AS.adv(self.O, F, "s") @ q)

    def step(self, u, tau):
        gt = GAM * tau
        U1 = self.S.solve(u, gt, 1.0, 1.0, u)
        K1 = (U1 - u) / gt
        U2 = self.S.solve(u + (1.0 - GAM) * tau * K1, gt, 1.0, 1.0, U1)
        K2 = (U2 - u - (1.0 - GAM) * tau * K1) / gt
        return U1, K1, U2, K2

    def Et(self, w, tau):
        return float(w @ w) + MU * tau * tau * float(np.linalg.norm(self.A(w, w)) ** 2)


def cell(n, nu, cfl, kind, nsteps=16):
    """返す：dict（恒等式の残差・不等式の残差・上限の残差の最大〔どれも ÷ Ẽ〕、既知の違反の式の残差の最大、ノルムの比 − 1 の最大、Ẽ の比 − 1 の最大、増えの項の和 ÷ Ẽ₀、上限の和 ÷ Ẽ₀）。"""
    H = SA(n, nu)
    u = start(n, kind)
    tau = cfl / (n * float(np.abs(u).max()))
    e0 = H.Et(u, tau)
    out = {"id": 0.0, "ineq": -1e300, "bnd": -1e300, "bad": -1e300, "norm": -1e300, "Et": -1e300, "inc": 0.0, "B": 0.0}
    for k in range(nsteps):
        U1, K1, U2, K2 = H.step(u, tau)
        E0, E1 = H.Et(u, tau), H.Et(U2, tau)
        a0, a1 = H.A(u, u), H.A(U1, u)
        ident = float(U2 @ U2) - float(u @ u) - 2 * tau * ((1 - GAM) * float(U1 @ K1) + GAM * float(U2 @ K2)) - MU * tau * tau * (float(K1 @ K1) - float(K2 @ K2))
        inc = MU * tau * tau * (float(a1 @ a1) - float(a0 @ a0))
        d = float(np.linalg.norm(H.PN(K1, u)))
        B = 2 * MU * GAM * tau ** 3 * d * float(np.linalg.norm(a0)) + MU * GAM ** 2 * tau ** 4 * d * d
        out["id"] = max(out["id"], abs(ident) / E0)
        out["ineq"] = max(out["ineq"], (E1 - E0 - inc) / E0)
        out["bnd"] = max(out["bnd"], (inc - B) / E0)
        out["bad"] = max(out["bad"], (E1 - E0 + MU * tau * tau * float(a0 @ a0)) / E0)
        out["norm"] = max(out["norm"], math.sqrt(float(U2 @ U2) / float(u @ u)) - 1.0)
        out["Et"] = max(out["Et"], E1 / e0 - 1.0)
        out["inc"] += max(inc, 0.0) / e0
        out["B"] += B / e0
        u = U2
    return out


CELLS = [(nu, cfl, kind) for kind in ("滑らか", "粗い") for nu in (0.0, 0.05) for cfl in (0.5, 2.0)]

TOOLS = {
    "K1": {"長さ": "N = 8、1 ステップ"},
    "K2": {"長さ": "該当しない：係数の表の代数"},
    "K3": {"長さ": "該当しない：作用素の式（N = 8、1 ステップ）"},
    "S1 感度": {"長さ": "N = 8、粗い始めの値・ν = 0・CFL 2、8 ステップ"},
    "M0": {"長さ": "N = 8、4 ステップ（印字だけ）"},
}

PRED = {
    "H0（補題 139-1：証明）S-a・歪対称・運ぶ場＝段の値で、恒等式 (i)・不等式 (ii)・上限 (iii) が、全てのステップで成り立つ": {
        "線": "N = 12・右辺なし・16 ステップ：始めの値 2 つ（滑らか・粗い）× ν (0・0.05) × CFL (0.5・2) の 8 組の全てのステップで、恒等式の残差 ÷ Ẽ の絶対値 ≤ 1e-10、不等式の残差 `(Ẽ(z⁺) − Ẽ(z) − 増えの項) ÷ Ẽ` ≤ 1e-10、`(増えの項 − B) ÷ Ẽ` ≤ 1e-10",
        "見積もり": "補題 139-1（頭の (i)〜(iii)：証明）。丸めと Newton 法の止める線（1e-13）の分を、線に入れた",
        "感度": "S1 感度",
        "時刻": "全てのステップ（16 ステップ）",
        "退化": "Newton 法が収束しない組は、読まない（外れに数える）",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"始めの値": ["滑らか", "粗い"], "粘性": [0.0, 0.05], "CFL": [0.5, 2.0]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、補題（証明）。Newton 法が解ける事だけは、流す前に見た（残差は見ていない）"},
        "参照": "無い：1 ステップの式の残差で読む（参照の解を使わない）",
    },
}


def tools():
    ok = {}
    n = 8
    H = SA(n, 0.05)
    u = start(n, "滑らか")
    tau = 2.0 / (n * float(np.abs(u).max()))
    U1, K1, U2, K2 = H.step(u, tau)
    e1 = float(np.abs(U2 - P134.NL(n, 0.05, "s").step(u, 0.0, tau, "S-a")).max())
    e1b = max(float(np.abs(K1 - H.A(U1, U1)).max()), float(np.abs(K2 - H.A(U2, U2)).max()))
    ok["K1"] = e1 <= 1e-12 and e1b <= 1e-10
    print("(K1) 段の値つきの S-a の 1 ステップ − 100 節の台本の解：%.1e。`K_i − P(νLU_i − N_s(U_i)U_i)` の最大 %.1e  %s" % (e1, e1b, "当たり" if ok["K1"] else "外れ"))
    Am = np.array([[GAM, 0.0], [1.0 - GAM, GAM]])
    b = np.array([1.0 - GAM, GAM])
    M = np.diag(b) @ Am + Am.T @ np.diag(b) - np.outer(b, b)
    e2 = float(np.abs(M - np.diag([-MU, MU])).max())
    ok["K2"] = e2 <= 1e-15
    print("(K2) S-a の `M = BA + AᵀB − bbᵀ` − `diag(−γ², +γ²)`：%.1e  %s" % (e2, "当たり" if ok["K2"] else "外れ"))
    rng = np.random.default_rng(3)
    e3 = -1e300
    for _ in range(5):
        w, q = rng.standard_normal(2 * n * n), AS.project(H.O, rng.standard_normal(2 * n * n))
        e3 = max(e3, float(q @ H.A(w, q)) / float(q @ q))
    e3b = float(np.abs(H.A(U1, u) - H.A(u, u) + GAM * tau * H.PN(K1, u)).max())
    ok["K3"] = e3 <= 1e-12 and e3b <= 1e-10
    print("(K3) `(q, A(w)q) ÷ ‖q‖²` の最大（乱数 5 組）%+.2e（≤ 0）。`A(Z₁)z − A(z)z + γτ P N_s(K₁)z` の残り %.1e  %s" % (e3, e3b, "当たり" if ok["K3"] else "外れ"))
    bad = cell(8, 0.0, 2.0, "粗い", 8)["bad"]
    ok["S1 感度"] = bad >= 1e-8
    print("(S1 感度) 既知の違反（増えの項を、根拠なく `−μτ²‖A(z)z‖²` に置いた式）の残差 ÷ Ẽ の最大（N = 8・粗い・ν = 0・CFL 2）%+.2e  %s" % (bad, "当たり" if ok["S1 感度"] else "外れ"))
    m0 = cell(8, 0.0, 2.0, "滑らか", 4)
    ok["M0"] = True
    print("(M0) N = 8・滑らか・ν = 0・CFL 2・4 ステップ：恒等式の残差 ÷ Ẽ の最大 %.1e" % m0["id"])
    return ok


def main():
    keys = list(PRED)
    hit = True
    for nu, cfl, kind in CELLS:
        try:
            r = cell(12, nu, cfl, kind)
        except RuntimeError as e:
            print("    %s・ν = %g・CFL %g：%s" % (kind, nu, cfl, e))
            hit = False
            continue
        okc = r["id"] <= 1e-10 and r["ineq"] <= 1e-10 and r["bnd"] <= 1e-10
        hit = hit and okc
        print("    %s・ν = %-4g・CFL %-3g：恒等式 %.1e｜不等式の残差の最大 %+.2e｜増えの項 − B の最大 %+.2e  %s" % (kind, nu, cfl, r["id"], r["ineq"], r["bnd"], "内" if okc else "外"))
    print("H0：恒等式・不等式・上限（8 組・全てのステップ）  %s" % ("当たり" if hit else "外れ"))
    return {keys[0]: hit}


def measure_sum():
    """測るだけ：ノルム・`Ẽ` の実際の動きと、増えの項の和・上限 B の和（16 ステップ。÷ 始めの Ẽ）。"""
    for nu, cfl, kind in CELLS + [(0.0, 5.0, "滑らか"), (0.05, 5.0, "滑らか")]:
        try:
            r = cell(12, nu, cfl, kind)
        except RuntimeError:
            print("    %s・ν = %g・CFL %g：解けない" % (kind, nu, cfl))
            continue
        print("    %s・ν = %-4g・CFL %-3g：ノルムの比 − 1 の最大 %+.2e｜`Ẽ ÷ Ẽ₀ − 1` の最大 %+.2e｜増えの項（正の分）の和 %.2e｜上限 B の和 %.2e" % (
            kind, nu, cfl, r["norm"], r["Et"], r["inc"], r["B"]), flush=True)


if __name__ == "__main__":
    entry11(tools, main, {"sum": measure_sum}, PRED, TOOLS, __file__)
