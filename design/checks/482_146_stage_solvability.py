"""#482 順 146（B 7490675946。行：G1・G7）：中点則の形・挟む組み（歪対称・粘性 0）の段の式が、粗い場・CFL 5 で解けなかったのは、方式の性質（実数の解が無い・一意でない）か、解き方の側か。#518 の 111 節。門つき（`_template.entry12`）。
**方式（同一性）**：100 節と同じ（A の `prototypes/g1/advect_steady.py` の作用素を呼ぶ：差分・補間は CCD から導いた作用素。歪対称の分けた形 `N_s`。運ぶ場＝段の値。時間は中点則）。
  **新しい時間の形・新しい解き方の採用の提案ではない**：下の「続けて解く」解き方は、解が在る事を数で見る為の道具（確かめの物差し）。
段の式（ν = 0。発散 0 の空間の上で）：`Φ(ū) := ū + c B(ū, ū) − u = 0`、`c = τ/2`、`B(F, q) = P N_s(F) q`（P：離散の射影）。`(q, B(F, q)) = 0`（どの F でも：補題 115-1）。`u⁺ = 2ū − u`。
理論（111.1 節）
  命題 146-1（存在：証明）：どの u・どの τ > 0 でも、実数の解 ū が在り、`‖ū‖ ≤ ‖u‖`。
    〔`(Φ(ū), ū) = ‖ū‖² − (u, ū) ≥ ‖ū‖(‖ū‖ − ‖u‖)`：半径 R > ‖u‖ の球面の上で正。有限次元の連続な写像で、球面の上で `(Φ(x), x) > 0` なら、球の中に零点が在る（Brouwer の不動点定理の系）。〕
  命題 146-2（どの解でも、ノルムは保たれる：証明）：段の式の実数の解 ū は、どれも `(ū − u, ū) = 0` を満たし、`‖2ū − u‖ = ‖u‖`。⇒ 100 節の証明の前提は、「解き方が、段の式を（止める線まで）満たす ū を返した」だけで足りる（どの解かは問わない）。
  命題 146-3（一意：証明。小さい刻みで）：`λ(q) := max |固有値|（発散 0 の空間の上の、2 次形式 δ ↦ (B(δ, q), δ) の対称な行列）`。2 つの解 ū₁・ū₂ は `‖ū₁ − ū₂‖² = −c (B(ū₁ − ū₂, ū₂), ū₁ − ū₂)` を満たすので、
    **`c × sup{λ(q)：‖q‖ ≤ ‖u‖} < 1` なら、解は 1 つ。** `λ(q) ≤ β‖q‖`（β：格子で決まる定数）なので、`τ < 2/(β‖u‖)` で一意。
道具の行（`--tools`）
  (K1) 式の確かめ：乱数の ū・u で `(Φ(ū), ū) − (‖ū‖² − (u, ū))` ≤ 1e-12 ×（大きさ）。`(B(δ, q), δ)` ＝ `δᵀ S_q δ`（`S_q`：`λ(q)` を取る対称な行列）≤ 1e-12。
  (K2) 既に在る観測の再現（C の #482 7490633226 の 5）：粗い場（乱数の場の射影・最大 1.9・N = 12・種 0〜5）・ν = 0・CFL 5 の中点則の段を、始めの値 u の Newton 法（毎回ヤコビ行列を作り直す：100 節の台本の解き）で解くと、6 本のうち 1 本以上が失敗する。
  (K3) 物差し（続けて解く解き方）の既知の答え：Newton 法が解ける組（粗い場・CFL 0.5）で、続けて解いた解 ＝ Newton 法の解（差 ≤ 1e-9）。
  (S1 感度) 残差の物差しが、解でない物を見る：解に 1e-6 の乱れを足すと、残差（相対）が 1e-8 以上。
見込み：下の PRED（**どれも、命題からの堅い行**。段 1 で固定）。測るだけの行：`multi`（CFL 5 で、始めの値を替えて解を探す：解が 1 つかどうか）、`lam`（`c λ(u)` の値）。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
import scipy.linalg as sla  # noqa: E402
import scipy.optimize as sopt  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402

_spec = importlib.util.spec_from_file_location("p134", os.path.join(_here, "482_134_nonlinear_advection_spec.py"))
P134 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P134)
AS = P134.AS
TY = "単相・周期・非線形（運ぶ場＝段の値）・歪対称の形・中点則・粘性 0・右辺なし"
FIX = {"配置": "2 次元・周期・一辺 1・密度 1", "格子": "N = 12", "粘性": "0", "始めの値": "乱数の場（種 0〜5）の離散の射影を、最大 1.9 にそろえた物（粗い場）", "段": "1 ステップ目の、中点則の段の式"}
_Z = {}


class Stage:
    """発散 0 の空間の座標 z（`u = Z z`）での、中点則の段の式 `Φ(z) = z + c ZᵀN_s(Zz)Zz − z_u`。"""

    def __init__(self, n, seed, cfl):
        self.O = AS.ops(n)
        if n not in _Z:
            _Z[n] = sla.null_space(self.O["D"])
        self.Z = _Z[n]
        u = AS.project(self.O, np.random.default_rng(seed).standard_normal(2 * n * n))
        self.u = u * (1.9 / float(np.abs(u).max()))
        self.tau = cfl / (n * 1.9)
        self.c = 0.5 * self.tau
        self.zu = self.Z.T @ self.u
        self.n = n

    def phi(self, z, c=None):
        c = self.c if c is None else c
        U = self.Z @ z
        return z + c * (self.Z.T @ (AS.adv(self.O, U, "s") @ U)) - self.zu

    def jac(self, z, c=None):
        c = self.c if c is None else c
        U = self.Z @ z
        return np.eye(len(z)) + c * (self.Z.T @ ((AS.adv(self.O, U, "s") + P134.bmat(self.O, U, "s")) @ self.Z))

    def res(self, z):
        return float(np.linalg.norm(self.phi(z)) / np.linalg.norm(self.zu))

    def newton(self, z0, c=None, itmax=60):
        """素の Newton 法（始めの値 z0）。返す：(z, 収束したか)。"""
        z = z0.copy()
        for _ in range(itmax):
            try:
                dz = np.linalg.solve(self.jac(z, c), -self.phi(z, c))
            except np.linalg.LinAlgError:
                return z, False
            z = z + dz
            if not np.all(np.isfinite(z)) or float(np.linalg.norm(z)) > 1e6 * float(np.linalg.norm(self.zu)):
                return z, False
            if float(np.linalg.norm(dz)) <= 1e-13 * (1.0 + float(np.linalg.norm(z))):
                return z, True
        return z, False

    def continuation(self):
        """続けて解く（確かめの物差し）：c を 0 から目標まで上げながら、前の解を始めの値に Newton 法。失敗したら刻みを半分に。返す：(z, 成功か, 段の数)。"""
        z, c, dc, steps = self.zu.copy(), 0.0, self.c / 8.0, 0
        while c < self.c - 1e-15:
            cn = min(self.c, c + dc)
            zn, ok = self.newton(z, cn)
            steps += 1
            if ok:
                z, c = zn, cn
                dc = min(dc * 1.5, self.c - c + 1e-300)
            else:
                dc *= 0.5
                if dc < self.c * 1e-6 or steps > 400:
                    return z, False, steps
        return z, True, steps

    def lsq(self, z0):
        """最小 2 乗（Levenberg–Marquardt）で `‖Φ‖` を小さくし、Newton 法で仕上げる。返す：(z, 成功か)。"""
        r = sopt.least_squares(self.phi, z0, jac=self.jac, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=400)
        z, ok = self.newton(r.x, itmax=20)
        return (z, ok) if ok and self.res(z) <= 1e-10 else (r.x, self.res(r.x) <= 1e-10)

    def plain(self):
        """100 節の台本の段の解き（始めの値 u の Newton 法）。返す：成功か。"""
        S = P134.NL(self.n, 0.0, "s")
        try:
            ub = S.solve(self.u, self.c, 0.0, 1.0, self.u)
        except (RuntimeError, np.linalg.LinAlgError, FloatingPointError, ValueError):
            return False, None
        return bool(np.all(np.isfinite(ub))), ub

    def smat(self, q):
        """`λ(q)` を取る対称な行列 `S_q`：`(B(δ, q), δ) = δᵀ S_q δ`（発散 0 の空間の座標で）。"""
        Bq = self.Z.T @ (P134.bmat(self.O, q, "s") @ self.Z)
        return 0.5 * (Bq + Bq.T)

    def lam(self, q):
        return float(np.abs(np.linalg.eigvalsh(self.smat(q))).max())


def find(st):
    """解を探す：続けて解く → だめなら最小 2 乗。返す：(z か None, 手段)。"""
    z, ok, _n = st.continuation()
    if ok and st.res(z) <= 1e-10:
        return z, "続けて解く"
    z, ok = st.lsq(st.zu.copy())
    if ok:
        return z, "最小 2 乗"
    return None, "見つからない"


SEEDS = (0, 1, 2, 3, 4, 5)
TOOLS = {
    "K1": {"長さ": "該当しない：式（N = 8）"},
    "K2": {"長さ": "N = 12、1 つの段（6 つの種）"},
    "K3": {"長さ": "N = 12、1 つの段（CFL 0.5）"},
    "S1 感度": {"長さ": "N = 12、1 つの段"},
}

PRED = {
    "T0（命題 146-1・146-2：証明）粗い場・CFL 5・20 でも、段の式の実数の解は在り、見つかった解は、どれも `‖ū‖ ≤ ‖u‖` で、ノルムを厳密に保つ": {
        "線": "N = 12・ν = 0・粗い場（種 0〜5）× CFL 5・20 の 12 組：解（残差 ≤ 1e-10）が、少なくとも 6 組で見つかり、見つかった解の全てで `‖ū‖/‖u‖ ≤ 1 + 1e-10`、`|‖2ū − u‖/‖u‖ − 1| ≤ 1e-9`",
        "見積もり": "命題 146-1（Brouwer の不動点定理の系）・146-2（代数）。「見つかる」は、解き方（続けて解く・最小 2 乗）の話で、定理ではない：線は、12 組の半分",
        "感度": "S1 感度",
        "時刻": "1 つの段（1 ステップ目）",
        "退化": "見つからない組は、ノルムの行に数えない（数は印字する）",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"CFL": [5.0, 20.0]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、命題（証明）"},
        "参照": "無い：段の式の残差とノルムで読む（参照の解を使わない）",
        "切り方": "無い：場の全体のノルムで読む（切らない）",
    },
    "T1（命題 146-3：証明）一意の条件 `c × β‖u‖ < 1` を満たす刻みでは、始めの値を替えても、同じ解に着く": {
        "線": "N = 12・ν = 0・粗い場（種 0・1）：`c β̄ ‖u‖ = 0.5` になる刻み（`β̄`：`λ(q)/‖q‖` の、道具の行で出した上の値）で、始めの値 5 つ（u と、乱数 4 つ）から最小 2 乗で着いた解の、互いの差の最大 ÷ ‖u‖ ≤ 1e-8",
        "見積もり": "命題 146-3：`‖ū₁ − ū₂‖² ≤ c λ(ū₂)‖ū₁ − ū₂‖²`、`λ(ū₂) ≤ β̄‖ū₂‖ ≤ β̄‖u‖`",
        "感度": "S1 感度",
        "時刻": "1 つの段",
        "退化": "解に着かなかった始めの値は、数えない（数は印字する。2 つ以上が着く事）",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"種": [0, 1]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、命題（証明）"},
        "参照": "無い：解どうしの差で読む",
        "切り方": "無い：場の全体で読む（切らない）",
    },
}


def beta_bar(st):
    """`λ(q) ≤ β̄‖q‖` の β̄（上の値）：`S_q = Σ_i q_i S_i`（q について 1 次）なので、`‖S_q‖₂ ≤ ‖q‖₂ × √(λ_max(Σ_i S_i²))`。"""
    d = st.Z.shape[1]
    acc = np.zeros((d, d))
    for i in range(d):
        Si = st.smat(st.Z[:, i])
        acc += Si @ Si
    return math.sqrt(float(np.linalg.eigvalsh(acc).max()))


_BB = {}


def bbar(n):
    if n not in _BB:
        _BB[n] = beta_bar(Stage(n, 0, 1.0))
    return _BB[n]


def tools():
    ok = {}
    st = Stage(8, 0, 2.0)
    rng = np.random.default_rng(7)
    z, d = rng.standard_normal(len(st.zu)), rng.standard_normal(len(st.zu))
    q = st.Z @ rng.standard_normal(len(st.zu))
    e1 = abs(float(st.phi(z) @ z) - (float(z @ z) - float(st.zu @ z))) / float(z @ z)
    U = st.Z @ d
    e1b = abs(float(d @ (st.Z.T @ (AS.adv(st.O, U, "s") @ q))) - float(d @ st.smat(q) @ d)) / float(d @ d)
    ok["K1"] = e1 <= 1e-12 and e1b <= 1e-12 * float(np.linalg.norm(q)) * 100
    print("(K1) `(Φ(ū), ū) − (‖ū‖² − (u, ū))`（相対）%.1e、`(B(δ, q), δ) − δᵀS_qδ`（相対）%.1e  %s" % (e1, e1b, "当たり" if ok["K1"] else "外れ"))
    fails = [not Stage(12, s, 5.0).plain()[0] for s in SEEDS]
    ok["K2"] = sum(fails) >= 1
    print("(K2) 粗い場・ν = 0・CFL 5・始めの値 u の Newton 法（100 節の台本の解き）：6 本のうち失敗 %d 本（種 %s）  %s" % (sum(fails), "・".join(str(s) for s, f in zip(SEEDS, fails) if f) or "―", "当たり" if ok["K2"] else "外れ"))
    s3 = Stage(12, 0, 0.5)
    okp, ub = s3.plain()
    zc, okc, _n = s3.continuation()
    e3 = float(np.linalg.norm(s3.Z @ zc - ub) / np.linalg.norm(ub)) if (okp and okc) else float("inf")
    ok["K3"] = e3 <= 1e-9
    print("(K3) 続けて解いた解 − Newton 法の解（粗い場・CFL 0.5。相対）%.1e  %s" % (e3, "当たり" if ok["K3"] else "外れ"))
    v = s3.res(zc + 1e-6 * float(np.linalg.norm(zc)) * rng.standard_normal(len(zc)) / math.sqrt(len(zc)))
    ok["S1 感度"] = v >= 1e-8 and s3.res(zc) <= 1e-12
    print("(S1 感度) 解の残差 %.1e、解に 1e-6 の乱れを足した時の残差 %.1e  %s" % (s3.res(zc), v, "当たり" if ok["S1 感度"] else "外れ"))
    print("(記録) `β̄`（N = 12：`λ(q) ≤ β̄‖q‖` の上の値）%.3f。粗い場（種 0）の ‖u‖ %.3f、`λ(u)` %.3f（`λ(u)/‖u‖` %.3f）" % (bbar(12), float(np.linalg.norm(Stage(12, 0, 1.0).u)), Stage(12, 0, 1.0).lam(Stage(12, 0, 1.0).u), Stage(12, 0, 1.0).lam(Stage(12, 0, 1.0).u) / float(np.linalg.norm(Stage(12, 0, 1.0).u))))
    return ok


def main():
    keys = list(PRED)
    res = {}
    found, good = 0, True
    for cfl in (5.0, 20.0):
        for s in SEEDS:
            st = Stage(12, s, cfl)
            z, how = find(st)
            if z is None:
                print("    CFL %-4g・種 %d：見つからない（始めの値 u の Newton 法：%s）" % (cfl, s, "成功" if st.plain()[0] else "失敗"), flush=True)
                continue
            found += 1
            nu_, nz = float(np.linalg.norm(st.zu)), float(np.linalg.norm(z))
            cons = abs(float(np.linalg.norm(2 * z - st.zu)) / nu_ - 1.0)
            okc = nz / nu_ <= 1 + 1e-10 and cons <= 1e-9
            good = good and okc
            print("    CFL %-4g・種 %d：解が在る（%s。残差 %.1e）｜`‖ū‖/‖u‖` %.6f｜`|‖2ū − u‖/‖u‖ − 1|` %.1e｜始めの値 u の Newton 法：%s｜`c λ(ū)` %.2f  %s" % (
                cfl, s, how, st.res(z), nz / nu_, cons, "成功" if st.plain()[0] else "失敗", st.c * st.lam(st.Z @ z), "内" if okc else "外"), flush=True)
    res[keys[0]] = found >= 6 and good
    print("T0：解が見つかった組 %d／12、見つかった解のノルムの行  %s" % (found, "当たり" if res[keys[0]] else "外れ"))
    hit = True
    for s in (0, 1):
        st = Stage(12, s, 1.0)
        nu_ = float(np.linalg.norm(st.zu))
        st.c = 0.5 / (bbar(12) * nu_)
        st.tau = 2 * st.c
        rng = np.random.default_rng(100 + s)
        sols = []
        for k in range(5):
            z0 = st.zu.copy() if k == 0 else nu_ * rng.standard_normal(len(st.zu)) / math.sqrt(len(st.zu)) * 3.0
            z, okz = st.lsq(z0)
            if okz:
                sols.append(z)
        dmax = max((float(np.linalg.norm(a - b)) for a in sols for b in sols), default=float("inf")) / nu_
        okc = len(sols) >= 2 and dmax <= 1e-8
        hit = hit and okc
        print("    種 %d：`c β̄‖u‖ = 0.5` の刻み（CFL %.2e）：解に着いた始めの値 %d／5、解どうしの差の最大 ÷ ‖u‖ %.1e  %s" % (s, st.tau * 12 * 1.9, len(sols), dmax, "内" if okc else "外"), flush=True)
    res[keys[1]] = hit
    print("T1：一意の条件の内では、同じ解に着く  %s" % ("当たり" if hit else "外れ"))
    return res


def measure_multi():
    """測るだけ：CFL 5 で、始めの値を替えて解を探す（最小 2 乗）：違う解が在るか。種 0〜2、始めの値 8 つ。"""
    for s in (0, 1, 2):
        st = Stage(12, s, 5.0)
        nu_ = float(np.linalg.norm(st.zu))
        rng = np.random.default_rng(200 + s)
        sols = []
        z, how = find(st)
        if z is not None:
            sols.append(z)
        for k in range(8):
            z0 = nu_ * rng.standard_normal(len(st.zu)) / math.sqrt(len(st.zu)) * rng.uniform(0.3, 1.0)
            zz, okz = st.lsq(z0)
            if okz and all(float(np.linalg.norm(zz - a)) > 1e-6 * nu_ for a in sols):
                sols.append(zz)
        print("    種 %d・CFL 5：見つかった、互いに違う解の数 %d｜`‖ū‖/‖u‖` %s｜`c λ(ū)` %s｜ヤコビ行列の最小の特異値 %s" % (
            s, len(sols), "・".join("%.4f" % (float(np.linalg.norm(a)) / nu_) for a in sols), "・".join("%.2f" % (st.c * st.lam(st.Z @ a)) for a in sols),
            "・".join("%.2e" % float(np.linalg.svd(st.jac(a), compute_uv=False).min()) for a in sols)), flush=True)


def measure_lam():
    """測るだけ：`c λ(u)`（一意の条件の左辺の、始めの場での値）。粗い場（種 0）と、滑らかな場（100 節の製造解の t = 0）。CFL 0.5・2・5。"""
    for name in ("粗い", "滑らか"):
        st = Stage(12, 0, 1.0)
        u = st.u if name == "粗い" else AS.project(st.O, P134.exact(12, 0.0))
        lam, nu_ = st.lam(u), float(np.linalg.norm(u))
        print("    %s場：‖u‖ %.3f、`λ(u)` %.3f、`β̄‖u‖` %.3f｜`c λ(u)`（CFL 0.5・2・5）%s｜`c β̄‖u‖` %s" % (
            name, nu_, lam, bbar(12) * nu_, "・".join("%.3f" % (0.5 * cfl / (12 * float(np.abs(u).max())) * lam) for cfl in (0.5, 2.0, 5.0)),
            "・".join("%.2f" % (0.5 * cfl / (12 * float(np.abs(u).max())) * bbar(12) * nu_) for cfl in (0.5, 2.0, 5.0))), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"multi": measure_multi, "lam": measure_lam}, PRED, TOOLS, __file__)
