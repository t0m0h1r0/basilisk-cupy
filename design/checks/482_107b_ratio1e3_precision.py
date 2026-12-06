"""#482 順 107 の足し（#557 の正式の本：比 1e3 の内部の傾きが、流し直しで再現しない〔E 7455727045〕。F 7455733487 の「見込みの側の確かめ」）。
門つき（`_template.entry8`）。#518 の 70.6 節。
方式：模型 (d)（**CCD の結合の系の 2 階の作用素から導いた `T = I − (h²/24)D₂` を、随伴の対に使う形**。CCD そのものではない）に、右辺の直し
      （h²・h³ の項）を足した形。1 次元・定常・静止の界面。`482_107_jump_h3.py` の `run(corr=3)` と同じ式（その台本の関数を呼ぶ）。
何を確かめるか：倍精度で組み立てた行列 `L = Dm T diag(b) Tᵀ Gd / h` の要素の丸めが、比 1e3 で、内部の誤差（h⁴：n = 784 で 5e-10）と同じ桁の
      乱れを作る（E・A の観測）。**D の見方：`L` を組み立てずに、流束の形のまま `Dm(T(b ∘ (Tᵀ(Gd u))))/h` を拡張精度（x86 の 80 ビット、
      ε = 1.1e-19）で当てて残差を取れば、要素の丸めは入らない。** 倍精度の解きを前処理にした反復改良で、その残差を 0 にする：得られる解は、
      「倍精度の数として与えた T・R・右辺で決まる方式」の、丸めの無い解（丸め ≈ 1e-19 × r × n）。
      b は拡張精度で `1/(Tᵀ R)`、R = h/β（界面の区間は a h/β_左 + (1 − a) h/β_右）。T は倍精度の値をそのまま（方式の定義）。
格子・位相・比は、A の正式の本（`prototypes/iface1d/adjoint.py` の `SPEC_QS`・`SPEC_PHASES`）と同じ：n = 144・272・400・528・656・784、
      位相 a = 1/8・1/4・3/8・1/2（2 つの界面とも a）。読む量：内部（界面から 1/16 より遠い節点）の L∞ の誤差（定数は内部の平均で固定）
      ÷ max|u − 平均|（`482_107` の `run` の `inner`。A の「Q1c・[内部]・L∞」と同じ取り方）。

型（見込みを当てる配置の型）
  (r10) 比 10、(r1e3) 比 1e3。
道具の行（`--tools`）
  (K1) 既知の答え：比 10・位相 1/2・n = 784 の内部の誤差（倍精度の解き）が、A の記録を E が流し直した値 5.604e-10（#557 の 7455727045）に 1 % 以内。
  (K2) 比 10 では、拡張精度の解と倍精度の解の内部の誤差が、相対 1e-2 以内（比 10 は丸めが小さい：E の観測 0.1 %）。
  (K3) 反復改良の収束：比 1e3・n = 784 で、流束の形の残差（拡張精度）の最大 ÷ max|右辺| が 1e-15 以下。
  (S1 感度) 丸めが見える：比 1e3・n = 784・位相 1/2 で、|倍精度の解の内部の誤差 − 拡張精度の解の内部の誤差| ≥ 1e-12
       （値そのものは印字しない：見込み Q1 の前なので、差だけ）。
  (M0) 型ごとの最小の組（n = 144・272）：拡張精度の解の内部の誤差と傾き、倍精度との差。

見込み：下の PRED。**段 1（このコミット）は、構造の見込み Q0 だけ。M0 を出した後、段 2 のコミットで Q1〜Q3 を足して固定する。**

実行の記録
  （段 1 の後に書く）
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
from _template import entry8  # noqa: E402

_spec = importlib.util.spec_from_file_location("p107", os.path.join(_here, "482_107_jump_h3.py"))
P107 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P107)
P101 = P107.P101
LD = np.longdouble

TYPES = ["比 10", "比 1e3"]
GRIDS = (144, 272, 400, 528, 656, 784)
PHASES = (0.125, 0.25, 0.375, 0.5)
REC_E_R10 = 5.604e-10                             # #557 の E 7455727045：位相 0.5・比 10・n = 784 の流し直しの値

TOOLS = {
    "K1": {"長さ": "n = 784（記録と同じ格子）"},
    "K2": {"長さ": "n = 784"},
    "K3": {"長さ": "n = 784（最も厳しい組：比 1e3）"},
    "S1 感度": {"長さ": "n = 784"},
    "M0": {"長さ": "n = 144・272（印字だけ）"},
}

PRED = {
    "Q0 比 1 では、右辺の直しは 0 で、拡張精度の解と倍精度の解の内部の誤差は同じ": {
        "線": "比 1、位相 1/4・n = 272・528：直しの項 J₁ = J₂ = 0（厳密に 0）、|拡張精度 − 倍精度| の内部の誤差の差 ≤ 1e-12",
        "見積もり": "J_Γ は [1/β] に比例（#518 の 69 節の式）：比 1 で 0。丸めの乱れは r × n × 1e-16 の桁（比 1・n = 528 で 5e-14）",
        "感度": "S1 感度",
        "時刻": "該当しない：定常",
        "退化": "該当しない",
        "床": "該当しない：差そのものが丸めの量。線 1e-12 は見積もり 5e-14 の 20 倍",
        "型": ["比 10"],
        "最小": {"比 10": "該当しない：比 1 は、型 (r10)・(r1e3) の外の対照（式の恒等式 [1/β] = 0）。この読む行そのものが最小の組"},
    },
}


# ----------------------------------------------------------- 組み立てと、2 つの解き方 -----------------------------------------------------------
def setup(n, a, r, corr=3):
    ph = (a, a)
    L, b, T, info = P101.build(n, ph, r, "adjoint")
    g1, g2, a1, a2, x1, x2, beta, R = info
    x, u, f = P101.exact(n, ph, r)
    gam = np.zeros(n)
    if corr and r != 1.0:
        J1, J2 = P107.jumps(n, ph, r, corr)
        gam[g1], gam[g2] = -J1, -J2
    dph = np.minimum(np.abs(np.mod(x - x1 + 0.5, 1.0) - 0.5), np.abs(np.mod(x - x2 + 0.5, 1.0) - 0.5))
    return dict(n=n, r=r, L=L, b=b, T=T, info=info, u=u, f=f, gam=gam, inner=dph > 1.0 / 16.0)


def inner_err(S, sol):
    e = np.asarray(sol, float) - S["u"]
    e = e - e[S["inner"]].mean()
    return float(np.abs(e[S["inner"]]).max() / np.abs(S["u"] - S["u"].mean()).max())


def solve64(S):
    """倍精度：`482_107` の `run` と同じ（組み立てた L、最小二乗）。"""
    n = S["n"]
    h = 1.0 / n
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
    rhs = S["f"] + (Dm @ S["T"] @ (S["b"] * (S["T"].T @ S["gam"]))) / h
    return np.linalg.lstsq(S["L"], rhs - rhs.mean(), rcond=1e-13)[0]


def _dm(v):
    return v - np.roll(v, 1)


def _gd(v):
    return np.roll(v, -1) - v


def factored(S):
    """拡張精度の、流束の形の作用素と右辺。T は倍精度の値をそのまま拡張精度に（方式の定義）。b・R・h は拡張精度で作る。"""
    n, r = S["n"], S["r"]
    g1, g2, a1, a2, x1, x2, beta, R = S["info"]
    h = LD(1) / LD(n)
    Rl = h / beta.astype(LD)
    Rl[g1] = LD(a1) * h + (LD(1) - LD(a1)) * h / LD(r)
    Rl[g2] = LD(a2) * h / LD(r) + (LD(1) - LD(a2)) * h
    Tl = S["T"].astype(LD)
    bl = LD(1) / (Tl.T @ Rl)
    gam = S["gam"].astype(LD)

    def apply(v):
        return _dm(Tl @ (bl * (Tl.T @ _gd(v)))) / h

    rhs = S["f"].astype(LD) + _dm(Tl @ (bl * (Tl.T @ gam))) / h
    return apply, rhs - rhs.mean()


def refine(S, apply, rhs, iters=8, mode="factored"):
    """倍精度の解き（縁つきの行列の LU）を前処理にした反復改良。mode = "factored"：残差は流束の形（拡張精度）。
    mode = "rounded"：残差は、倍精度で組み立てた L を拡張精度に写した物（＝丸めた行列の、丸めの無い解に収束する）。"""
    from scipy.linalg import lu_factor, lu_solve
    n = S["n"]
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = S["L"]
    A[:n, n] = 1.0
    A[n, 0] = 1.0
    lu = lu_factor(A)
    Ll = S["L"].astype(LD) if mode == "rounded" else None
    op = (lambda v: Ll @ v) if mode == "rounded" else apply
    sol = np.zeros(n, LD)
    hist = []
    for _ in range(iters):
        res = rhs - op(sol)
        res = res - res.mean()
        hist.append(float(np.abs(res).max() / np.abs(rhs).max()))
        d = lu_solve(lu, np.r_[np.asarray(res, float), 0.0])[:n]
        sol = sol + d.astype(LD)
    res = rhs - op(sol)
    hist.append(float(np.abs(res - res.mean()).max() / np.abs(rhs).max()))
    return sol, hist


def case(n, a, r, modes=("f64", "ld")):
    S = setup(n, a, r)
    out = {}
    if "f64" in modes:
        out["f64"] = inner_err(S, solve64(S))
    if "ld" in modes or "rounded" in modes:
        apply, rhs = factored(S)
        if "ld" in modes:
            sol, hist = refine(S, apply, rhs)
            out["ld"], out["res"] = inner_err(S, sol), hist[-1]
        if "rounded" in modes:
            sol, hist = refine(S, apply, rhs, mode="rounded")
            out["rounded"] = inner_err(S, sol)
    return out


def slope(e0, e1, n0, n1):
    return math.log(e0 / e1) / math.log(n1 / n0)


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    c10 = case(784, 0.5, 10.0)
    ok["K1"] = abs(c10["f64"] / REC_E_R10 - 1) <= 0.01
    print("(K1) 比 10・位相 1/2・n = 784 の内部の誤差（倍精度）%.4e（E の流し直し %.3e、比 %.4f）  %s"
          % (c10["f64"], REC_E_R10, c10["f64"] / REC_E_R10, "当たり" if ok["K1"] else "外れ"))
    ok["K2"] = abs(c10["ld"] / c10["f64"] - 1) <= 1e-2
    print("(K2) 比 10：拡張精度 %.4e、倍精度との相対の差 %.1e  %s" % (c10["ld"], abs(c10["ld"] / c10["f64"] - 1), "当たり" if ok["K2"] else "外れ"))
    c3 = case(784, 0.5, 1e3)
    ok["K3"] = c3["res"] <= 1e-15
    print("(K3) 比 1e3・n = 784：流束の形の残差（拡張精度）÷ max|右辺| = %.1e  %s" % (c3["res"], "当たり" if ok["K3"] else "外れ"))
    dd = abs(c3["f64"] - c3["ld"])
    ok["S1 感度"] = dd >= 1e-12
    print("(S1 感度) 比 1e3・n = 784・位相 1/2：|倍精度 − 拡張精度| の内部の誤差の差 %.2e  %s" % (dd, "当たり" if ok["S1 感度"] else "外れ"))
    for r, name in ((10.0, "r10"), (1e3, "r1e3")):
        m = {n: case(n, 0.25, r) for n in (144, 272)}
        print("(M0) (%s) 位相 1/4：拡張精度の内部の誤差 n = 144・272：%.4e・%.4e（傾き %.2f）。倍精度との差 %.1e・%.1e"
              % (name, m[144]["ld"], m[272]["ld"], slope(m[144]["ld"], m[272]["ld"], 144, 272),
                 abs(m[144]["f64"] - m[144]["ld"]), abs(m[272]["f64"] - m[272]["ld"])))
    ok["M0"] = True
    return ok


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def main():
    res = {}
    hit = True
    for n in (272, 528):
        S = setup(n, 0.25, 1.0)
        z = float(np.abs(S["gam"]).max())
        c = case(n, 0.25, 1.0)
        d = abs(c["f64"] - c["ld"])
        hit = hit and z == 0.0 and d <= 1e-12
        print("Q0：比 1・n = %d：直しの項の最大 %.1e、|拡張精度 − 倍精度| %.1e" % (n, z, d))
    print("Q0  %s" % ("当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("Q0")][0]] = hit
    return res


if __name__ == "__main__":
    entry8(tools, main, {}, PRED, TOOLS, __file__)
