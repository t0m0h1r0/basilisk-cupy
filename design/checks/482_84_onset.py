"""#482 順 84：線形の列の「増幅の始まり」を、密度比 r とクーラン数 C の関数として ―― 周期ごとの固有値が 1 を超え始める密度比 r*(C, m, N)。門つき（`_template.entry5`）。
**試作のコードは、読む・呼ぶだけ（`482_74_p1c_specific_term.Mode` を通して `Grid3`・`Transport3Box`・`advect_rate3`）。新しい方式の候補は出さない。未監修。**
読んだコード：36.0・39.0 節の表と同じ（この台本は、新しい関数を読んでいない）。配置は Y7 の型（帯の幅 N/4、`U = (1, 0)`、`dt = C h`、K-A、P1c）。C は 1/整数（帯が整数ステップで 1 セル進む）。

式（本文は #518 の 44 節）
  周期の写像 `F(r) = S⁻¹ L_{n−1} ⋯ L_0`、`L_k = P_{k+1} T_k (I − G_k)`。`G_0 ∝ r`（36 節）で、ほかの因子は r → ∞ で極限を持つ：**`F(r) ≈ F_∞ − r B`（r について 1 次）**。
  増幅の始まり r* は「`F(r)` の固有値が単位円を出る最小の r」。閉じた式は無い：下の表は、二分法で出した値。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 答えの分かっている行：提供側の P1c（C = 0.5、密度比 5e3、N = 64、m = 4）の周期ごとの固有値の最大 ≤ 1 + 1e-9（補題 78-1 と、輸送・射影の非拡大）。
    (T2) 二分法：合成の関数（しきい 1234.5）で、しきいを 5 % 以内で返す。
    (S1 感度) K-A の P1c（C = 0.25、密度比 1e4、N = 64、m = 4）の固有値の最大 ≥ 1.1（37.1 節の表：1.1396）。物差しが、増幅を見分ける。
  `--read`：見込みは PRED。 `--measure cmax`：密度比 1000 での、C ごとの固有値。

実行の記録（コミット 3087412。`--tools`・`--read`・`--ack`・`--measure cmax` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）：(T1) 1.000000000000 ｜ (T2) 1242.5 ｜ (S1 感度) 1.139644
  `--read`（見込み 3 本とも当たり）
    O1 傾きのノルム 4.5251e-04、2 つの傾きの差 ÷ ノルム 0.0011
    N = 64・m = 4：C = 1/2 → r* = 407（C r* 203.7、C² r* 101.8、‖P₂TG₀‖ 0.659）、1/3 → 966（322.0、107.3、0.908）、1/4 → 1718（429.4、107.4、1.010）、1/8 → 7243（905.4、113.2、1.223）
    N = 64・m = 8：C = 1/2 → 454（226.9、113.4、1.141）、1/4 → 2056（514.0、128.5、1.824）。N = 64・m = 2・C = 1/4 → 3166（791.6、197.9、0.799）。N = 32・m = 2・C = 1/4 → 1781（445.1、111.3、1.048）
  `--measure cmax`（測るだけ。密度比 1000、N = 64、m = 2・4・8）：C = 1/2：1.006368・1.034219・1.020121。C = 1/3：1.000000・1.000371・1.000000。C = 1/4・1/5・1/6・1/8：全て 1.000000
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry5  # noqa: E402


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


M74 = _load("m74_for84", "482_74_p1c_specific_term.py")
Mode = M74.Mode
EPS = 1e-6

TOOLS = {
    "T1": {"長さ": "該当しない：周期の積の固有値（時間発展の長さに依らない）"},
    "T2": {"長さ": "二分法 7 回：区間 [300, 3e4] の対数の幅 ÷ 2⁷ = 3.7 %（線 5 % より細かい）"},
    "S1 感度": {"長さ": "該当しない：周期の積の固有値"},
}

PRED = {
    "O1 周期の写像は、密度比について 1 次": {
        "線": "N = 64、m = 4、K-A、C = 0.25：`F(r)` を r = 2e3・4e3・8e3 で作り、差分の傾き `(F(8e3) − F(4e3))/4e3` と `(F(4e3) − F(2e3))/2e3` の差が、後者のノルムの 5 % 以下（2 ノルム）",
        "見積もり": "`G_0 ∝ r`、ほかの因子の r への依り方は `ρ₂/ρ₁ = 1/r` の程度（5e-4）",
        "感度": "S1 感度",
        "時刻": "該当しない：周期の写像（帯が 1 セル進む 4 ステップ）",
        "退化": "後者のノルムが 0 なら外れ（r に依らない＝見立てが違う）",
    },
    "O2 増幅の始まりの密度比は、クーラン数が大きいほど小さい": {
        "線": "N = 64、m = 4、K-A：`r*(C = 0.25) ÷ r*(C = 0.5)` が [2, 8]（`C r` 一定なら 2、`C² r` 一定なら 4）",
        "見積もり": "余裕の診断の材料（#482 の 7367123725）：C = 0.25 で 2e3 と 3e3 の間に始まり、C = 0.5 では 1e3 で既に 1.034",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "どちらかの r* が、区間 [300, 3e4] の中に無ければ外れ",
    },
    "O3 格子を粗くしても（同じ物理の波数）、始まりは同じ程度": {
        "線": "C = 0.25、K-A：`r*(N = 32, m = 2) ÷ r*(N = 64, m = 4)` が [0.67, 1.5]",
        "見積もり": "増幅は、縁の先の 2〜3 セルの所（切り替え）で起き、帯の幅（セルの数）には依りにくい。ただし、セルで測った波数（2πm/N）は同じ",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "どちらかの r* が区間の中に無ければ外れ",
    },
}


def floquet(args):
    n, ratio, m, C, carry = args
    return Mode(n, ratio, m, carry, C=C).build().floquet("P1c")


def bisect(fun, lo=300.0, hi=3e4, it=7):
    """fun(r) > 1 + EPS になる最小の r（対数の二分法）。区間の中に無ければ None。"""
    if fun(hi) <= 1.0 + EPS or fun(lo) > 1.0 + EPS:
        return None
    for _ in range(it):
        mid = math.sqrt(lo * hi)
        if fun(mid) > 1.0 + EPS:
            hi = mid
        else:
            lo = mid
    return math.sqrt(lo * hi)


def onset(args):
    n, m, C = args
    r = bisect(lambda x: floquet((n, x, m, C, "KA")))
    if r is None:
        return args, None, None, None
    md = Mode(n, r, m, "KA", C=C).build()
    P0, P2, Ak, Tk, Gk = md.parts[0]
    return args, r, md.wnorm(P2 @ Tk @ Gk, 0, 1), md.floquet("P1c")


def tools():
    ok = {}
    t1 = floquet((64, 5e3, 4, 0.5, "donor"))
    ok["T1"] = t1 <= 1.0 + 1e-9
    print("(T1) 提供側の P1c（C = 0.5、密度比 5e3）：周期ごとの固有値の最大 %.12f  %s" % (t1, "当たり" if ok["T1"] else "外れ"))
    b = bisect(lambda x: 1.0 + (2e-6 if x > 1234.5 else 0.0))
    ok["T2"] = b is not None and abs(b / 1234.5 - 1.0) <= 0.05
    print("(T2) 二分法（しきい 1234.5）：%.1f  %s" % (b, "当たり" if ok["T2"] else "外れ"))
    s1 = floquet((64, 1e4, 4, 0.25, "KA"))
    ok["S1 感度"] = s1 >= 1.1
    print("(S1 感度) K-A の P1c（C = 0.25、密度比 1e4）：%.6f  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def fmat(ratio):
    md = Mode(64, ratio, 4, "KA", C=0.25).build()
    F = np.eye(md.nz)
    for k in range(md.ncyc):
        F = md.Lc[k] @ F
    return md.Sb @ F


def main():
    from multiprocessing import Pool
    with Pool(3) as pool:
        F2, F4, F8 = pool.map(fmat, (2e3, 4e3, 8e3))
    s1, s2 = (F4 - F2) / 2e3, (F8 - F4) / 4e3
    n1 = float(np.linalg.norm(s1, 2))
    o1v = float(np.linalg.norm(s2 - s1, 2)) / n1 if n1 > 0 else float("inf")
    print("    O1 傾きのノルム %.4e、2 つの傾きの差 ÷ ノルム %.4f" % (n1, o1v), flush=True)
    jobs = [(64, 4, 0.5), (64, 4, 0.25), (64, 4, 0.125), (32, 2, 0.25), (64, 2, 0.25), (64, 8, 0.25), (64, 8, 0.5), (64, 4, 1.0 / 3.0)]
    with Pool(8) as pool:
        res = pool.map(onset, jobs)
    R = {}
    for (n, m, C), r, pg, fl in res:
        R[(n, m, round(C, 4))] = r
        if r is None:
            print("    N = %d・m = %d・C = %.4f：区間 [300, 3e4] の中に、始まりが無い" % (n, m, C), flush=True)
        else:
            print("    N = %d・m = %d・C = %.4f：r* = %.0f ｜ C r* = %.1f ｜ C² r* = %.1f ｜ r* での ‖P₂TG₀‖ %.3f ｜ そこでの固有値 %.6f" % (n, m, C, r, C * r, C * C * r, pg, fl), flush=True)
    a, b, c = R.get((64, 4, 0.25)), R.get((64, 4, 0.5)), R.get((32, 2, 0.25))
    out = {"O1 周期の写像は、密度比について 1 次": n1 > 0 and o1v <= 0.05,
           "O2 増幅の始まりの密度比は、クーラン数が大きいほど小さい": a is not None and b is not None and 2.0 <= a / b <= 8.0,
           "O3 格子を粗くしても（同じ物理の波数）、始まりは同じ程度": a is not None and c is not None and 0.67 <= c / a <= 1.5}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


def main_cmax():
    """測るだけ：密度比 1000 での、C ごとの周期の固有値の最大（N = 64、m = 2・4・8）と、1 ステップのノルムの最大。"""
    from multiprocessing import Pool
    jobs = [(64, 1e3, m, 1.0 / q, "KA") for q in (2, 3, 4, 5, 6, 8) for m in (2, 4, 8)]
    with Pool(9) as pool:
        vals = pool.map(floquet, jobs)
    for j, v in zip(jobs, vals):
        print("    密度比 1000・C = 1/%d・m = %d：周期ごとの固有値の最大 %.6f" % (round(1.0 / j[3]), j[2], v), flush=True)


if __name__ == "__main__":
    entry5(tools, main, {"cmax": main_cmax}, PRED, TOOLS, __file__)
