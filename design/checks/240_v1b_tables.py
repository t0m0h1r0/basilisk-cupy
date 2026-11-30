"""design/240 の 17 節の表：A の V1-2b・V1-4b の読みの記録（`docs/figures/r0t_v1_b_<試験>_read.json`、ノート141）から、
場の差 d = |u(Δt) − u(Δt/2)| の、h と Δt への依存を取り出す。ソルバーは動かさない（記録の値の割り算だけ）。

  (1) 周期（mix）：q が大きい組（近似射影の項が支配）の係数 K = d / (ν Δt h²)
  (2) 壁のある箱：内部（壁から 0.125 以上）の係数 C = d / (Δt h²)
  (3) 壁のある箱：壁の近く（壁から 2 セル以内）の、局所の指数（Δt を半分・h を半分・CFL を固定して h を半分）
  (4) N = 64 の T1 の 2 組：分母の側の組の q、格子の間の差 e = d_64 − d_128 の Δt への依存

実行：python design/checks/240_v1b_tables.py [記録のディレクトリ]       （既定は docs/figures）
"""

import json
import math
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("docs", "figures")


def load(which):
    for name in ("r0t_v1_b_%s_read.json" % which, "%s_read.json" % which):
        p = os.path.join(D, name)
        if os.path.exists(p):
            return json.load(open(p))["pairs"]
    raise FileNotFoundError(which)


def get(P, nu, n, cfl, t, quantity, region="all"):
    for p in P:
        if (abs(p["nu"] - nu) < 1e-6 and p["n"] == n and abs(p["cfl"] - cfl) < 1e-12 and abs(p["t"] - t) < 1e-9
                and p["quantity"] == quantity and p["region"] == region):
            return p["d"]
    return None


def l2(x):
    return math.log(x) / math.log(2.0)


if __name__ == "__main__":
    P2, P4 = load("V1-2b"), load("V1-4b")
    nus = sorted({p["nu"] for p in P2})
    print("(1) 周期（mix）：K = d / (ν Δt h²)。Δt = CFL / (2N)。括弧は q = d_64 / d_128（同じ Δt）")
    for nu in nus[3:]:
        for qn in ("max", "L2"):
            for t in (0.125, 0.25, 0.5):
                out = []
                for c in (0.25, 0.125, 0.0625):
                    a, b = get(P2, nu, 64, c, t, qn), get(P2, nu, 128, 2 * c, t, qn)
                    dt, h = c / 128.0, 1.0 / 64.0
                    out.append("%.0f / %.0f (q %.2f)" % (a / (nu * dt * h * h), b / (nu * dt * (h / 2) ** 2), a / b))
                print("   ν = %-6.3g %-3s t = %-5g  N = 64 / 128、Δt = 1.95e-3, 9.8e-4, 4.9e-4： %s" % (nu, qn, t, "； ".join(out)))
    print("(2) 壁のある箱の内部（壁から 0.125 以上）：C = d / (Δt h²)。Δt = CFL / (4N)")
    for nu in (0.05, 0.18):
        for qn in ("max", "L2"):
            for t in (0.5, 1.0):
                c64 = [get(P4, nu, 64, c, t, qn, "interior") / ((c / 256.0) / 64.0 ** 2) for c in (0.5, 0.25, 0.125)]
                c128 = [get(P4, nu, 128, c, t, qn, "interior") / ((c / 512.0) / 128.0 ** 2) for c in (0.5, 0.25)]
                print("   ν = %-5g %-3s t = %-3g  N = 64：%s   N = 128：%s" % (nu, qn, t, " ".join("%.0f" % v for v in c64),
                                                                          " ".join("%.0f" % v for v in c128)))
    print("(3) 壁のある箱の壁の近く（壁から 2 セル以内）：d と、局所の指数")
    print("    a_Δt = log2(d(Δt)/d(Δt/2))（同じ格子）、a_h = log2(d_64/d_128)（同じ Δt）、a_CFL = log2(d_64/d_128)（同じ CFL）")
    for nu in (0.05, 0.18):
        for qn in ("max", "L2"):
            for t in (0.5, 1.0):
                d64 = [get(P4, nu, 64, c, t, qn, "wall2") for c in (0.5, 0.25, 0.125)]
                d128 = [get(P4, nu, 128, c, t, qn, "wall2") for c in (0.5, 0.25)]
                print("   ν = %-5g %-3s t = %-3g d_64 = %s  d_128 = %s | a_Δt：64：%.2f %.2f、128：%.2f | a_h：%.2f %.2f | a_CFL：%.2f %.2f"
                      % (nu, qn, t, " ".join("%.2e" % v for v in d64), " ".join("%.2e" % v for v in d128),
                         l2(d64[0] / d64[1]), l2(d64[1] / d64[2]), l2(d128[0] / d128[1]),
                         l2(d64[1] / d128[0]), l2(d64[2] / d128[1]), l2(d64[0] / d128[0]), l2(d64[1] / d128[1])))
    print("(4) N = 64 の T1 の 2 組（V1-2b、max）：d、q（分子の組・分母の組）、格子の間の差 e = d_64 − d_128")
    for nu, t, c_num in ((nus[2], 0.125, 0.125), (nus[4], 0.5, 0.25)):
        d64 = {c: get(P2, nu, 64, c, t, "max") for c in (0.25, 0.125, 0.0625)}
        d128 = {c: get(P2, nu, 128, 2 * c, t, "max") for c in (0.25, 0.125, 0.0625)}
        c_den = c_num / 2.0
        print("   ν = %.3g、t = %g：r_64 = %.2f（分子の組 q = %.2f、**分母の組 q = %.2f**）。同じ Δt の N = 128 の r = %.2f"
              % (nu, t, d64[c_num] / d64[c_den], d64[c_num] / d128[c_num], d64[c_den] / d128[c_den], d128[c_num] / d128[c_den]))
        e = [d64[c] - d128[c] for c in (0.25, 0.125, 0.0625)]
        print("      e（Δt = 1.95e-3, 9.8e-4, 4.9e-4）= %s。Δt に比例する項なら 1/2 ずつ、Δt² の項なら 1/4 ずつ減る"
              % " ".join("%.2e" % v for v in e))
        # e = a x + b / x + c x^2 at x = 4, 2, 1 (three points, three terms: only an illustration of what would fit)
        import numpy as np

        A = np.array([[4.0, 0.25, 16.0], [2.0, 0.5, 4.0], [1.0, 1.0, 1.0]])
        a, b, c2 = np.linalg.solve(A, np.array(e))
        print("      3 点を a Δt + b/Δt + c Δt² に当てた場合の、最も小さい Δt の組での内訳：a %.2e、b %.2e、c %.2e（点と項の数が同じ：例示）"
              % (a, b, c2))
    print("ok")
