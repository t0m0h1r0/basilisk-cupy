"""design/319 17.3（Y0-3 の線の直し）：周期の斜めの帯 n = (1, 2) の、物理の幅の帯に入る点の数を、格子の段の数え上げで出す。
道具（`prototypes/mac_v3/errors3.py`）の関数は使わない。有理数の計算（端の判定に丸めが入らない）。

配置（道具の Y0-3 の試しと同じ：`Band((1, 2), d = 0.1, w = 0.5)`、`d₀ = 2.5/32`）
  s = (x + 2 y − 1/10) mod 1。界面（帯の端）は s = 0 と s = 1/2。帯の内：s の、最も近い端までの距離 ≤ d₀ |n|（|n| = √5）。
  点の位置と、段（k = i + 2 j。段ごとに N 個の点）：
    セルの中心 ((i + 1/2)/N, (j + 1/2)/N)：s = (k + 3/2)/N − 1/10
    u の面     ( i/N,        (j + 1/2)/N)：s = (k + 1)/N − 1/10
    v の面     ((i + 1/2)/N,  j/N       )：s = (k + 1/2)/N − 1/10
期待（この台本の出力。道具の数と、整数として一致すること）
  セル 704・2944・11520・45568、u の面 704・2816・11520・46080、v の面 704・2944・11520・45568（N = 32・64・128・256）
  厳密な面積 4 d₀ |n| = 0.698771。中心で数えた面積との差は 2/N 以下。

実行：python design/checks/319_y03_lattice_count.py
"""

import math
from fractions import Fraction as Fr

D0 = Fr(5, 64)                                   # 2.5 / 32
OFFSET = Fr(1, 10)
PHASES = {"セル": Fr(3, 2), "u の面": Fr(1), "v の面": Fr(1, 2)}
EXPECTED = {"セル": (704, 2944, 11520, 45568), "u の面": (704, 2816, 11520, 46080), "v の面": (704, 2944, 11520, 45568)}
GRIDS = (32, 64, 128, 256)


def count(n, phase):
    levels = 0
    for k in range(n):
        s = (Fr(k) + phase) / n - OFFSET
        s -= math.floor(s)
        dist = min(s, abs(s - Fr(1, 2)), 1 - s)
        if dist * dist <= 5 * D0 * D0:           # dist <= d0 sqrt(5), exactly
            levels += 1
    return levels * n                            # each level holds n points


if __name__ == "__main__":
    exact = 4 * float(D0) * math.sqrt(5.0)
    ok = True
    for name, phase in PHASES.items():
        c = [count(n, phase) for n in GRIDS]
        dev = [abs(x / n / n - exact) for x, n in zip(c, GRIDS)]
        good = tuple(c) == EXPECTED[name] and all(d <= 2.0 / n for d, n in zip(dev, GRIDS))
        ok = ok and good
        print("%-6s 数 %s  面積 %s  厳密との差 %s  %s" % (name, c, " ".join("%.4f" % (x / n / n) for x, n in zip(c, GRIDS)),
                                                 " ".join("%.4f" % d for d in dev), "一致" if good else "不一致"))
    print("厳密な面積 %.6f、上限 2/N：%s" % (exact, " ".join("%.4f" % (2.0 / n) for n in GRIDS)))
    print("ok" if ok else "NG")
    raise SystemExit(0 if ok else 1)             # a mismatch must fail the run (QA minor on PR #416)
