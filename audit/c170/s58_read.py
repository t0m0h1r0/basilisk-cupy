"""D の順 191b の固定した読み（4ffbd20）を、s58_out/ の出力（C の自前の実装）に当てる。"""
import re, math, statistics as st, glob, sys
d = sys.argv[1]
rows = {}
for f in sorted(glob.glob(d + "/s58_*.log")):
    for l in open(f):
        m = re.match(r"N=(\d+) phi=([\d.]+) rho=\S+ t=([\d.]+)：質量のノルム (\S+) L∞ (\S+) 最大の誤差のセル：後ろの縁の ([+-][\d.]+)", l)
        if m: rows[(int(m.group(1)), float(m.group(2)), float(m.group(3)))] = (float(m.group(4)), float(m.group(5)), float(m.group(6)))
P1, P2 = [], []
for N in (128, 256):
    for phi in (0.2, 0.5, 0.8):
        for t in (0.5, 1.0, 2.0):
            P1.append(math.log2(rows[(N, phi, 2 * t)][0] / rows[(N, phi, t)][0])); P2.append(math.log2(rows[(N, phi, 2 * t)][1] / rows[(N, phi, t)][1]))
p1 = [0.37 <= x <= 0.57 for x in P1]; p2 = [0.25 <= x <= 0.55 for x in P2]; med = st.median(P1)
print("P1 %d/18 中央値 %.3f 範囲 %.3f〜%.3f｜P2 %d/18 中央値 %.3f 範囲 %.3f〜%.3f" % (sum(p1), med, min(P1), max(P1), sum(p2), st.median(P2), min(P2), max(P2)))
print("語：", "成立" if (all(p1) and all(p2)) else ("不成立" if (med <= 0.30 or med >= 0.62) else "判断できない"))
