# s47 の出力（引数：出力の置き場）の、条件ごとの要約：最後の 2 つの対（32,64）（64,128）の次数 p の範囲と、band と central の比べ（18 個ずつ）
import re, sys, statistics as st
d = sys.argv[1]
def load(f):
    p = {}
    for l in open(f):
        m = re.search(r"次数 \((\d+),(\d+)\)：L∞ (\S+) 局所 L2 (\S+) 全体 L2 (\S+)", l)
        if m: p[int(m.group(1))] = [float(m.group(i)) for i in (3, 4, 5)]
    return p
conds = [("S", "0", "main_%s_%s"), ("T", "0", "x_T_0_%s_%s"), ("S", "6.25e-4", "x_S_6.25e-4_%s_%s"), ("S", "0.0625", "x_S_0.0625_%s_%s"), ("T", "6.25e-4", "x_T_6.25e-4_%s_%s"), ("T", "0.0625", "x_T_0.0625_%s_%s")]
for ic, mu, pat in conds:
    B, Cc = [], []
    for phi in ("0", "1_3", "2_3"):
        pb = load(d + "/" + pat % ("band", phi) + ".txt"); pc = load(d + "/" + pat % ("central", phi) + ".txt")
        for n in (32, 64):
            for q in range(3): B.append(pb[n][q]); Cc.append(pc[n][q])
    w = sum(1 for b, c in zip(B, Cc) if b <= c - 0.3); bt = sum(1 for b, c in zip(B, Cc) if b >= c + 0.3)
    print("ic %s mu %-8s: band p %.2f〜%.2f（中央値 %.2f）| central p %.2f〜%.2f（中央値 %.2f）| band が central より 0.3 以上 小さい %d/18・大きい %d/18 | band の 18 個中 ≥1.8：%d、≤1.5：%d" % (ic, mu, min(B), max(B), st.median(B), min(Cc), max(Cc), st.median(Cc), w, bt, sum(1 for b in B if b >= 1.8), sum(1 for b in B if b <= 1.5)))
