# s48 の出力（引数：出力の置き場）の、s48_prereg.md の規則での答え
import re, sys, statistics as st
d = sys.argv[1]
def load(f):
    p = {}
    for l in open(f):
        m = re.search(r"次数 \((\d+),(\d+)\)：L∞ (\S+) 局所 L2 (\S+) 全体 L2 (\S+)", l)
        if m: p[int(m.group(1))] = [float(m.group(i)) for i in (3, 4, 5)]
    return p
def vals(mode, rho, ic, kind, val):
    out = []
    for ph in ("0", "1_3", "2_3"):
        p = load("%s/%s_%s_%s_%s_%s_%s.txt" % (d, mode, ph, rho, ic, kind, val))
        for n in (32, 64): out += p[n]
    return out
def verdict_a(c, b):
    if sum(1 for x in c if x >= 1.8) == 18 and st.median(b) <= 1.5 and sum(1 for x in b if x <= 1.5) >= 6: return "band だけ落ちる"
    if sum(1 for x in c if x >= 1.8) >= 16 and sum(1 for x in b if x >= 1.8) >= 16: return "両方保つ"
    return "読めない"
print("== (A) rho=1・ic T")
for kind, val, label in (("mu", "0", "表1 mu=0"), ("mu", "6.25e-4", "表1 mu=6.25e-4"), ("mu", "0.0625", "表1 mu=0.0625"), ("re", "100", "表2 Re=100"), ("re", "1", "表2 Re=1")):
    c = vals("central", "1", "T", kind, val); b = vals("band", "1", "T", kind, val)
    print("%s: central p %.2f〜%.2f（中央値 %.2f、≥1.8：%d/18）| band p %.2f〜%.2f（中央値 %.2f、≥1.8：%d/18、≤1.5：%d/18）→ %s" % (label, min(c), max(c), st.median(c), sum(x >= 1.8 for x in c), min(b), max(b), st.median(b), sum(x >= 1.8 for x in b), sum(x <= 1.5 for x in b), verdict_a(c, b)))
print("== (B) central・粘度 0")
for ic in ("S", "T"):
    for rho in ("1", "10", "100", "1000"):
        c = vals("central", rho, ic, "mu", "0"); keep = sum(x >= 1.8 for x in c); brk = sum(x <= 1.5 for x in c)
        print("ic %s rho=%s: p %.2f〜%.2f（中央値 %.2f）、≥1.8：%d/18、≤1.5：%d/18 → %s" % (ic, rho, min(c), max(c), st.median(c), keep, brk, "保つ" if keep >= 15 else ("割る" if brk >= 9 else "読めない")))
