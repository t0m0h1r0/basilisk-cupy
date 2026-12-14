"""順 192 段 4 の C の自前の実装での 1 回（読みは D の固定：#518 の枝の commit 8318e1f の 482_192b_sixth_order_check.py の頭の文。s64_prereg.md）。
使い方：python s64_main.py <作業数>。結果は s64_out/run.json、読みは s64_out/read.txt。1 回だけ（当たっても外れても、流し直さない・候補を替えない）。"""
import json, math, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from multiprocessing import Pool
import s64_fast6 as F
NF, PH, TS = (128, 256, 512), (0.2, 0.5, 0.8), (0.125, 0.25, 0.5, 1.0)
KIND = {"S6": ("6pt", (3, 4, 5, 6), 3), "N6": ("6pt", (), 3)}
def job(a):
    kind, N, phi = a
    base, kill, wc = KIND[kind]
    r = F.run(N, phi, base, kill, wc, list(TS))
    return a, {str(t): v for t, v in r.items()}
def sl(a, b): return math.log(a / b) / math.log(2.0)
def read(res):
    g = lambda kind, N, phi, t, k: res[(kind, N, phi)][str(t)][k]
    out = {}
    for kind in ("S6", "N6"):
        H = {k: [sl(g(kind, a, p, t, k), g(kind, b, p, t, k)) for p in PH for t in TS for a, b in ((128, 256), (256, 512))] for k in ("linf", "mass")}
        T = {k: [math.log(g(kind, N, p, TS[i + 1], k) / g(kind, N, p, TS[i], k)) / math.log(TS[i + 1] / TS[i]) for N in (256, 512) for p in PH for i in (1, 2)] for k in ("linf", "mass")}
        deg = any(g(kind, N, p, t, k) < 1e-7 for N in NF for p in PH for t in TS for k in ("linf", "mass"))
        out[kind] = {"H": H, "T": T, "deg": deg}
    md = lambda x: float(np.median(x))
    s, n = out["S6"], out["N6"]
    P1 = md(s["H"]["linf"]) >= 1.80 and not s["deg"]
    P2 = md(s["H"]["linf"]) - md(n["H"]["linf"]) >= 0.15 and not (s["deg"] or n["deg"])
    P3 = md(s["T"]["linf"]) <= 0.25 and md(s["T"]["mass"]) <= 0.20 and not s["deg"]
    P4 = md(s["H"]["mass"]) >= 2.25 and not s["deg"]
    bad = md(s["H"]["linf"]) <= 1.70 or md(s["T"]["mass"]) >= 0.30
    word = "成立" if (P1 and P2 and P3) else ("不成立" if bad else "判断できない")
    return out, dict(P1=P1, P2=P2, P3=P3, P4=P4, word=word), md
if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.makedirs("s64_out", exist_ok=True)
    jobs = sorted([(k, N, p) for k in KIND for N in NF for p in PH], key=lambda a: -a[1])
    with Pool(nw) as pool: res = dict(pool.imap_unordered(job, jobs, chunksize=1))
    json.dump({"|".join(map(str, k)): v for k, v in res.items()}, open("s64_out/run.json", "w"), indent=1)
    out, P, md = read(res)
    L = []
    for kind in ("S6", "N6"):
        o = out[kind]
        L.append("%s：L∞ の格子の次数（24 個）最小 %.2f 中央値 %.2f 最大 %.2f／質量のノルムの格子の次数 中央値 %.2f／時刻の指数（12 個）L∞ 中央値 %.2f 質量 中央値 %.2f／退化 %s" % (
            kind, min(o["H"]["linf"]), md(o["H"]["linf"]), max(o["H"]["linf"]), md(o["H"]["mass"]), md(o["T"]["linf"]), md(o["T"]["mass"]), o["deg"]))
    L.append("P1 %s・P2 %s（差 %.2f）・P3 %s・P4 %s  → 語：%s" % (P["P1"], P["P2"], md(out["S6"]["H"]["linf"]) - md(out["N6"]["H"]["linf"]), P["P3"], P["P4"], P["word"]))
    for kind in ("S6", "N6"):
        for N in NF:
            for p in PH:
                L.append("%s N=%d φ=%.1f " % (kind, N, p) + " ".join("t=%g L∞ %.3e 質量 %.3e dE %.1e" % (float(t), v["linf"], v["mass"], v["dE"]) for t, v in sorted(res[(kind, N, p)].items(), key=lambda kv: float(kv[0]))))
    open("s64_out/read.txt", "w").write("\n".join(L)); print("\n".join(L[:4]))
