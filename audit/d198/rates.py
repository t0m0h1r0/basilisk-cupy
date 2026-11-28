"""out.jsonl の履歴から倍率と成長率を読む。hist の列：step, t, |uy_face(m=8)|, |f_row16(m=8)|, max_m|uy_face|, argmax m, max_m|f_row16|, xdev"""
import json, math, sys
import numpy as np
R = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "out_fixed.jsonl")]
R = [r for r in R if r["offset"] == 0.0 and r["ratio"] >= 100]
R.sort(key=lambda r: (r["mod"], r["ratio"], -r["dtn"], r["seed"]))
print("== xdev history (max |u - x mean|, |v|) at t")
T = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0]
for r in R:
    h = np.array(r["hist"])
    vals = []
    for t in T:
        sel = h[h[:, 1] <= t + 1e-9]
        vals.append("  --   " if len(sel) == 0 or h[-1, 1] < t - 0.01 else "%.1e" % sel[-1, 7])
    print("%-5s %5.0f dtN %.2f seed %.0e | %s" % (r["mod"], r["ratio"], r["dtn"], r["seed"], " ".join(vals)))
print("== growth in the linear window (max over x modes of |uy_face| between 1e-10 and 1e-4, after the dt ramp)")
for r in R:
    if r["mod"] not in ("base", "P5"):
        continue
    h = np.array(r["hist"])
    dt = np.diff(np.r_[0.0, h[:, 1]])
    ok = dt > 0.9 * np.median(dt)
    for col, name in ((4, "uy"), (6, "f"), (7, "xdev")):
        a = h[:, col]
        idx = []
        for i in range(len(a)):          # first passage window
            if a[i] > 1e-4:
                break
            if ok[i] and a[i] > 1e-10:
                idx.append(i)
        if len(idx) < 4:
            print("%-5s %5.0f dtN %.2f seed %.0e %-4s: window %d points" % (r["mod"], r["ratio"], r["dtn"], r["seed"], name, len(idx)))
            continue
        x, y = h[idx, 1], np.log(a[idx])
        rate = np.polyfit(x, y, 1)[0]
        d = np.median(dt)
        print("%-5s %5.0f dtN %.2f seed %.0e %-4s: factor/step %.3g  rate %.0f /time  (%d points, t %.3f-%.3f, modes %s)"
              % (r["mod"], r["ratio"], r["dtn"], r["seed"], name, math.exp(rate * d), rate, len(idx), x[0], x[-1],
                 sorted({int(m) for m in h[idx, 5]})))
