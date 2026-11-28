import json, math, sys
import numpy as np
for r in sorted(map(json.loads, open(sys.argv[1])), key=lambda r: (r["case"], r.get("offset") or 0, r.get("V") or 0, r.get("t_end") or 0)):
    h = np.array(r["hist"])
    if r["case"] == "M1":      # cols: step, t, |uy_face m8|, |f_row16 m8|, max|uy_face|, mode, max|f_row16|, xdev
        dt = np.median(np.diff(h[:, 1]))
        out = "M1 offset %.3f: t_first %s xdev max %.1e f_change %.1e" % (r["offset"], r["t_first"], r["xdev_max"], r["f_change"])
        for col, name in ((4, "uy"), (6, "f")):
            a = h[:, col]
            idx = []
            for i in range(len(a)):
                if a[i] > 1e-4:
                    break
                if a[i] > 1e-10:
                    idx.append(i)
            if len(idx) >= 5:
                s = np.polyfit(h[idx, 1], np.log(a[idx]), 1)[0]
                out += " | %s factor/step %.3f rate %.1f (%d pts, t %.3f-%.3f)" % (name, math.exp(s * dt), s, len(idx), h[idx[0], 1], h[idx[-1], 1])
            else:
                out += " | %s window %d pts, amplitude at t=0.1/0.5/2: %s" % (name, len(idx), " ".join("%.1e" % a[h[:, 1] <= t + 1e-9][-1] for t in (0.1, 0.5, 2.0)))
        print(out)
    else:                       # cols: step, t, xdev, |f m5-8|, max f mode, mean v, max|u|
        T = [0.05, 0.2, 0.5, 1, 2, 3, 4, 5, 6, 7, 8]
        row = lambda col: " ".join("%.1e" % h[h[:, 1] <= t + 1e-9][-1, col] for t in T if t <= h[-1, 1] + 1e-6)
        print("M2 V=%.1f shift=%s t=%.2f blew=%s mass err %.1e umax %.2f" % (r["V"], r.get("shift", 0.0), h[-1, 1], r["blew"], r["mass"], h[-1, 6]))
        print("    xdev at t=%s : %s" % (T, row(2)))
        print("    f modes 5-8          : %s" % row(3))
