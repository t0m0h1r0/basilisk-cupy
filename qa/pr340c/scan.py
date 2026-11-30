"""E: PR 340 at 8c9832c — mixtures of dt^2 and h dt: how large can the dt-proportional part be and still end up
"inside the prediction" (all raw pairs T2 with r <= 4.7, and C2 |A| dt / (B dt^2) <= 0.1)?"""
import numpy as np
exec(open(__file__.replace("scan.py", "launder.py")).read().split("for b in")[0])
dtv = np.array(DT); worst = 0.0
for b in np.linspace(0, 1.0, 20001):
    ok = True
    for n in (64, 128):
        d = np.array([0.75 * t ** 2 + b / n * t / 2 for t in DT])
        r = d[:-1] / d[1:]; q = [(0.75 * t ** 2 + b / 64 * t / 2) / (0.75 * t ** 2 + b / 128 * t / 2) for t in DT]
        A, B = np.linalg.lstsq(np.column_stack([dtv, 0.75 * dtv ** 2]) / d[:, None], np.ones(3), rcond=None)[0]
        ok &= all(cls(x, y) == "T2" and x <= 4.7 for x in r for y in q) and B > 0 and abs(A) * DT[-1] / (B * DT[-1] ** 2) <= 0.1
    if ok: worst = max(worst, (b / 64 * DT[-1] / 2) / (0.75 * DT[-1] ** 2))
print("largest h dt part / dt^2 part (smallest dt, N = 64) still read as inside the prediction: %.2f" % worst)
