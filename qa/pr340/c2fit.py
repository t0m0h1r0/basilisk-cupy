"""E: PR 340 row C2 — the fit d(dt) = A dt + (3/4) B dt^2 on the three differences of four values of dt, and the ratio
A dt / (B dt^2) at the smallest dt that the row compares with <= 0.1."""
import numpy as np
dt = np.array([8.0, 4.0, 2.0]) * 1e-3
for name, d in (("dt^2 (second order)", dt ** 2), ("dt (first order)", dt), ("dt^0.6 (as read near walls)", 0.01 * dt ** 0.6),
                ("dt^2 + 0.05 dt^1 small linear part", dt ** 2 + 2e-5 * dt), ("dt^3 (third order)", dt ** 3), ("dt^1.5", dt ** 1.5)):
    A, B = np.linalg.lstsq(np.column_stack([dt, 0.75 * dt ** 2]) / d[:, None], np.ones(3), rcond=None)[0]
    ratio = A * dt[-1] / (B * dt[-1] ** 2)
    print("  %-40s A %+.2e B %+.2e | ratio %+8.3f | '<= 0.1' as written: %-5s | ratios r %s" % (name, A, B, ratio, ratio <= 0.1, ["%.2f" % (d[i] / d[i + 1]) for i in range(2)]))
