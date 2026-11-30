"""E: PR 340 at 3c4a7a6 — the r / q table of 10.6 on synthetic terms, and mixtures dt^2 + c h dt."""
def judge(r, q):
    if r <= 2.5: return "stop"
    if r < 3.3 or r > 4.7 or q < 0.8: return "unverifiable"
    return "inside"
d = lambda e, t, h: abs(e(t, h) - e(t / 2, h))
for name, e in (("dt^2", lambda t, h: t * t), ("h dt", lambda t, h: h * t), ("h^2 dt^2", lambda t, h: h * h * t * t), ("dt^2/h", lambda t, h: t * t / h),
                ("dt^2/h^2", lambda t, h: t * t / h ** 2), ("h^2/dt", lambda t, h: h * h / t), ("h^2 (no dt)", lambda t, h: h * h)):
    a, b = d(e, 0.01, 1 / 64), d(e, 0.005, 1 / 64); r = a / b if b else 0.0; q = a / d(e, 0.01, 1 / 128) if d(e, 0.01, 1 / 128) else 0.0
    print("  %-14s r %5.2f q %5.2f -> %s" % (name, r, q, judge(r, q)))
# largest dt-proportional share s (of the dt^2 part, finest difference) still "inside" by r
s = max(x / 1000 for x in range(0, 2000) if judge((4 + 2 * x / 1000) / (1 + x / 1000), 1.0) == "inside")
print("  mixture: a dt-proportional part up to %.2f of the dt^2 part stays inside by r (C2's line is 0.1)" % s)
