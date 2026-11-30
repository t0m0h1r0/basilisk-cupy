"""E: PR 335 (design/268 section 7.4) — the proposed reading table applied to synthetic field differences.
r = d_N(dt) / d_N(dt/2), q = d_N(dt) / d_2N(dt) (design/240 16.4). e(dt, h) is the time error's term."""
def cls(r, q):
    if q <= 1.3: return "T2" if r >= 3.3 else "T1" if r <= 2.5 else "T12"
    if 1.8 <= q <= 2.8: return "P1" if r >= 1.7 else "M"
    if q >= 3.3: return "P2"
    return "M"
ok = {"T2", "P1", "P2"}
d = lambda e, dt, h: abs(e(dt, h) - e(dt / 2, h))
rows = [("dt^2                 (inside the condition)", lambda t, h: t * t, True), ("h dt                 (inside)", lambda t, h: h * t, True),
        ("h^2 dt               (inside)", lambda t, h: h * h * t, True), ("dt                   (outside)", lambda t, h: t, False),
        ("dt / h               (outside)", lambda t, h: t / h, False), ("dt^2 / h             (outside: grows with N)", lambda t, h: t * t / h, False),
        ("dt^2 / h^2           (outside: stiff form)", lambda t, h: t * t / h ** 2, False), ("dt^3 / h^2           (outside)", lambda t, h: t ** 3 / h ** 2, False),
        ("h^2 / dt             (outside: grows as dt -> 0)", lambda t, h: h * h / t, False), ("h^2 / sqrt(dt)       (outside: grows as dt -> 0)", lambda t, h: h * h / t ** 0.5, False)]
for name, e, inside in rows:
    r = d(e, 0.01, 1 / 64) / d(e, 0.005, 1 / 64); q = d(e, 0.01, 1 / 64) / d(e, 0.01, 1 / 128); c = cls(r, q)
    print("  %-52s r %5.2f q %5.2f -> %-3s %s" % (name, r, q, c, "" if (c in ok) == inside else ("<- counted as satisfying" if c in ok else "<- not counted")))
print("differences from 4 values of dt: d(dt) = u(dt) - u(dt/2) gives %d differences and %d ratios r" % (3, 2))
