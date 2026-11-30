"""E: PR 335 (design/268 section 7.4) — the proposed reading table applied to synthetic field differences.
r = d_N(dt) / d_N(dt/2), q = d_N(dt) / d_2N(dt) (design/240 16.4). e(dt, h) is the time error's term."""
def cls(r, q):                                     # design/268 7.4 at 15a722c
    if 0.8 <= q <= 1.3: return "T2" if r >= 3.3 else "T1" if r <= 2.5 else "T12"
    if q < 0.8: return "M"
    if 1.8 <= q <= 2.8: return "P1" if r >= 1.7 else "M"
    if q >= 3.3: return "P2" if r >= 0.9 else "M"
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

# a scan over e = dt^p h^s: which exponents are accepted although the term is not within O(h^2 + h dt + dt^2)
bad = []
for i in range(-20, 41):
    for j in range(-30, 41):
        p, s = i / 10, j / 10
        r, q = 2 ** p, 2 ** s
        if cls(r, q) in ok:
            inside = p >= 0 and s >= 0 and (p + s) >= 2 - 0.45      # total order near 2 with non-negative powers
            if not inside: bad.append((p, s, cls(r, q)))
from collections import Counter
print("scan e = dt^p h^s, accepted although p < 0, s < 0 or p + s < 1.55:", len(bad), dict(Counter(c for *_, c in bad)))
if bad:
    for c in ("T2", "P1", "P2"):
        v = [(p, s) for p, s, k in bad if k == c]
        if v: print("   %s: p %.1f..%.1f, s %.1f..%.1f" % (c, min(p for p, _ in v), max(p for p, _ in v), min(s for _, s in v), max(s for _, s in v)))
