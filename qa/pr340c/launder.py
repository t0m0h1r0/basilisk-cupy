"""E: PR 340 at 78b8760 — a time error with a dt-proportional part (h dt, which V-1 reads as a stop) mixed with dt^2:
its class, and its class after the field extrapolation that removes the part proportional to h (design/268 7.4).
d_N(dt) = a * (dt^2 - (dt/2)^2) + b * h * (dt - dt/2), with the two terms in the same spatial shape."""
DT = [1 / 512, 1 / 1024, 1 / 2048]           # the three differences of the four dt of C1
def cls(r, q):
    if 0.8 <= q <= 1.3: return "T2" if r >= 3.3 else "T1" if r <= 2.5 else "T12"
    if q < 0.8: return "M"
    if 1.8 <= q <= 2.8: return "P1" if r >= 1.7 else "M"
    if q >= 3.3: return "P2" if r >= 0.9 else "M"
    return "M"
for b in (0.05, 0.1, 0.2, 0.4):
    a = 1.0
    d = lambda dt, n: a * 0.75 * dt ** 2 + b * (1 / n) * dt / 2
    raw = [cls(d(DT[i], n) / d(DT[i + 1], n), d(DT[i], 64) / d(DT[i], 128)) for n in (64, 128) for i in range(2)]
    ex = lambda dt: 2 * d(dt, 128) - d(dt, 64)                      # the part proportional to h removed
    share = (b / 64 * DT[-1] / 2) / (a * 0.75 * DT[-1] ** 2)
    print("b = %-5s h*dt part / dt^2 part at the smallest dt, N = 64: %5.2f | classes %s | q %s | after the extrapolation r = %s -> %s" % (
        b, share, raw, ["%.2f" % (d(t, 64) / d(t, 128)) for t in DT], ["%.2f" % (ex(DT[i]) / ex(DT[i + 1])) for i in range(2)], cls(ex(DT[0]) / ex(DT[1]), 1.0)))
