"""#640 stage 2b, the ring (no interface points; NOT CCD: the C0 piecewise quadratic Galerkin COMPARISON model):
the point error's order depends on the time. Prints (1) the Bloch dispersion of the uniform-mesh operator (the
physical branch and the spurious branch), (2) the single-mode ring (u = 1 + sin(2 pi x)/2) errors at t = 1/12 ... 1/3
on N = 64..512 with the beat factor |sin((c_p - c_s) pi k t)| predicted from (1).
Usage: OMP_NUM_THREADS=1 python -m prototypes.transport1d.s2b_ring_beat"""
import numpy as np

from prototypes.transport1d import s2, s2b


def bloch(N=64, ks=(1, 2, 4)):
    m = s2b.Model(N, 1, 0.0, 0.0, variant="K1")
    idx, Kl, KDl, Rl, *_ = m.elements(0.0)
    Ke, Re = Kl[0], (KDl + Rl)[0]
    out = {}
    for k in ks:
        th = 2 * np.pi * k / N
        P = np.array([[1, 0], [0, 1], [np.exp(1j * th), 0]])
        Q = np.array([[1, 0], [0, 1], [np.exp(-1j * th), 0]])
        lam = np.linalg.eigvals(np.linalg.solve(Q.T @ Ke @ P, Q.T @ Re @ P))
        out[k] = sorted(float(v) for v in lam.imag / (-2 * np.pi * k))        # phase speeds (exact: 1)
    return out


def single_mode(Ns=(64, 128, 256, 512), ts=(1 / 12, 1 / 8, 1 / 6, 1 / 4, 1 / 3), init="standard"):
    keep = s2.u0

    def u1(x, const=False):
        pi = s2.PI_LD if x.dtype == np.longdouble else np.pi
        return np.ones_like(x) if const else 1 + np.sin(2 * pi * x) / 2
    keep2 = s2b.u0pp

    def u1pp(x, const=False):
        pi = s2.PI_LD if x.dtype == np.longdouble else np.pi
        return np.zeros_like(x) if const else -2 * pi ** 2 * np.sin(2 * pi * x)
    s2.u0 = s2b.u0 = u1
    s2b.u0pp = u1pp
    try:
        res = {}
        for N in Ns:
            m = s2b.Model(N, 1, 0.0, 0.0, variant="K1", init=init)
            m.scheme = "U"
            out = []
            m.run(max(ts), list(ts), on_measure=lambda mm, t: out.append(float(np.abs(mm.snapshot(t)["e"]).max())))
            res[N] = out
    finally:
        s2.u0 = s2b.u0 = keep
        s2b.u0pp = keep2
    return res


if __name__ == "__main__":
    b = bloch()
    for k, v in b.items():
        print("bloch N=64 k=%d phase speeds (spurious, physical): %.6f %.6f" % (k, v[0], v[1]))
    cs = bloch(N=512, ks=(1,))[1][0]
    ts = (1 / 12, 1 / 8, 1 / 6, 1 / 4, 1 / 3)
    res = single_mode(ts=ts)
    Ns = sorted(res)
    for i, t in enumerate(ts):
        v = [res[N][i] for N in Ns]
        print("t=%.4f beat |sin((1-c_s) pi t)|=%.3f Linf %s slopes %s" % (
            t, abs(np.sin((1 - cs) * np.pi * t)), " ".join("%.3e" % a for a in v),
            " ".join("%.2f" % np.log2(v[j] / v[j + 1]) for j in range(len(v) - 1))))
