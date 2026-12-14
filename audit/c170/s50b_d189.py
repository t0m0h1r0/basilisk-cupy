"""s50_prereg.md の追補：(D189) 写しと R_cons。"""
import math, numpy as np
import s50_map as M, s51_dof189 as S
def dofs_d189(N, rho, a):
    h = 1.0 / N; uf, d, xf = S.d189(N, rho, a)
    rb = S.cell_rho(N, rho, a); rL = np.roll(rb, 1)
    m_u = (h / 2) * (rL + rb); xc0 = np.arange(N) * h
    v = (M.Gv(xc0 + h) - M.Gv(xc0)) / h; m_v = rb * h
    return uf, v, m_u, m_v
def rcons(u, v, mu, mv):
    p = mu * u; N = u.size
    pc = 0.5 * np.roll(p, 1)[0::2] + p[0::2] + 0.5 * np.roll(p, -1)[0::2]
    mc = 0.5 * np.roll(mu, 1)[0::2] + mu[0::2] + 0.5 * np.roll(mu, -1)[0::2]
    vc = (mv[0::2] * v[0::2] + mv[1::2] * v[1::2]) / (mv[0::2] + mv[1::2])
    return pc / mc, vc
if __name__ == "__main__":
    Ns = (16, 32, 64, 128, 256)
    for rho in (1.0, 10.0, 1000.0):
        P = []
        det = []
        for phi in (0.0, 1 / 3, 2 / 3):
            a = phi / 16.0; D = {N: dofs_d189(N, rho, a) for N in Ns}
            dN = {N: M.norms((D[N][0] - rcons(*D[2 * N])[0], D[N][1] - rcons(*D[2 * N])[1]), N, a) for N in Ns[:-1]}
            ps = [np.log2(dN[N] / dN[2 * N]) for N in (32, 64)]
            P.append(np.concatenate(ps)); det.append((phi, [dN[N] for N in Ns[:-1]]))
        v = np.concatenate(P)
        print("rho %g (D189 写し・R_cons) 格子の間の差 d_N の p：%.2f〜%.2f（中央値 %.2f）≥1.8：%d/18 ≤1.5：%d/18" % (rho, v.min(), v.max(), np.median(v), (v >= 1.8).sum(), (v <= 1.5).sum()))
        for phi, dl in det:
            print("   φ=%.2f d_N（N=16…128）の L∞：%s | 局所 RMS：%s | 全体 RMS：%s" % (phi, " ".join("%.2e" % x[0] for x in dl), " ".join("%.2e" % x[1] for x in dl), " ".join("%.2e" % x[2] for x in dl)))
