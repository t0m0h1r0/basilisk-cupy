# E's own implementation of design 17.2c C1 (periodic only), on top of the prototype's transport, unchanged
import sys, math, numpy as np
sys.path.insert(0, sys.argv[1])
from prototypes.mac_v3.transport3 import Transport3
R = lambda a, s, ax: np.roll(a, s, ax)

def make(g, mode):
    class T(Transport3):
        stats = {"coef": 0.0, "thmin": 1.0, "xi": 0.0, "d": 0.0}
        def _sweep(self, d, f, pu, pv, u, v, u0, v0, cu, cv, dt, c):
            h = self.g.h; r1, r2 = self.g.rho1, self.g.rho2
            Phi = (cu if d == "x" else cv) * dt * h
            phi = self._phase_flux(d, f, cu if d == "x" else cv, dt)
            M = r1 * phi + r2 * (Phi - phi)
            ex, ey = cu - u, cv - v            # donor(Uh) - donor(carried) = donor(Uh - carried)
            ax = 0 if d == "x" else 1
            # per component: (mass flux on the face between dual k and k+1 along ax, k the lower index)
            if d == "x":
                Fm_u = 0.5 * (M + R(M, -1, 0))                                   # between u_i, u_{i+1}
                eu = np.where(Fm_u > 0, ex, R(ex, -1, 0))
                Mv = 0.5 * (M + R(M, 1, 1))                                      # between v_{i-1}, v_i at x = i h
                Fm_v = R(Mv, -1, 0)                                              # between v_i, v_{i+1}
                ev = np.where(Fm_v > 0, ey, R(ey, -1, 0))
            else:
                Fm_v = 0.5 * (M + R(M, -1, 1))
                ev = np.where(Fm_v > 0, ey, R(ey, -1, 1))
                Mu = 0.5 * (M + R(M, 1, 0))                                      # between u_{j-1}, u_j
                Fm_u = R(Mu, -1, 1)
                eu = np.where(Fm_u > 0, ex, R(ex, -1, 1))
            self.log.append((ax, (Fm_u, eu), (Fm_v, ev), self.g.face_mass(f)))
            return super()._sweep(d, f, pu, pv, u, v, u0, v0, cu, cv, dt, c)
        def step(self, f, u, v, cu, cv, dt):
            self.log = []
            f2, us, vs = super().step(f, u, v, cu, cv, dt)
            if mode == "seq":
                return f2, us, vs
            m2 = self.g.face_mass(f2)
            out = []
            for q, base in ((0, us), (1, vs)):
                m0 = self.log[0][3][q]; m1 = self.log[1][3][q]
                trio = np.stack([m0, m1, m2[q]])
                th = trio.min(0) / trio.max(0) if mode == "c1" else np.ones_like(m0)
                corr = np.zeros_like(base); ximax = 0.0
                for ax, fu_, fv_, _ in self.log:
                    Fm, xi = (fu_, fv_)[q]
                    te = np.minimum(th, R(th, -1, ax))
                    G = Fm * te * xi
                    corr -= G - R(G, 1, ax)
                    ximax = max(ximax, np.abs(xi).max())
                new = base + corr / m2[q]
                d = np.abs(new - base).max()
                self.stats["d"] = max(self.stats["d"], d)
                self.stats["thmin"] = min(self.stats["thmin"], th.min())
                out.append((new, ximax, d))
            xm = max(o[1] for o in out); d = max(o[2] for o in out)
            if xm > 0:
                self.stats["coef"] = max(self.stats["coef"], d / xm)
            return f2, out[0][0], out[1][0]
    return T(g)
