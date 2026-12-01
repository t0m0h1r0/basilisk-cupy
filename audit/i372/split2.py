"""Audit (#372): the V-1 box errors (E-6) split by the source of the truncation error, for both discretisations.

current : a direct-solve replica of cases.r0t_s1 + CenteredNS._coupled_step at convergence (single phase, walls):
          (I - tau nu L) u + tau C Z G p = rhs + tau C Z f,
          D Z [ I (u - tau C Z (f - G p)) + tau f - tau G p ] = 0,
          L: 5-point with mirrored ghosts, I: two-cell mean, C: two-face mean, Z: wall faces set to 0.
prototype: prototypes.mac_v1.mac (the design's own code).

A truncation component s_k (the exact solution substituted into one operator) is removed by adding -s_k to the
momentum right-hand side at every stage.  Run:  python -I split.py REPO validate|current|proto ...
"""
import sys, json, math
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

sys.path.insert(0, sys.argv[1])
from cases import r0_box_exact as B                      # noqa: E402
from prototypes.mac_v1 import mac as M                   # noqa: E402

GAMMA = 1 - 1 / math.sqrt(2)
G4, W4 = np.polynomial.legendre.leggauss(4)
G4, W4 = 0.5 * (G4 + 1), 0.5 * W4


def parts(x, y, t):
    """exact (adv = -(u.grad)u, lap u) for E-6, both components."""
    A, _ = B._A(t)
    pi = math.pi
    s2, S2 = np.sin(pi * x) ** 2, np.sin(pi * y) ** 2
    sx2, sy2, cx2, cy2 = np.sin(2 * pi * x), np.sin(2 * pi * y), np.cos(2 * pi * x), np.cos(2 * pi * y)
    u, v = pi * A * s2 * sy2, -pi * A * sx2 * S2
    ux, uy = pi ** 2 * A * sx2 * sy2, 2 * pi ** 2 * A * s2 * cy2
    vx, vy = -2 * pi ** 2 * A * cx2 * S2, -pi ** 2 * A * sx2 * sy2
    lu = 2 * pi ** 3 * A * sy2 * (1 - 4 * s2)
    lv = 2 * pi ** 3 * A * sx2 * (4 * S2 - 1)
    return (-(u * ux + v * uy), -(u * vx + v * vy)), (lu, lv)


# ---------------------------------------------------------------- current (cell centred)
class Cur:
    def __init__(self, n, nu):
        self.n, self.nu, h = n, nu, 1.0 / n
        self.h = h
        I = sp.identity(n, format="csr")
        d2 = sp.diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]).tolil()
        d2[0, 0] -= 1; d2[n - 1, n - 1] -= 1
        d2 = d2.tocsr() / h ** 2
        L1 = sp.kron(d2, I) + sp.kron(I, d2)                       # index [i, j] -> i*n + j
        interp = sp.lil_matrix((n + 1, n)); grad = sp.lil_matrix((n + 1, n))
        for i in range(1, n):
            interp[i, i - 1] = interp[i, i] = 0.5
            grad[i, i - 1], grad[i, i] = -1 / h, 1 / h
        c1 = sp.diags([0.5 * np.ones(n), 0.5 * np.ones(n)], [0, 1], shape=(n, n + 1))
        d1 = sp.diags([-np.ones(n) / h, np.ones(n) / h], [0, 1], shape=(n, n + 1))
        z = np.ones(n + 1); z[0] = z[-1] = 0
        Z = sp.diags(z)
        self.Ix, self.Iy = sp.kron(interp, I).tocsr(), sp.kron(I, interp).tocsr()
        self.Gx, self.Gy = sp.kron(grad, I).tocsr(), sp.kron(I, grad).tocsr()
        self.Cx, self.Cy = sp.kron(c1, I).tocsr(), sp.kron(I, c1).tocsr()
        self.Dx, self.Dy = sp.kron(d1, I).tocsr(), sp.kron(I, d1).tocsr()
        self.Zx, self.Zy = sp.kron(Z, I).tocsr(), sp.kron(I, Z).tocsr()
        d2x = sp.kron(d2, I); d2y = sp.kron(I, d2)
        d1c = sp.diags([-0.5 * np.ones(n - 1), 0.5 * np.ones(n - 1)], [-1, 1]).tolil()
        d1c[0, 0] += 0.5; d1c[n - 1, n - 1] -= 0.5                # odd ghosts (Dirichlet 0), central difference
        d1c = d1c.tocsr() / h
        Kxy = sp.kron(d1c, d1c)
        # Basilisk viscosity(): d_x(2 mu d_x u) + d_y(mu (d_y u + d_x v)), constant mu -> blocks of L
        self.L = sp.bmat([[2 * d2x + d2y, Kxy], [Kxy, d2x + 2 * d2y]]).tocsr()
        self.cache = {}
        x = np.arange(n + 1) * h; c = (np.arange(n) + 0.5) * h
        self.Xx, self.Yx = np.meshgrid(x, c, indexing="ij")
        self.Xy, self.Yy = np.meshgrid(c, x, indexing="ij")

    def lu(self, tau):
        if tau not in self.cache:
            n = self.n; N = n * n
            A = sp.identity(2 * N) - tau * self.nu * self.L
            Kx = self.Zx @ self.Gx; Ky = self.Zy @ self.Gy        # Z G
            top = sp.hstack([A, sp.vstack([tau * self.Cx @ Kx, tau * self.Cy @ Ky])])
            Eu = self.Dx @ self.Zx @ self.Ix
            Ev = self.Dy @ self.Zy @ self.Iy
            Ep = (self.Dx @ (self.Zx @ self.Ix @ self.Cx @ Kx - Kx) + self.Dy @ (self.Zy @ self.Iy @ self.Cy @ Ky - Ky)) * tau
            bot = sp.hstack([Eu, Ev, Ep]).tolil()
            bot[0, :] = 0; bot[0, 2 * N] = 1.0                    # pressure level
            mat = sp.vstack([top, bot]).tocsc()
            self.cache[tau] = splu(mat)
        return self.cache[tau]

    def face_exact(self, t):
        x = np.arange(self.n + 1) * self.h
        P = np.sin(math.pi * x[:, None]) ** 2 * np.sin(math.pi * x[None, :]) ** 2 * B._A(t)[0]
        return (P[:, 1:] - P[:, :-1]) / self.h, -(P[1:] - P[:-1]) / self.h

    def wall_mask(self):
        m = np.zeros((self.n, self.n), bool)
        m[0] = m[-1] = m[:, 0] = m[:, -1] = True
        return m

    def stage(self, ru, rv, tau, fx, fy, cons_t=None):
        """cons_t: the constraint's truncation removed (the exact cell state satisfies it with p = 0) and the face
        velocity handed on is the exact one."""
        n = self.n; N = n * n
        zfx, zfy = self.Zx @ fx.ravel(), self.Zy @ fy.ravel()
        cu, cv = self.Cx @ zfx, self.Cy @ zfy
        rp = -tau * (self.Dx @ (self.Zx @ (fx.ravel()) - self.Zx @ self.Ix @ cu)
                     + self.Dy @ (self.Zy @ (fy.ravel()) - self.Zy @ self.Iy @ cv))
        if cons_t is not None:
            R = self.cellavg(lambda X, Y: B.velocity(X, Y, cons_t))
            rp = self.Dx @ (self.Zx @ (self.Ix @ R[0].ravel())) + self.Dy @ (self.Zy @ (self.Iy @ R[1].ravel()))
        rp[0] = 0
        sol = self.lu(tau).solve(np.concatenate([ru.ravel() + tau * cu, rv.ravel() + tau * cv, rp]))
        u, v, p = sol[:N], sol[N:2 * N], sol[2 * N:]
        gx = self.Zx @ (fx.ravel() - self.Gx @ p); gy = self.Zy @ (fy.ravel() - self.Gy @ p)
        ufx = self.Zx @ (self.Ix @ (u - tau * (self.Cx @ gx)) + tau * fx.ravel()) - tau * (self.Zx @ self.Gx @ p)
        ufy = self.Zy @ (self.Iy @ (v - tau * (self.Cy @ gy)) + tau * fy.ravel()) - tau * (self.Zy @ self.Gy @ p)
        ufx, ufy = ufx.reshape(n + 1, n), ufy.reshape(n, n + 1)
        if cons_t is not None:
            ufx, ufy = self.face_exact(cons_t)
        return u.reshape(n, n), v.reshape(n, n), ufx, ufy

    def start(self, u, v):
        """CenteredNS.start with project_start False: the interpolated cell velocity, wall faces 0."""
        n = self.n
        return ((self.Zx @ self.Ix @ u.ravel()).reshape(n + 1, n), (self.Zy @ self.Iy @ v.ravel()).reshape(n, n + 1))

    def adv(self, vel, uf, base):
        h = self.h
        out = []
        divm = (uf[0][1:] - uf[0][:-1] + uf[1][:, 1:] - uf[1][:, :-1]) / h
        for c in range(2):
            q = vel[c]
            flux = []
            for ax in range(2):
                a = np.moveaxis(q, ax, 0)
                g = np.concatenate([-a[1::-1], a, -a[:-3:-1]], 0)  # 2 odd ghosts each side
                n = self.n
                uLL, uL, uR, uRR = g[0:n + 1], g[1:n + 2], g[2:n + 3], g[3:n + 4]
                F = np.moveaxis(uf[ax], ax, 0)
                fv = np.where(F > 0, uL + 0.25 * (uR - uLL), uR - 0.25 * (uRR - uL))
                flux.append(np.moveaxis(F * fv, 0, ax))
            d = (flux[0][1:] - flux[0][:-1] + flux[1][:, 1:] - flux[1][:, :-1]) / h
            out.append(-(d - base[c] * divm))
        return out

    def cellavg(self, fun):
        h = self.h; c = np.arange(self.n) * h
        out = 0
        for a, wa in zip(G4, W4):
            for b, wb in zip(G4, W4):
                X, Y = np.meshgrid(c + a * h, c + b * h, indexing="ij")
                out = out + wa * wb * np.asarray(fun(X, Y))
        return out

    def force_faces(self, t):
        return B.force(self.Xx, self.Yx, t, self.nu)[0], B.force(self.Xy, self.Yy, t, self.nu)[1]

    def sources(self, t, which):
        """sum of the named truncation components at time t (cell fields su, sv)."""
        n, h = self.n, self.h
        Ru = self.cellavg(lambda X, Y: B.velocity(X, Y, t))
        su, sv = np.zeros((n, n)), np.zeros((n, n))
        if "viscw" in which or "visci" in which:
            lap = self.cellavg(lambda X, Y: parts(X, Y, t)[1])
            Lw = self.L @ np.concatenate([Ru[0].ravel(), Ru[1].ravel()])
            m = self.wall_mask() if "viscw" in which else ~self.wall_mask()
            su += np.where(m, self.nu * (Lw[:n * n].reshape(n, n) - lap[0]), 0.0)
            sv += np.where(m, self.nu * (Lw[n * n:].reshape(n, n) - lap[1]), 0.0)
        if "visc" in which:
            lap = self.cellavg(lambda X, Y: parts(X, Y, t)[1])
            Lw = self.L @ np.concatenate([Ru[0].ravel(), Ru[1].ravel()])
            su += self.nu * (Lw[:n * n].reshape(n, n) - lap[0])
            sv += self.nu * (Lw[n * n:].reshape(n, n) - lap[1])
        if "adv" in which:
            x = np.arange(n + 1) * h
            P = np.sin(math.pi * x[:, None]) ** 2 * np.sin(math.pi * x[None, :]) ** 2 * B._A(t)[0]
            uf = ((P[:, 1:] - P[:, :-1]) / h, -(P[1:] - P[:-1]) / h)
            a = self.adv([Ru[0], Ru[1]], uf, [Ru[0], Ru[1]])
            ex = self.cellavg(lambda X, Y: parts(X, Y, t)[0])
            su += a[0] - ex[0]; sv += a[1] - ex[1]
        if "force" in which or "wallf" in which:
            fx, fy = self.force_faces(t)
            full = (self.Cx @ fx.ravel(), self.Cy @ fy.ravel())
            if "force" in which:                      # two-face mean of point values vs the cell average
                Rf = self.cellavg(lambda X, Y: B.force(X, Y, t, self.nu))
                su += full[0].reshape(n, n) - Rf[0]; sv += full[1].reshape(n, n) - Rf[1]
            if "wallf" in which:                      # the wall faces' net acceleration set to zero
                su += (self.Cx @ (self.Zx @ fx.ravel()) - full[0]).reshape(n, n)
                sv += (self.Cy @ (self.Zy @ fy.ravel()) - full[1]).reshape(n, n)
        return su, sv


def run_current(n, nu, dt, times, remove=()):
    c = Cur(n, nu)
    u = c.cellavg(lambda X, Y: B.velocity(X, Y, 0.0))
    u, v = u[0], u[1]
    cons = "cons" in remove
    uf = c.face_exact(0.0) if cons else c.start(u, v)
    remove = tuple(r for r in remove if r != "cons")
    tc = (lambda s: s) if cons else (lambda s: None)
    out, step, t = {}, 0, 0.0
    src = (lambda s: c.sources(s, remove)) if remove else (lambda s: (0.0, 0.0))
    for te in times:
        while step < round(te / dt):
            t = step * dt
            Ac = c.adv([u, v], uf, [u, v])
            s = src(t + 0.5 * dt)
            Uh = c.stage(u + 0.5 * dt * (Ac[0] - s[0]), v + 0.5 * dt * (Ac[1] - s[1]), 0.5 * dt, *c.force_faces(t + 0.5 * dt), cons_t=tc(t + 0.5 * dt))
            a = c.adv([Uh[0], Uh[1]], (Uh[2], Uh[3]), [u, v])
            g = GAMMA * dt
            s1, s2 = src(t + g), src(t + dt)
            U1 = c.stage(u + g * (a[0] - s1[0]), v + g * (a[1] - s1[1]), g, *c.force_faces(t + g), cons_t=tc(t + g))
            k = ((U1[0] - u) / g, (U1[1] - v) / g)
            U2 = c.stage(u + (1 - GAMMA) * dt * k[0] + g * (a[0] - s2[0]), v + (1 - GAMMA) * dt * k[1] + g * (a[1] - s2[1]),
                         g, *c.force_faces(t + dt), cons_t=tc(t + dt))
            u, v, uf = U2[0], U2[1], (U2[2], U2[3])
            step += 1
        ex = c.cellavg(lambda X, Y: B.velocity(X, Y, te))
        out[te] = (u - ex[0], v - ex[1])
    return out


# ---------------------------------------------------------------- prototype (MAC)
class Pro:
    def __init__(self, n, nu):
        self.n, self.nu, self.h = n, nu, 1.0 / n
        self.g = M.Grid(n, False)
        h = self.h
        (self.Xu, self.Yu), (self.Xv, self.Yv) = self.g.face_positions()
        x = np.arange(n + 1) * h
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")

    def exact(self, t):
        P = np.sin(math.pi * self.X) ** 2 * np.sin(math.pi * self.Y) ** 2 * B._A(t)[0]
        u = (P[:, 1:] - P[:, :-1]) / self.h; v = -(P[1:] - P[:-1]) / self.h
        u[0] = u[-1] = 0; v[:, 0] = v[:, -1] = 0
        return u, v

    def faceavg(self, fun):
        """average along each face (u faces: along y; v faces: along x)."""
        h = self.h
        u = sum(w * np.asarray(fun(self.Xu, self.Yu + (a - 0.5) * h))[0] for a, w in zip(G4, W4))
        v = sum(w * np.asarray(fun(self.Xv + (a - 0.5) * h, self.Yv))[1] for a, w in zip(G4, W4))
        return u, v

    def force(self, t):
        fu = B.force(self.Xu, self.Yu, t, self.nu)[0]; fv = B.force(self.Xv, self.Yv, t, self.nu)[1]
        fu[0] = fu[-1] = 0; fv[:, 0] = fv[:, -1] = 0
        return fu, fv

    def sources(self, t, which):
        g = self.g
        ex = self.exact(t)
        su, sv = g.zeros()
        if "viscw" in which or "visci" in which:
            l = g.lap(*ex); la = self.faceavg(lambda X, Y: parts(X, Y, t)[1])
            mu = np.zeros_like(su, bool); mv = np.zeros_like(sv, bool)
            mu[:, 0] = mu[:, -1] = True; mu[1] = mu[-2] = True
            mv[0] = mv[-1] = True; mv[:, 1] = mv[:, -2] = True
            if "visci" in which:
                mu, mv = ~mu, ~mv
            su += np.where(mu, self.nu * (l[0] - la[0]), 0.0); sv += np.where(mv, self.nu * (l[1] - la[1]), 0.0)
        if "visc" in which:
            l = g.lap(*ex); la = self.faceavg(lambda X, Y: parts(X, Y, t)[1])
            su += self.nu * (l[0] - la[0]); sv += self.nu * (l[1] - la[1])
        if "adv" in which:
            a = g.advect(*ex); ae = self.faceavg(lambda X, Y: parts(X, Y, t)[0])
            su += a[0] - ae[0]; sv += a[1] - ae[1]
        if "force" in which:
            f = self.force(t); fa = self.faceavg(lambda X, Y: B.force(X, Y, t, self.nu))
            su += f[0] - fa[0]; sv += f[1] - fa[1]
        su[0] = su[-1] = 0; sv[:, 0] = sv[:, -1] = 0
        return su, sv


def run_proto(n, nu, dt, times, remove=()):
    p = Pro(n, nu)

    def force(t):
        f = p.force(t)
        if remove:
            s = p.sources(t, remove)
            f = (f[0] - s[0], f[1] - s[1])
        return f
    I = M.Integrator(p.g, nu, force, scheme="sdirk2", advect=True, tol=1e-11)
    u, v = p.exact(0.0)
    out, step = {}, 0
    for te in times:
        while step < round(te / dt):
            u, v = I.step(u, v, step * dt, dt)
            step += 1
        ex = p.exact(te)
        out[te] = (u - ex[0], v - ex[1])
    return out


# ---------------------------------------------------------------- norms
def interior_max(err, method, n):
    h = 1.0 / n
    xc, xf = (np.arange(n) + 0.5) * h, np.arange(n + 1) * h
    d = lambda a, b: (lambda X, Y: np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y)))(*np.meshgrid(a, b, indexing="ij"))
    du = d(xf, xc) if method == "proto" else d(xc, xc)
    dv = d(xc, xf) if method == "proto" else d(xc, xc)
    return float(max(np.abs(err[0][du >= 0.125 - 1e-12]).max(), np.abs(err[1][dv >= 0.125 - 1e-12]).max()))


if __name__ == "__main__":
    mode = sys.argv[2]
    if mode == "validate":
        o = run_current(64, 0.18, 1 / 1024, (0.5, 1.0))
        for t, e in o.items():
            print("t=%g whole-domain max hypot %.10g L2 %.10g" % (t, np.hypot(*e).max(), np.sqrt((np.hypot(*e) ** 2).mean())))
    else:
        run = run_current if mode == "current" else run_proto
        comps = ["visc", "adv", "force"] + (["wallf"] if mode == "current" else [])
        n, nu, dt = int(sys.argv[3]), float(sys.argv[4]), 1 / float(sys.argv[5])
        sets = [("none", ())] + [("-" + c, (c,)) for c in comps] + [("-all", tuple(comps))]
        if len(sys.argv) > 6:
            sets = [("none", ())] + [("-" + c, tuple(c.split("+"))) for c in sys.argv[6].split(",")]
        base = {}
        for name, rm in sets:
            o = run(n, nu, dt, (0.5, 1.0), rm)
            for t, e in o.items():
                rec = {"method": mode, "n": n, "nu": nu, "t": t, "dt": dt, "removed": name,
                       "interior_max": interior_max(e, mode, n),
                       "interior_L2": None}
                if name == "none":
                    base[t] = e
                else:                      # the removed component's own error field (none - this)
                    d = (base[t][0] - e[0], base[t][1] - e[1])
                    rec["component_interior_max"] = interior_max(d, mode, n)
                    # projection of the component's field on the total error (signed share, interior)
                    rec["share"] = float((d[0] * base[t][0]).sum() + (d[1] * base[t][1]).sum()) / float((base[t][0] ** 2).sum() + (base[t][1] ** 2).sum())
                print(json.dumps(rec), flush=True)
