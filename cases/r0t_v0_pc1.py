"""#240 V0-1b (design/240 section 10.1, PC-1; the library is unchanged): the coupled step's outer iteration with the
pressure increment of every projection preconditioned,

    p_{k+1} = p_k + F phi,   phi = p_proj - p_k,   F = (1 - tau mu (L - L_w))^{-1} (1 - tau mu L),

L = D alpha G (the projection's Poisson operator), L_w = D I C alpha G (the wide Laplacian the cell gradient makes
through the face interpolation), tau = dt, mu the cell viscosity (the faces' average). The face velocity stays as
projected; g is made again from the new pressure (``centered_gradient``, as ``_anderson`` does); Anderson then acts
on the preconditioned map. The inner solve is BiCGStab (matrix-free, the library's operators) to a relative
tolerance ``inner_rtol``; its iterations are recorded in ``rec["pc1_inner"]``.

    with pc1(ns, rec, inner_rtol=1e-6): ns.step() ...
"""

from __future__ import annotations

import contextlib

import numpy as np


def _operators(ns):
    from basilisk_cupy import CellField, FaceField

    grid, ops = ns.grid, ns.ops
    per = tuple(ax for ax in range(grid.ndim) if ax in ns.periodic)

    def face_grad(phi):
        q = CellField(grid, bc=ns.p.bc)
        q.interior = phi
        q.fill_ghosts()
        out = []
        for ax in range(grid.ndim):
            gf = ns.alpha[ax] * ops.grad_f(q, ax)
            if not ns.p.bc.is_periodic(ax):           # the wall faces' gradient is zero (centered_gradient)
                gf = gf.copy()
                idx = [slice(None)] * grid.ndim
                idx[ax] = 0
                gf[tuple(idx)] = 0.0
                idx[ax] = -1
                gf[tuple(idx)] = 0.0
            out.append(gf)
        return out

    def L(phi):
        return ops.div_f(FaceField(grid, face_grad(phi), "gp"), periodic=per)

    def Lw(phi):
        gf = face_grad(phi)
        g = ns.g.copy()
        for ax in range(grid.ndim):
            g[ax].interior = ops.face_to_cell(gf[ax], ax, periodic=ns.p.bc.is_periodic(ax))
        g.fill_ghosts()
        uf = FaceField(grid, [ops.interp_f(g[ax], ax) for ax in range(grid.ndim)], "ig")
        ns._apply_uf_bc(uf)                           # the wall faces' normal value fixed, as for the velocity
        return ops.div_f(uf, periodic=per)

    mu_c = None
    if ns.mu is not None:
        mu_c = sum(ops.face_to_cell(ns.mu[ax], ax, periodic=ns.p.bc.is_periodic(ax))
                   for ax in range(grid.ndim)) / grid.ndim
    return L, Lw, mu_c


def bicgstab(A, b, x0, rtol, maxiter=1000):
    from basilisk_cupy.backend import array_module

    xp = array_module(b)
    x = x0.copy()
    r = b - A(x)
    nb = float(xp.linalg.norm(b)) or 1.0
    if float(xp.linalg.norm(r)) <= rtol * nb:
        return x, 0
    rh = r.copy()
    rho = alpha = omega = 1.0
    v = p = xp.zeros_like(b)
    for k in range(1, maxiter + 1):
        rho1 = float(xp.vdot(rh, r))
        if rho1 == 0.0:
            return x, k
        beta = (rho1 / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        v = A(p)
        alpha = rho1 / float(xp.vdot(rh, v))
        s = r - alpha * v
        if float(xp.linalg.norm(s)) <= rtol * nb:
            return x + alpha * p, k
        t = A(s)
        omega = float(xp.vdot(t, s)) / float(xp.vdot(t, t))
        x = x + alpha * p + omega * s
        r = s - omega * t
        rho = rho1
        if float(xp.linalg.norm(r)) <= rtol * nb:
            return x, k
    return x, maxiter


@contextlib.contextmanager
def pc1(ns, rec, inner_rtol=1e-6):
    from basilisk_cupy.time import basilisk_centered as bcm

    orig = bcm.project

    def project(uf, p, alpha=None, dt=1.0, **kw):
        if p is not ns.p:
            return orig(uf, p, alpha, dt, **kw)
        before = p.interior.copy()
        st = orig(uf, p, alpha, dt, **kw)
        phi = p.interior - before
        L, Lw, mu_c = _operators(ns)
        if mu_c is None:
            return st
        tau = dt
        A = lambda y: y - tau * mu_c * (L(y) - Lw(y))       # noqa: E731
        rhs = phi - tau * mu_c * L(phi)
        psi, its = bicgstab(A, rhs, phi, inner_rtol)
        rec.setdefault("pc1_inner", []).append(its)
        p.interior = before + psi
        p.fill_ghosts()
        return st

    bcm.project = project
    try:
        yield
    finally:
        bcm.project = orig
