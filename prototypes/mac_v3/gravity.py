"""#319 V-3 (design/319 4.4, 17.2): gravity in the jump form on Grid3,

    F_f = -[(rho Phi)_R - (rho Phi)_L] / h + Phi_Gamma,f (rho_R - rho_L) / h      (per unit volume; Phi = -G . x)

with Phi_Gamma, the potential on the interface, in three ways:
  "exact"  (G-厳) a given constant (a planar interface perpendicular to G: Phi_Gamma = -G . x_Gamma everywhere)
  "hf"     (G-高) the library's height-function position (basilisk_cupy.interface.heights.position), as the
           library's reduced gravity: the cells' values averaged on a face where both have one, else the one that has
  "hfx"    (G-固) the same with the height function's axis fixed to x (design/178's P0x / P2x intervention: the tie
           switch between the axes stopped; a control, not a fix)
Phi_Gamma enters only where rho differs across the face. A periodic axis must have no gravity component.

Also: exact fractions of a half plane (the cells cut by n . x < d exactly: the library's line_area), the hydrostatic
residual acceleration at t = 0 (design/319 4.4 (B2): the projected acceleration's max over g).
"""

from __future__ import annotations

import numpy as np

from basilisk_cupy.interface.geometry import line_area


def cell_centres(n):
    xc = (np.arange(n) + 0.5) / n
    return np.meshgrid(xc, xc, indexing="ij")


def half_plane_fraction(n, nvec, d):
    """The exact fraction of every cell of the unit box in n . x < d (n need not be normalised)."""
    h = 1.0 / n
    X, Y = cell_centres(n)
    nx, ny = float(nvec[0]), float(nvec[1])
    s = abs(nx) + abs(ny)
    nx, ny = nx / s, ny / s
    alpha = (d / s - nx * X - ny * Y) / h                    # n . xi = alpha in the cell's unit coordinates
    return np.asarray(line_area(np.full_like(X, nx), np.full_like(X, ny), alpha), float)


def _lib(g):
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.boundary import BoundaryConditions, Neumann, Periodic

    grid = CartesianGrid((g.n, g.n))
    bc = BoundaryConditions()
    for ax, per in ((0, g.px), (1, g.py)):
        for side in (0, 1):
            bc.set((ax, side), Periodic() if per else Neumann(0.0))
    return grid, bc


def interface_potential(g, f, G, mode):
    """-G . x_Gamma in the interfacial cells, NaN elsewhere ("hf" / "hfx")."""
    from basilisk_cupy.backend import to_numpy
    import importlib
    H = importlib.import_module("basilisk_cupy.interface.heights")

    grid, bc = _lib(g)
    c = np.clip(f, 0.0, 1.0)
    if mode == "hf":
        pos = to_numpy(H.position(c, bc, grid, G=tuple(G), Z=(0.0, 0.0)))
    else:                                                     # "hfx": the library's position with the axis fixed
        pos = _position_fixed_x(c, bc, grid, G)
    pos = np.asarray(pos, float)
    return np.where(pos == H.NODATA, np.nan, -pos)


def _position_fixed_x(c, bc, grid, G):
    """basilisk_cupy.interface.heights.position with ``first_x`` always true (design/178's P0x / P2x)."""
    import importlib
    H = importlib.import_module("basilisk_cupy.interface.heights")
    from basilisk_cupy.interface.geometry import line_alpha

    xp = np
    hs = H.heights(c, bc)
    cp1 = H.pad_bc(c, bc, 1)
    x, y = (np.asarray(a) for a in grid.meshgrid())
    delta = float(grid.h[0])
    pos = []
    for axis in range(2):
        hh = np.asarray(H.height(hs[axis], xp))
        o = [x, y]
        o[axis] = o[axis] + hh * delta
        p = o[0] * G[0] + o[1] * G[1]
        pos.append(np.where(np.abs(hh) > 1.0, H.NODATA, p))
    hp = np.where(pos[0] == H.NODATA, pos[1], pos[0])
    mx, my = H.mycs(cp1) if hasattr(H, "mycs") else _mycs(cp1)
    alpha = line_alpha(c, mx, my)
    cx, cy = H.line_length_center(mx, my, alpha)
    cent = (x + delta * cx) * G[0] + (y + delta * cy) * G[1]
    hp = np.where(hp == H.NODATA, cent, hp)
    return np.where(H.interfacial(cp1), hp, H.NODATA)


def _mycs(cp):
    from basilisk_cupy.interface.fractions import mycs
    return mycs(cp)


def _face_value(pl, pr):
    okl, okr = np.isfinite(pl), np.isfinite(pr)
    return np.where(okl & okr, 0.5 * (pl + pr), np.where(okr, pr, np.where(okl, pl, 0.0)))


def phi_bar(p_new, p_old):
    """design/240 3.2: the cells of f^{n+1}'s interface; the mean where both times define the potential, the new value
    where only the new one does, undefined (NaN) elsewhere (an old-only value is not used)."""
    if p_old is None:
        return p_new
    both = np.isfinite(p_new) & np.isfinite(p_old)
    return np.where(both, 0.5 * (p_new + p_old), np.where(np.isfinite(p_new), p_new, np.nan))


def gravity_force(g, f, G, mode="exact", phi_gamma=None, f_old=None):
    """(Fu, Fv) per unit volume on the faces of Grid3 (the jump form). f_old (#445): the corrections' force,
    -grad(rho(f) Phi) + phi_bar(Phi_Gamma(f), Phi_Gamma(f_old)) grad rho(f) (design/240 3.2)."""
    if (g.px and G[0]) or (g.py and G[1]):
        raise ValueError("a periodic axis must have no gravity component")
    X, Y = cell_centres(g.n)
    Phi = -(G[0] * X + G[1] * Y)
    rho = g.rho1 * f + g.rho2 * (1.0 - f)
    rp = rho * Phi
    if mode == "exact":
        pg = np.full_like(f, float(phi_gamma))
    else:
        pg = interface_potential(g, f, G, mode)
        if f_old is not None:
            pg = phi_bar(pg, interface_potential(g, f_old, G, mode))
    h = g.h
    out = []
    for ax, per in ((0, g.px), (1, g.py)):
        a, r, p = (rp, rho, pg) if ax == 0 else (rp.T, rho.T, pg.T)
        if per:
            F = np.zeros_like(a)
        else:
            F = np.zeros((a.shape[0] + 1,) + a.shape[1:])
            dr = r[1:] - r[:-1]
            phif = _face_value(p[:-1], p[1:]) if mode != "exact" else p[1:]
            F[1:-1] = -(a[1:] - a[:-1]) / h + np.where(dr != 0.0, phif * dr, 0.0) / h
        out.append(F if ax == 0 else F.T)
    return out[0], out[1]


def residual_acceleration(g, f, Fu, Fv, tol=1e-13):
    """design/319 4.4 (B2): the acceleration V F / m_F projected in diag(m_F); its max."""
    mu_, mv = g.face_mass(f)
    au, av = g.V * Fu / mu_, g.V * Fv / mv
    au, av = g.zero_walls(au, av)
    pu, pv, _ = g.project(au, av, f, tol)
    return float(max(np.abs(pu).max(), np.abs(pv).max()))
