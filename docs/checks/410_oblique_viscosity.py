"""#410 (C's audit): viscous stress form at an interface oblique to the MAC grid -- an independent small model.

Steady Stokes, periodic unit box, interface planes z = n.x - delta h = 1/4, 3/4 (mod 1), n integer; phase 1 (mu = 1)
for z mod 1 in [1/4, 3/4), phase 2 (mu = mu2). MAC: u[i,j] at (ih, (j+1/2)h), v[i,j] at ((i+1/2)h, jh), p at cells,
shear strain at nodes (ih, jh). Interface fractions are exact (polygon clipping).

Two manufactured flows, z = n.x - delta h, w = n_perp.x, n_perp = (n_y, -n_x):
  T : u = n_perp/|n| U(z), mu U' = sin(2 pi z), p = 0         (only the interface-frame shear is non-zero)
  N : psi = cos(2 pi z) sin(2 pi w), (u, v) = (psi_y, -psi_x)  (smooth velocity; the interface-frame shear vanishes on
      the interfaces, the normal strain does not), p = 2 mu D_nn (jumps; the normal traction is continuous)

Viscosity forms:
  S1  cell arithmetic,  node harmonic     (V-2's main form)
  S2  cell harmonic,    node harmonic
  S3  cell harmonic,    node arithmetic
  S4  per quarter cell the tensor R^T diag(mu_a(cell), mu_h(node)) R in (E, F) = ((Dxx - Dyy)/2, Dxy), with the exact
      interface normal (symmetric positive definite by construction; S1 for n = (0, 1))

  S2s as S2 but with the fraction on the segment through the cell centre (--per-offset only)

    python docs/checks/410_oblique_viscosity.py                 # docs/figures/c410_oblique.txt  (about 7 min, 1 thread)
    python docs/checks/410_oblique_viscosity.py --per-offset    # docs/figures/c410_oblique_offsets.txt
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

TWOPI = 2.0 * math.pi


def phase1(z):
    f = z - np.floor(z)
    return (f >= 0.25) & (f < 0.75)


def box_fraction(xc, yc, h, nx, ny, shift):
    """Area fraction of phase 1 in the h x h boxes centred at (xc, yc) (at most one interface crosses a box)."""
    out = np.zeros(xc.size)
    for k, (x, y) in enumerate(zip(xc.ravel(), yc.ravel())):
        pts = [(x - h / 2, y - h / 2), (x + h / 2, y - h / 2), (x + h / 2, y + h / 2), (x - h / 2, y + h / 2)]
        zc = nx * x + ny * y - shift
        zi = round((zc - 0.25) * 2.0) / 2.0 + 0.25                  # the nearest interface
        s = 1.0 if phase1(np.array(zi + 1e-9)) else -1.0            # phase 1 where s (z - zi) > 0
        g = [s * (nx * a + ny * b - shift - zi) for a, b in pts]
        if min(g) >= -1e-14:
            out[k] = 1.0
        elif max(g) <= 1e-14:
            out[k] = 0.0
        else:
            poly = []
            for q in range(4):
                p, r, gp, gr = pts[q], pts[(q + 1) % 4], g[q], g[(q + 1) % 4]
                if gp > 0:
                    poly.append(p)
                if (gp > 0) != (gr > 0):
                    t = gp / (gp - gr)
                    poly.append((p[0] + t * (r[0] - p[0]), p[1] + t * (r[1] - p[1])))
            a = sum(poly[q][0] * poly[(q + 1) % len(poly)][1] - poly[(q + 1) % len(poly)][0] * poly[q][1]
                    for q in range(len(poly)))
            out[k] = abs(a) / (2 * h * h)
    return out.reshape(xc.shape)


def segment(x0, y0, x1, y1, nx, ny, shift, m=4000):
    """Fraction of the segment in phase 1 (midpoint sampling; error <= 1/m)."""
    out = np.empty(x0.shape)
    t = (np.arange(m) + 0.5) / m
    for k in np.ndindex(x0.shape):
        out[k] = phase1(nx * (x0[k] + t * (x1[k] - x0[k])) + ny * (y0[k] + t * (y1[k] - y0[k])) - shift).mean()
    return out


def exact(flow, n, mu2, x, y, shift):
    """(u, v, fx, fy, p) at the points; f = -div(2 mu D) + grad p (no singular part: the traction is continuous)."""
    nx, ny = n
    nn = math.hypot(nx, ny)
    z = nx * x + ny * y - shift
    w = ny * x - nx * y
    one = phase1(z)
    mu = np.where(one, 1.0, mu2)
    if flow == "T":
        c = (1.0 / mu2 - 1.0) / (2.0 * math.pi * math.pi)
        zf = z - np.floor(z)
        const = c + np.where(one, -0.5 * c * 0, 0)                  # U continuous: cos(2 pi z) = 0 on the interfaces
        U = -np.cos(TWOPI * z) / (TWOPI * mu) + const
        tx, ty = ny / nn, -nx / nn
        dtau = TWOPI * np.cos(TWOPI * z)
        return tx * U, ty * U, -nn * nn * dtau * tx, -nn * nn * dtau * ty, 0.0 * z
    # N: psi = cos(2 pi z) sin(2 pi w)
    cz, sz = np.cos(TWOPI * z), np.sin(TWOPI * z)
    cw, sw = np.cos(TWOPI * w), np.sin(TWOPI * w)
    psi_z, psi_w = -TWOPI * sz * sw, TWOPI * cz * cw
    psi_x = nx * psi_z + ny * psi_w
    psi_y = ny * psi_z - nx * psi_w
    u, v = psi_y, -psi_x
    # laplacian psi = (|n|^2)(psi_zz + psi_ww) = -2 |n|^2 (2 pi)^2 psi   =>  lap u = k u
    k = -2.0 * nn * nn * TWOPI * TWOPI
    # D_nn = n.(grad u).n / |n|^2 with the flow's tangential variation: = d_w d_z psi * (cross factor)
    psi_zz, psi_ww, psi_zw = -TWOPI**2 * cz * sw, -TWOPI**2 * cz * sw, -TWOPI**2 * sz * cw
    pxx = nx * nx * psi_zz + 2 * nx * ny * psi_zw + ny * ny * psi_ww
    pyy = ny * ny * psi_zz - 2 * nx * ny * psi_zw + nx * nx * psi_ww
    pxy = nx * ny * psi_zz + (ny * ny - nx * nx) * psi_zw - nx * ny * psi_ww
    ux, uy, vx, vy = pxy, pyy, -pxx, -pxy
    dnn = (nx * nx * ux + nx * ny * (uy + vx) + ny * ny * vy) / (nn * nn)
    p = 2.0 * mu * dnn
    # grad D_nn (smooth): D_nn = a d_z d_w psi with a = |n|^2 (d/dn of u_n)
    a = dnn / np.where(np.abs(psi_zw) > 1e-9, psi_zw, 1.0)
    a = float(np.median(a[np.abs(psi_zw) > 1.0]))
    assert np.allclose(dnn, a * psi_zw, atol=1e-8 * abs(a) * TWOPI**2), "D_nn form"
    gz = a * (-TWOPI**3 * cz * cw)
    gw = a * (TWOPI**3 * sz * sw)
    px, py = 2.0 * mu * (nx * gz + ny * gw), 2.0 * mu * (ny * gz - nx * gw)
    fx = -mu * k * u + px
    fy = -mu * k * v + py
    return u, v, fx, fy, p


def solve(flow, n, N, delta, mu2, scheme):
    h = 1.0 / N
    shift = delta * h
    nx, ny = n
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    n2 = N * N
    idx = (I * N + J).ravel()

    def sh(di, dj):
        return (((I + di) % N) * N + (J + dj) % N).ravel()

    def mat(terms):
        r = np.concatenate([np.arange(n2)] * len(terms))
        return sp.csr_matrix((np.concatenate([np.full(n2, v) for _, v in terms]),
                              (r, np.concatenate([c for c, _ in terms]))), shape=(n2, 2 * n2))

    Dxx = mat([(sh(1, 0), 1 / h), (idx, -1 / h)])                       # at cells
    Dyy = mat([(n2 + sh(0, 1), 1 / h), (n2 + idx, -1 / h)])
    Gam = mat([(idx, 1 / h), (sh(0, -1), -1 / h), (n2 + idx, 1 / h), (n2 + sh(-1, 0), -1 / h)])     # at nodes
    thc = box_fraction((I + 0.5) * h, (J + 0.5) * h, h, nx, ny, shift).ravel()
    thn = box_fraction(I * h, J * h, h, nx, ny, shift).ravel()
    ari = lambda t: t + (1 - t) * mu2
    har = lambda t: 1.0 / (t + (1 - t) / mu2)
    D = Dxx + Dyy
    if scheme in ("S1", "S2", "S3", "S2s"):
        mc = ari(thc) if scheme == "S1" else har(thc)
        mn = ari(thn) if scheme == "S3" else har(thn)
        mcx = mcy = mc
        if scheme == "S2s":      # cell harmonic with the fraction on the segment through the centre (x for Dxx, y for Dyy)
            xc, yc = (I + 0.5) * h, (J + 0.5) * h
            mcx = har(segment(xc - h / 2, yc, xc + h / 2, yc, nx, ny, shift)).ravel()
            mcy = har(segment(xc, yc - h / 2, xc, yc + h / 2, nx, ny, shift)).ravel()
        K = (Dxx.T @ sp.diags(2 * mcx * h * h) @ Dxx + Dyy.T @ sp.diags(2 * mcy * h * h) @ Dyy
             + Gam.T @ sp.diags(mn * h * h) @ Gam)
    else:
        phi = math.atan2(ny, nx)
        c2, s2 = math.cos(2 * phi), math.sin(2 * phi)
        K = D.T @ sp.diags(ari(thc) * h * h) @ D                          # the trace part (zero on the solution)
        E = 0.5 * (Dxx - Dyy)
        F = 0.5 * Gam
        for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)):                 # the node (i + di, j + dj) of cell (i, j)
            P = sp.csr_matrix((np.ones(n2), (np.arange(n2), sh(di, dj))), shape=(n2, n2))
            Fq = P @ F
            ma, mh = ari(thc), har(P @ thn)
            Mee = ma * c2 * c2 + mh * s2 * s2
            Mff = ma * s2 * s2 + mh * c2 * c2
            Mef = (ma - mh) * c2 * s2
            w = 4.0 * h * h / 4.0
            K = (K + E.T @ sp.diags(w * Mee) @ E + Fq.T @ sp.diags(w * Mff) @ Fq
                 + E.T @ sp.diags(w * Mef) @ Fq + Fq.T @ sp.diags(w * Mef) @ E)
    xu, yu = I * h, (J + 0.5) * h
    xv, yv = (I + 0.5) * h, J * h
    ue, _, fu, _, _ = exact(flow, n, mu2, xu, yu, shift)
    _, ve, _, fv, _ = exact(flow, n, mu2, xv, yv, shift)
    if flow == "N":
        # the forcing is proportional to mu (with p = 2 mu D_nn): its control-volume average on a face is
        # <mu>_box x (f / mu), not the point value (the singular parts cancel: the traction is continuous)
        for x_, y_, f_ in ((xu, yu, fu), (xv, yv, fv)):
            pt = np.where(phase1(nx * x_ + ny * y_ - shift), 1.0, mu2)
            f_ *= ari(box_fraction(x_, y_, h, nx, ny, shift)) / pt
    A = sp.bmat([[K, -h * h * D.T], [h * h * D, None]], format="csr")      # p = pressure (grad = -D^T)
    rhs = np.concatenate([h * h * (fu - fu.mean()).ravel(), h * h * (fv - fv.mean()).ravel(), np.zeros(n2)])
    keep = np.ones(3 * n2, bool)
    keep[[0, n2, 2 * n2]] = False
    x = np.zeros(3 * n2)
    x[keep] = spl.spsolve(A[keep][:, keep].tocsc(), rhs[keep], permc_spec="COLAMD")
    x[:n2] += ue.mean() - x[:n2].mean()
    x[n2:2 * n2] += ve.mean() - x[n2:2 * n2].mean()
    res = np.abs((A @ x - rhs)[keep]).max()
    assert res < 1e-7, res
    e = np.concatenate([x[:n2] - ue.ravel(), x[n2:2 * n2] - ve.ravel()])
    sc = max(np.abs(ue).max(), np.abs(ve).max())
    return float(np.sqrt(np.mean(e * e)) / sc)


def main():
    for mu2 in (1.0, 1.0 / 55.0, 1e-3):
        for flow in ("T", "N"):
            for n in ((0, 1), (1, 1), (1, 2)):
                for s in ("S1", "S2", "S3", "S4"):
                    if mu2 == 1.0 and s != "S1":
                        continue
                    e = [max(solve(flow, n, N, d, mu2, s) for d in (0.0, 0.3, 0.5)) for N in (16, 32, 64, 128)]
                    sl = [math.log2(a / b) for a, b in zip(e, e[1:])]
                    print("mu2=%-8.3g flow %s n=%s %s  L2 %s  slope %s" % (
                        mu2, flow, n, s, " ".join("%.2e" % x for x in e), " ".join("%.2f" % x for x in sl)), flush=True)


def per_offset_run(flow, n, mu2, scheme, delta):
    e = [solve(flow, n, N, delta, mu2, scheme) for N in (16, 32, 64, 128)]
    sl = [math.log2(x / y) for x, y in zip(e, e[1:])]
    print("mu2=%-8.3g %s n=%s %-3s delta=%.1f  L2 %s  slope %s" % (mu2, flow, n, scheme, delta, " ".join("%.2e" % x for x in e), " ".join("%.2f" % s for s in sl)), flush=True)
def per_offset():
    """Per interface offset, and the cell-harmonic form with segment fractions (S2s) beside the area one (S2)."""
    mu2 = 1.0 / 55.0
    for flow in ("T", "N"):
        for n in ((0, 1), (1, 1)):
            for s in ("S1", "S2", "S2s"):
                for d in (0.0, 0.5):
                    per_offset_run(flow, n, mu2, s, d)


if __name__ == "__main__":
    import sys
    per_offset() if "--per-offset" in sys.argv else main()
