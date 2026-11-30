"""Independent nonlinear 2-D check (C): two-layer Poiseuille, fixed MAC, periodic x, no-slip y.
Coupled form: m (U - r)/dt = K(mu) U - G p + F, D U = 0   (m, mu from the transported f).
Split form (positive control): the stage without force, then U += dt F/m and an m-weighted projection.
Transport: donor values, mass fluxes consistent with the VOF flux (flat-ish interface inside row j0)."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl

def run(N=32, ratio=1000.0, mur=55.0, off=0.01, dtn=0.098, T=2.0, form="coupled", eps=1e-9, seed=1, rest=0, show=False):
    h = 1.0 / N; dt = dtn / N; j0 = N // 2
    r1, r2, mu1, mu2 = 1.0, 1.0 / ratio, 1.0, 1.0 / mur
    I = sp.identity(N, format="csr")
    Sp = sp.csr_matrix((np.ones(N), (np.arange(N), (np.arange(N) + 1) % N)), (N, N))   # shift: (Sp a)_i = a_{i+1}
    Sm = Sp.T.tocsr()
    # arrays are [i, j] raveled with j fastest
    ny_v = N - 1                                                   # interior y faces j = 1..N-1
    Iy = sp.identity(N, format="csr")
    # cell derivatives
    Dux = sp.kron((Sp - I) / h, Iy).tocsr()                        # u at x-face i (left face of cell i) -> cell i
    Bv = sp.lil_matrix((N, ny_v))
    for j in range(N):
        if j + 1 <= N - 1: Bv[j, j] += 1 / h
        if j >= 1: Bv[j, j - 1] -= 1 / h
    Dvy = sp.kron(I, Bv.tocsr()).tocsr()
    D = sp.hstack([Dux, Dvy]).tocsr()
    # node derivatives: nodes (x-face i, y node j=0..N)
    C = sp.lil_matrix((N + 1, N))
    for j in range(1, N): C[j, j] = 1 / h; C[j, j - 1] = -1 / h
    C[0, 0] = 2 / h; C[N, N - 1] = -2 / h
    Duy = sp.kron(I, C.tocsr()).tocsr()
    E = sp.lil_matrix((N + 1, ny_v))
    for j in range(1, N): E[j, j - 1] = 1.0
    Dvx = sp.kron((I - Sm) / h, E.tocsr()).tocsr()                 # v at cell column i -> node at x-face i
    Gn = sp.hstack([Duy, Dvx]).tocsr()
    wn = np.ones((N, N + 1)); wn[:, 0] = wn[:, N] = 0.5
    Dn = sp.hstack([sp.vstack([Dux]), sp.csr_matrix((N * N, N * ny_v))]).tocsr()
    Dm = sp.hstack([sp.csr_matrix((N * N, N * N)), Dvy]).tocsr()
    rows = np.arange(N)

    def frac(fr):                                                  # fr: fraction of row j0 per column
        return np.clip((j0 + np.asarray(fr))[:, None] - np.arange(N)[None, :], 0.0, 1.0)

    def masses(f):
        rho = r2 + (r1 - r2) * f
        mu_ = 0.5 * (rho + np.roll(rho, 1, 0))                     # at x-faces (between cell i-1 and i)
        mv = 0.5 * (rho[:, 1:] + rho[:, :-1])
        return rho, mu_, mv

    def viscosity(f):
        muc = mu2 + (mu1 - mu2) * f
        H = f.sum(axis=1)
        yi = 0.5 * (H + np.roll(H, 1)) * h    # interface height at the x-face columns
        j = np.arange(N + 1)
        th = np.clip((yi[:, None] - (j[None, :] - 0.5) * h) / h, 0.0, 1.0)
        mun = 1.0 / (th / mu1 + (1 - th) / mu2)
        return muc, mun

    def stage_matrix(m, muc, mun):
        A = Dn.T @ sp.diags(2 * muc.ravel()) @ Dn + Dm.T @ sp.diags(2 * muc.ravel()) @ Dm + Gn.T @ sp.diags((wn * mun).ravel()) @ Gn
        return A

    def solve(mdiag, A, rhs):
        n_u = mdiag.size; n_p = N * N
        G = -D.T.tocsc()
        pin = sp.csr_matrix(([1.0], ([0], [0])), (n_p, n_p))
        Dm_ = D.tolil(); Dm_[0, :] = 0.0
        K = sp.bmat([[sp.diags(mdiag / dt) + (A if A is not None else 0 * sp.identity(n_u)), G], [Dm_.tocsr(), pin]], format="csc")
        x = sl.spsolve(K, np.concatenate([rhs, np.zeros(n_p)]))
        return x[:n_u]

    def transport(f, u, v):
        """VOF by columns (flat-ish interface, any height, upwind column in x); y fluxes from cell conservation."""
        H = f.sum(axis=1)                                           # heavy height / h per column
        fdon = np.where(u > 0, np.roll(f, 1, 0), f)
        hx = u * fdon
        Hn = H - dt / h * (np.roll(hx, -1, 0) - hx).sum(axis=1)
        fnew = np.clip(Hn[:, None] - np.arange(N)[None, :], 0.0, 1.0)
        qx = u
        qy = np.zeros((N, N + 1)); qy[:, 1:N] = v
        hy = np.zeros((N, N + 1))
        dhx = np.roll(hx, -1, 0) - hx
        for j in range(N):
            hy[:, j + 1] = hy[:, j] - dhx[:, j] - h * (fnew[:, j] - f[:, j]) / dt
        Mx = r2 * qx + (r1 - r2) * hx
        My = r2 * qy + (r1 - r2) * hy
        _, mu0, mv0 = masses(f); _, mu1_, mv1 = masses(fnew)
        # u control volumes
        Fe = 0.5 * (Mx + np.roll(Mx, -1, 0))                        # at cell centre i (east of face i)
        ue = np.where(Fe > 0, u, np.roll(u, -1, 0))
        Fn = 0.5 * (My + np.roll(My, 1, 0))                         # at node (x-face i, j)
        un = np.zeros((N, N + 1))
        un[:, 1:N] = np.where(Fn[:, 1:N] > 0, u[:, :-1], u[:, 1:])
        Pu = mu0 * u - dt / h * (Fe * ue - np.roll(Fe * ue, 1, 0) + Fn[:, 1:] * un[:, 1:] - Fn[:, :-1] * un[:, :-1])
        ru = Pu / mu1_
        # v control volumes (face j = 1..N-1)
        vv = np.zeros((N, N + 1)); vv[:, 1:N] = v
        Gx = 0.5 * (Mx[:, 1:] + Mx[:, :-1])                         # at x-face i, y face j
        ve = np.where(Gx > 0, np.roll(v, 1, 0), v)                  # value carried through x-face i (between column i-1 and i)
        Gy = 0.5 * (My[:, 1:] + My[:, :-1])                         # at cell centres j
        vc = np.where(Gy > 0, vv[:, :-1], vv[:, 1:])
        Pv = mv0 * v - dt / h * (np.roll(Gx * ve, -1, 0) - Gx * ve + Gy[:, 1:] * vc[:, 1:] - Gy[:, :-1] * vc[:, :-1])
        rv = Pv / mv1
        return fnew, ru, rv

    F = 1.0
    x = (np.arange(N) + 0.5) * h
    rng = np.random.default_rng(seed)
    # base (unperturbed) state
    fr0 = np.full(N, off)
    f = frac(fr0); _, mu_, mv = masses(f); muc, mun = viscosity(f)
    A = stage_matrix(None, muc, mun)
    Fvec = np.concatenate([np.full(N * N, F), np.zeros(N * ny_v)])
    mdiag = np.concatenate([mu_.ravel(), mv.ravel()])
    if form == "coupled":
        w = np.concatenate([np.zeros(N * N), np.zeros(N * ny_v)])
        U0 = solve(mdiag * 1e-12, A, Fvec)                          # steady: A U + G p = F
    else:
        U0 = solve(mdiag * 1e-12, A, Fvec)
        for it in range(int(4.0 / dt)):                             # relax to the split form's own steady state
            Us = solve(mdiag, A, mdiag * U0 / dt)
            U0n = Us + dt * Fvec / mdiag
            if np.abs(U0n - U0).max() < 1e-13: break
            U0 = U0n
    u = U0[:N * N].reshape(N, N).copy(); v = U0[N * N:].reshape(N, ny_v).copy()
    # perturbation of the interface
    pert = sum(np.cos(2 * np.pi * m * x + rng.uniform(0, 2 * np.pi)) for m in (1, 2, 3, 4, 6, 8))
    Hbase = (j0 + off) * np.ones(N)
    f = np.clip((Hbase + eps * pert)[:, None] - np.arange(N)[None, :], 0.0, 1.0)
    if rest:
        u = np.zeros_like(u); v = np.zeros_like(v)
    nsteps = int(round(T / dt)); amps = []
    mbase = np.concatenate([masses(frac(fr0))[1].ravel(), masses(frac(fr0))[2].ravel()])
    for s in range(nsteps):
        _, mo_u, mo_v = masses(f); mold = np.concatenate([mo_u.ravel(), mo_v.ravel()])
        fn, ru, rv = transport(f, u, v)
        f = fn
        _, mu_, mv = masses(f); muc, mun = viscosity(f)
        A = stage_matrix(None, muc, mun)
        mdiag = np.concatenate([mu_.ravel(), mv.ravel()])
        r = np.concatenate([ru.ravel(), rv.ravel()])
        if form == "coupled":
            U = solve(mdiag, A, mdiag * r / dt + Fvec)
        else:
            ms = mbase if form == "split0" else (mold if form == "splitn" else mdiag)
            Us = solve(ms, A, ms * r / dt)
            U = solve(mdiag, None, mdiag * (Us + dt * Fvec / mdiag) / dt)
        u = U[:N * N].reshape(N, N); v = U[N * N:].reshape(N, ny_v)
        Hn_ = f.sum(axis=1); a = float(np.abs(Hn_ - Hn_.mean()).max()); vmax = float(np.abs(v).max())
        amps.append((s * dt + dt, a, vmax))
        if not np.isfinite(vmax) or a > 1e-3 or vmax > 1e3:
            break
    return np.array(amps)

if __name__ == "__main__":
    args = dict(a.split("=") for a in sys.argv[1:])
    kw = {k: (v if k == "form" else (int(v) if k in ("N", "seed", "rest") else float(v))) for k, v in args.items()}
    A = run(**kw)
    t, a, vm = A[:, 0], A[:, 1], A[:, 2]
    T = t[-1]
    pts = [A[min(len(A) - 1, int(fr * (len(A) - 1)))] for fr in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)]
    half = t >= T / 2
    sig_f = np.polyfit(t[half], np.log(a[half] + 1e-300), 1)[0]; sig_v = np.polyfit(t[half], np.log(vm[half] + 1e-300), 1)[0]
    print(args, "t_end %.3g | f-pert at" % T, " ".join("%.2g:%.2e" % (p[0], p[1]) for p in pts), "| |v|max end %.2e | rate(2nd half) f %.3f v %.3f" % (vm[-1], sig_f, sig_v), flush=True)
