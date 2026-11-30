"""design/178 の 15.3 節の確認（ソルバーは動かさない）：45° の平面の界面の、静止の釣り合いのまわりの線形化。

(S1) VOF の輸送の線形化が滑らかか：ライブラリの `vof_advection` を、厳密な平面の体積率と、小さい面の速度 ±u に当てる。
     K_vof = max|δf(+u) + δf(−u)| / max|δf(+u)|（u は、乱数の流れ関数から作った発散なしの面の速度、および、面 1 つずつ）
(S2) P0x（修正の前の方式 − t = 0 のポテンシャル、`position` の高さの軸を x に固定）の、半離散の線形の模型：
       力      a_f = α_f × 符号 / h × ((1 − θ) δφ_l + θ δφ_r)   （切れた面だけ：`interface.vof_jump` の式）
               δφ = J δf   （J：ライブラリの `position`〔軸 x〕を、界面のセルの体積率で差分）
       射影    面の速度の厳密な射影（係数 α_f、壁の面は 0）。**簡略化**：実際の方式はセルの速度と近似射影
       輸送    dδf/dt = Dv u   （Dv：ライブラリの VOF を、面の速度で差分）
     d²δf/dt² = Dv P B δf。固有値 μ から、成長率 σ = max Re √μ。

(S3) セルの速度と近似射影を入れた、1 ステップの線形の写像（N = 32。状態は δf・面の速度・セルの速度）：
       δf ← δf + Δt Dv u_f、 u_f ← P (A_f u_c + Δt B δf)、 u_c ← u_c + C S (u_f − A_f u_c)   （S = α_mean / α）
     σ = ln(max|λ|) / Δt。`explore`：模型の中の切り分け（S = 1、Δt、モードの場所）と、段 2′ の位置の率。

実行：PYTHONPATH=. python design/checks/178_linear_operator.py              （(S1)・(S2)・(S3)。numpy・scipy。
                                                                               BLAS が全コアを使う。約 10 分）
      PYTHONPATH=. python design/checks/178_linear_operator.py quick        （N = 32 だけ。約 4 分）
      PYTHONPATH=. python design/checks/178_linear_operator.py explore out.json   （約 15 分。再開できる）
"""

import importlib
import inspect
import math
import sys
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

warnings.filterwarnings("ignore")

from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField  # noqa: E402
from basilisk_cupy.interface.heights import pad_bc  # noqa: E402
from basilisk_cupy.fields import FaceField  # noqa: E402
from basilisk_cupy.interface.fractions import fraction  # noqa: E402
from basilisk_cupy.interface.vof import VOFInterface, vof_advection  # noqa: E402

H = importlib.import_module("basilisk_cupy.interface.heights")
NODATA = H.NODATA
RHO1, RHO2, WINDOW = 1.0, 1e-3, 3


def position_axis_x():
    """`position` with the height axis fixed to x (the audit's control: `first_x` always true)."""
    src = inspect.getsource(H.position)
    old = "first_x = ~(xp.abs(nx_) < xp.abs(ny_))"
    assert old in src
    ns = {}
    exec(src.replace(old, "first_x = xp.ones_like(nx_, dtype=bool)"), H.__dict__, ns)  # noqa: S102
    return ns["position"]


class Plane:
    def __init__(self, n, cells, theta=45.0, axis_x=True):
        th = math.radians(theta)
        self.n, self.h = n, 1.0 / n
        self.nx, self.ny = math.sin(th), math.cos(th)
        self.grid, self.bc = CartesianGrid((n, n)), BoundaryConditions()
        off = cells / n
        self.f0 = np.asarray(fraction(self.grid, lambda x, y: -(self.nx * (x - 0.5) + self.ny * (y - 0.5 - off))),
                             dtype=float)
        G1 = ((RHO2 - RHO1) * (-self.nx), (RHO2 - RHO1) * (-self.ny))
        pos = position_axis_x() if axis_x else H.position
        self.phi = lambda f: np.asarray(pos(f, self.bc, self.grid, G1, (0.5, 0.5 + off), hs=H.heights(f, self.bc)))
        self.cells = [tuple(c) for c in np.argwhere((self.f0 > 1e-12) & (self.f0 < 1 - 1e-12))]

    # ---- the transport: one VOF step of the library with given face velocities
    def vof(self, ux, uy, dt=1.0):
        c = CellField.from_interior(self.grid, self.f0.copy(), self.bc)
        uf = FaceField.constant(self.grid, 0.0)
        uf[0], uf[1] = ux, uy
        vof_advection([VOFInterface(c)], uf, dt, 0)
        return np.asarray(c.interior) - self.f0

    def div_free(self, rng, amp):
        n = self.n
        psi = np.zeros((n + 1, n + 1))
        psi[1:-1, 1:-1] = rng.uniform(-1, 1, (n - 1, n - 1))
        ux = (psi[:, 1:] - psi[:, :-1]) * amp          # (n + 1, n): zero on the walls
        uy = -(psi[1:, :] - psi[:-1, :]) * amp         # (n, n + 1)
        return ux, uy

    def k_vof(self, trials=5, amp=1e-8):
        rng, k = np.random.default_rng(0), 0.0
        for _ in range(trials):
            ux, uy = self.div_free(rng, amp)
            dp, dm = self.vof(ux, uy), self.vof(-ux, -uy)
            k = max(k, float(np.abs(dp + dm).max() / np.abs(dp).max()))
        return k

    # ---- the pieces of the linear model
    def faces_of_cut(self):
        """`vof_jump._cut` (crossing 'sum') on the plane: per axis (cut, theta, alpha, sign)."""
        f, n, out = self.f0, self.n, []
        for ax in range(2):
            def lr(a, w=1):
                ap = np.asarray(pad_bc(a, self.bc, w))
                lo = [slice(w, w + n), slice(w, w + n)]
                lo[ax] = slice(w - 1, w + n)
                hi = list(lo)
                hi[ax] = slice(w, w + n + 1)
                return ap[tuple(lo)], ap[tuple(hi)]
            fl, fr = lr(f)
            hl, hr = fl > 0.5, fr > 0.5
            cut = hl != hr
            fp = np.asarray(pad_bc(f, self.bc, WINDOW))
            S = 0.0
            for k in range(-WINDOW, WINDOW):
                sl = [slice(WINDOW, WINDOW + n), slice(WINDOW, WINDOW + n)]
                sl[ax] = slice(WINDOW + k, WINDOW + k + n + 1)
                S = S + fp[tuple(sl)]
            theta = np.where(hl, S - (WINDOW - 0.5), (WINDOW + 0.5) - S)
            theta = np.where(cut, np.clip(theta, 0.0, 1.0), 0.0)
            alpha = 1.0 / (theta * np.where(hl, RHO1, RHO2) + (1.0 - theta) * np.where(hr, RHO1, RHO2))
            out.append((cut, theta, alpha, hr.astype(float) - hl.astype(float), lr))
        return out

    def model(self, d=1e-7, eps=1e-8):
        n, h, cells = self.n, self.h, self.cells
        m = len(cells)
        index = {c: k for k, c in enumerate(cells)}
        # J = d phi / d f on the interfacial cells (both signs: the kink of the potential)
        p0 = self.phi(self.f0)
        defined = p0 < NODATA / 2
        Jp, Jm = np.zeros((n, n, m)), np.zeros((n, n, m))
        for k, c in enumerate(cells):
            for s, J in ((1.0, Jp), (-1.0, Jm)):
                f = self.f0.copy()
                f[c] += s * d
                p = self.phi(f)
                ok = defined & (p < NODATA / 2)
                J[:, :, k] = np.where(ok, (p - p0) / (s * d), 0.0)
        J = 0.5 * (Jp + Jm)
        k_phi = float(np.abs(Jp - Jm).max() / np.abs(J).max())
        # B: the face acceleration of delta f (cut faces, P0: phi - phi0)
        cutinfo = self.faces_of_cut()
        nfx = (n - 1) * n                                  # interior x-faces (i = 1 .. n - 1), then interior y-faces
        fid_x = lambda i, j: (i - 1) * n + j               # noqa: E731
        fid_y = lambda i, j: nfx + i * (n - 1) + (j - 1)   # noqa: E731
        nf = 2 * nfx
        B = np.zeros((nf, m))
        alpha = np.zeros(nf)
        for ax, (cut, theta, al, sign, lr) in enumerate(cutinfo):
            dl, dr = lr(defined.astype(float))
            for i in range(n + 1 if ax == 0 else n):
                for j in range(n if ax == 0 else n + 1):
                    k_ = i if ax == 0 else j
                    if k_ == 0 or k_ == n:
                        continue                           # wall faces: no normal velocity
                    fid = fid_x(i, j) if ax == 0 else fid_y(i, j)
                    alpha[fid] = al[i, j]
                    if not cut[i, j]:
                        continue
                    cl = (i - 1, j) if ax == 0 else (i, j - 1)
                    cr = (i, j)
                    okl, okr = dl[i, j] > 0.5, dr[i, j] > 0.5
                    w = theta[i, j]
                    wl, wr = ((1.0 - w, w) if (okl and okr) else (1.0, 0.0) if okl else (0.0, 1.0) if okr else (0.0, 0.0))
                    B[fid] = al[i, j] * sign[i, j] / h * (wl * J[cl] + wr * J[cr])
        # the divergence (cells x interior faces) and the projection with alpha
        rows, cols, vals = [], [], []
        for i in range(n):
            for j in range(n):
                cid = i * n + j
                for fid, v in ((fid_x(i + 1, j) if i < n - 1 else None, 1.0), (fid_x(i, j) if i > 0 else None, -1.0),
                               (fid_y(i, j + 1) if j < n - 1 else None, 1.0), (fid_y(i, j) if j > 0 else None, -1.0)):
                    if fid is not None:
                        rows.append(cid), cols.append(fid), vals.append(v / h)
        D = sp.csr_matrix((vals, (rows, cols)), shape=(n * n, nf))
        G = -D.T                                            # (p_r - p_l) / h on the interior faces
        A = sp.diags(alpha)
        L = (D @ A @ G).tolil()
        L[0, :] = 0.0
        L[0, 0] = 1.0                                       # pin one cell (the constant)
        lu = spl.splu(sp.csc_matrix(L))

        def project(a):
            rhs = D @ a
            rhs[0] = 0.0
            return a - A @ (G @ lu.solve(rhs))
        # Dv: the library's VOF step differentiated in the face velocities next to the interfacial cells
        need = set()
        for (i, j) in cells:
            for fid in (fid_x(i + 1, j) if i < n - 1 else None, fid_x(i, j) if i > 0 else None,
                        fid_y(i, j + 1) if j < n - 1 else None, fid_y(i, j) if j > 0 else None):
                if fid is not None:
                    need.add(fid)
        Dv = sp.lil_matrix((m, nf))
        kink = 0.0
        scale = 0.0
        half = {}                                           # the kinked faces: half the difference of the two sides
        kink_wall = []                                      # their distance (cells) from the nearest wall
        for fid in sorted(need):
            ux, uy = np.zeros((n + 1, n)), np.zeros((n, n + 1))
            if fid < nfx:
                ux[fid // n + 1, fid % n] = eps * h
            else:
                r = fid - nfx
                uy[r // (n - 1), r % (n - 1) + 1] = eps * h
            dp, dm = self.vof(ux, uy), self.vof(-ux, -uy)
            col = (dp - dm) / (2.0 * eps * h)
            kink = max(kink, float(np.abs(dp + dm).max()) / (eps * h))
            scale = max(scale, float(np.abs(col).max()))
            for k, c in enumerate(cells):
                if col[c] != 0.0:
                    Dv[k, fid] = col[c]
            dif = (dp + dm) / (2.0 * eps * h)               # (column for u > 0) - (column for u < 0), halved
            if np.abs(dif).max() > 1e-3 * n:
                half[fid] = np.array([dif[c] for c in cells])
                if fid < nfx:
                    i_, j_ = fid // n + 1, fid % n
                    kink_wall.append(min(i_ - 1, n - 1 - i_, j_, n - 1 - j_))
                else:
                    r = fid - nfx
                    i_, j_ = r // (n - 1), r % (n - 1) + 1
                    kink_wall.append(min(i_, n - 1 - i_, j_ - 1, n - 1 - j_))
        Dv = sp.csr_matrix(Dv)
        M = np.zeros((m, m))
        U = np.zeros((nf, m))
        for k in range(m):
            U[:, k] = project(B[:, k])
            M[:, k] = Dv @ U[:, k]

        def rate(mat):
            return float(np.abs(np.sqrt(np.linalg.eigvals(mat).astype(complex)).real).max())
        # the branches of the piecewise-linear transport: each kinked face takes the column of u > 0 or of u < 0
        fids = sorted(half)
        branch = []
        if 0 < len(fids) <= 12:
            for code in range(2 ** len(fids)):
                mat = M.copy()
                for b, fid in enumerate(fids):
                    sgn = 1.0 if (code >> b) & 1 else -1.0
                    mat += sgn * np.outer(half[fid], U[fid])
                branch.append(rate(mat))
        self.pieces = dict(B=B, Dv=Dv, D=D, G=G, A=A, lu=lu, alpha=alpha, fid_x=fid_x, fid_y=fid_y, nf=nf, nfx=nfx)
        mu, vec = np.linalg.eig(M)
        sig = np.sqrt(mu.astype(complex)).real
        sig = np.abs(sig)                                   # both roots +-sqrt(mu): the growing one
        top = int(np.argmax(sig))
        v = np.abs(vec[:, top])
        v = v / v.sum()
        # where the fastest mode lives: the distance (cells) of its centre of weight from the nearest wall
        wall = np.array([min(i, j, n - 1 - i, n - 1 - j) for (i, j) in cells], dtype=float)
        return {"cells": m, "sigma": float(sig[top]), "mu": complex(mu[top]), "k_phi": k_phi, "k_vof_face": kink / scale,
                "mode_wall_distance": float((v * wall).sum()), "mode_share_within_2": float(v[wall < 2].sum()),
                "unstable": int((sig > 0.05).sum()), "M_asym": float(np.abs(M - M.T).max() / np.abs(M).max()),
                "kinked_faces": len(fids), "kink_wall_max": max(kink_wall) if kink_wall else -1,
                "branch_max": max(branch) if branch else float("nan"),
                "branch_unstable": float(np.mean(np.array(branch) > 0.05)) if branch else float("nan")}


def step_rate(P_, dt_factor=0.5, scale_one=False, vectors=False, scale_set=None):
    """(S3) the one-step linear map with the cells' velocity and the approximate projection: state (df, uf, uc).
    scale_one: the cells take the face's net force without the factor alpha_mean / alpha (diagnostic, model only).
    scale_set: the factor of every face where it differs from 1 replaced by this value (diagnostic, model only).
    vectors: also where the fastest mode's cell velocity is (the shares of sum |u|^2 in the regions of design 14.3)."""
    if not hasattr(P_, "pieces"):
        P_.model()
    pc, n, h, m = P_.pieces, P_.n, P_.h, len(P_.cells)
    nf, nfx, fid_x, fid_y = pc["nf"], pc["nfx"], pc["fid_x"], pc["fid_y"]
    dt = dt_factor * h
    nc = n * n
    # A_f: cells -> interior faces (the mean of the two cells); C: faces -> cells (the mean of the cell's two faces,
    # the wall faces count as zero); S: alpha_mean / alpha (two-phase.h's 1 / rho(f_face) over the model's alpha)
    Af, C = sp.lil_matrix((nf, 2 * nc)), sp.lil_matrix((2 * nc, nf))
    scale = np.ones(nf)
    f = P_.f0
    rho = lambda v: np.clip(v, 0.0, 1.0) * (RHO1 - RHO2) + RHO2  # noqa: E731
    for i in range(1, n):
        for j in range(n):
            k = fid_x(i, j)
            Af[k, (i - 1) * n + j] = Af[k, i * n + j] = 0.5
            C[(i - 1) * n + j, k] = C[i * n + j, k] = 0.5
            scale[k] = 1.0 / rho(0.5 * (f[i - 1, j] + f[i, j])) / pc["alpha"][k]
    for i in range(n):
        for j in range(1, n):
            k = fid_y(i, j)
            Af[k, nc + i * n + j - 1] = Af[k, nc + i * n + j] = 0.5
            C[nc + i * n + j - 1, k] = C[nc + i * n + j, k] = 0.5
            scale[k] = 1.0 / rho(0.5 * (f[i, j - 1] + f[i, j])) / pc["alpha"][k]
    P_.scale_faces = np.unique(np.round(scale[np.abs(scale - 1.0) > 1e-9], 4))
    if scale_one:
        scale = np.ones(nf)
    if scale_set is not None:
        scale = np.where(np.abs(scale - 1.0) > 1e-9, scale_set, 1.0)
    Af, CS = Af.toarray(), (sp.csr_matrix(C) @ sp.diags(scale)).toarray()
    # the dense projection P = I - alpha G L^-1 D
    Dd = pc["D"].toarray()
    Dd0 = Dd.copy()
    Dd0[0, :] = 0.0
    X = pc["lu"].solve(Dd0)                                # L^-1 D (the pinned row's right-hand side is zero)
    Pd = np.eye(nf) - (pc["A"] @ pc["G"]) @ X
    B, Dv = pc["B"], pc["Dv"].toarray()
    PB, PAf = Pd @ B, Pd @ Af
    size = m + nf + 2 * nc
    T = np.zeros((size, size))
    sf, su = slice(m, m + nf), slice(m + nf, size)
    T[:m, :m] = np.eye(m)
    T[:m, sf] = dt * Dv                                    # df' = df + dt Dv uf
    T[sf, :m] = dt * PB                                    # uf' = P (Af uc + dt B df')
    T[sf, sf] = dt * dt * PB @ Dv
    T[sf, su] = PAf
    T[su, :] = CS @ T[sf, :]                               # uc' = uc + C S (uf' - Af uc)
    T[su, su] += np.eye(2 * nc) - CS @ Af
    if not vectors:
        lam = np.linalg.eigvals(T)
        return {"sigma": float(np.log(np.abs(lam).max()) / dt), "lam_max": float(np.abs(lam).max()), "dt": dt,
                "over": int((np.abs(lam) > 1.0 + 0.05 * dt).sum())}
    lam, vec = np.linalg.eig(T)
    top = int(np.argmax(np.abs(lam)))
    uc = vec[su, top]
    e = (np.abs(uc[:nc]) ** 2 + np.abs(uc[nc:]) ** 2).reshape(n, n)
    x = (np.arange(n) + 0.5) * h
    X_, Y_ = np.meshgrid(x, x, indexing="ij")
    delta = (X_ + Y_ - 1.0)[tuple(np.array(P_.cells).T)].mean()      # the plane x + y = 1 + delta, from its cells
    box = 1.0 / 16.0
    corner = ((X_ < box) | (X_ > 1 - box)) & ((Y_ < box) | (Y_ > 1 - box))
    off = float(np.median((X_ + Y_ - 1.0)[tuple(np.array(P_.cells).T)]))
    wp = (np.hypot(X_ - off, Y_ - 1.0) < box) | (np.hypot(X_ - 1.0, Y_ - off) < box)
    band = np.abs(X_ + Y_ - 1.0 - off) / math.sqrt(2.0) < 2.0 * h
    wp, band = wp & ~corner, band & ~corner & ~wp
    tot = e.sum()
    return {"sigma": float(np.log(np.abs(lam).max()) / dt), "lambda": complex(lam[top]), "dt": dt,
            "share": {"corner": float(e[corner].sum() / tot), "wall_point": float(e[wp].sum() / tot),
                      "interface": float(e[band].sum() / tot), "other": float(e[~corner & ~wp & ~band].sum() / tot)}}


def explore(out_path):
    """The model's own diagnostics and its rates at the positions of stage 2 (N = 32). Resumable (a JSON file)."""
    import json
    import os

    done = json.load(open(out_path)) if os.path.exists(out_path) else {}
    jobs = [("where|6.25", 6.25, dict(vectors=True)), ("where|0.25", 0.25, dict(vectors=True)),
            ("scale1|6.25", 6.25, dict(scale_one=True)), ("scale1|0.25", 0.25, dict(scale_one=True)),
            ("scale1|6.5", 6.5, dict(scale_one=True)),
            ("dt0.25|6.25", 6.25, dict(dt_factor=0.25)), ("dt0.125|6.25", 6.25, dict(dt_factor=0.125)),
            ("dt0.25|0.25", 0.25, dict(dt_factor=0.25)),
            ("set0.667|6.75", 6.75, dict(scale_set=0.667)), ("set1.2|6.25", 6.25, dict(scale_set=1.2)),
            ("set0.667|6.5", 6.5, dict(scale_set=0.667))]
    for m_ in (6, 3, 0):
        for s_ in (0.02, 0.1, 0.2, 0.3, 0.4, 0.6, 0.75, 0.9, 0.98):
            if m_ != 6 and s_ not in (0.02, 0.75, 0.98):
                continue
            jobs.append(("rate|%g" % (m_ + s_), m_ + s_, {}))
    for key, cells, kw in jobs:
        if key in done:
            continue
        pl = Plane(32, cells)
        r0 = pl.model()
        r = step_rate(pl, **kw)
        r["lambda"] = [r["lambda"].real, r["lambda"].imag] if "lambda" in r else None
        r.update(k_phi=r0["k_phi"], s2_sigma=r0["sigma"], cells=cells)
        done[key] = r
        json.dump(done, open(out_path, "w"), indent=1)
        print(key, {k: v for k, v in r.items() if k != "lambda"}, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "explore":
        explore(sys.argv[2])
        sys.exit(0)
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    print("(S1) VOF の線形化の滑らかさ：K_vof（発散なしの乱数の速度、5 通り。N = 32）")
    for cells in (6.0, 6.25, 6.5, 3.0, 3.25, 3.5, 0.25, 0.5):
        print("   角から %-5g セル：K_vof = %.2e" % (cells, Plane(32, cells).k_vof()))
    planes = {}
    print("(S2) P0x の半離散の線形の模型：最大の成長率 σ")
    print("   σ：VOF の折れた面を両側の平均で置いた模型。枝：折れた面ごとに、片側（u > 0 か u < 0）の線形化を選んだ模型（全ての組）")
    print("   %-4s%-8s%-6s%-8s%-10s%-10s%-9s%-13s%-11s%-s" % ("N", "セル数", "界面", "σ", "K_φ", "K_vof(面)", "折れた面", "その壁から", "枝の最大 σ", "不安定な枝の割合"))
    for n, far in ((32, 6), (64, 10)):
        if quick and n == 64:
            continue
        for cells in (0.25, 0.5, 3.25, 3.5, far + 0.25, far + 0.5):
            pl = Plane(n, cells)
            planes[n, cells] = pl
            r = pl.model()
            print("   %-4d%-8g%-6d%-8.3f%-10.1e%-10.1e%-9d%-13d%-11.3f%-.2f" % (
                n, cells, r["cells"], r["sigma"], r["k_phi"], r["k_vof_face"], r["kinked_faces"], r["kink_wall_max"],
                r["branch_max"], r["branch_unstable"]))
    print("(S3) セルの速度と近似射影を入れた 1 ステップの線形の写像（N = 32、Δt = 0.5 h）：σ = ln(max|λ|) / Δt")
    s3 = {}
    for cells in (0.25, 0.5, 3.25, 3.5, 6.25, 6.5):
        r = step_rate(planes[32, cells])
        s3[cells] = r["sigma"]
        print("   角から %-5g セル：σ = %.3f（max|λ| = %.6f、1 + 0.05 Δt を超える固有値 %d）" % (cells, r["sigma"], r["lam_max"], r["over"]))
    # the reading fixed before the computation (design/178 section 15.3): the ranges of stage 1's measured rates
    assert all(0.15 <= s3[c] <= 1.8 for c in (0.25, 0.5))            # m = 0: measured 0.62, 0.32
    assert all(0.07 <= s3[c] <= 0.42 for c in (3.25, 6.25))          # phase 0.25, far: measured 0.14, 0.16
    assert all(s3[c] <= 0.05 for c in (3.5, 6.5))                    # phase 0.5, far: measured 0.006, 0.007
    print("ok")
