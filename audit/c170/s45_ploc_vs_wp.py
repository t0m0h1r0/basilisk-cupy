"""順 183.5 の照らし：D の loc_gen（形 Ploc）と、C が自分で書いた形 WP（常微分方程式を RK4 で積分・未知数を重ね合わせで解く）を、
同じ帯の模型（D の質量・流束の関数だけを借りる）で比べる。WP の区切り：帯の拘束の行は共通の ths、帯の外の行は 1 区間。
途中の射影：ths の内側の端で、帯の行の拘束へ質量の内積で。引数：D の設計の木の場所（design/checks を含む）。"""
import sys, os, importlib.util
import numpy as np
from scipy.linalg import null_space
root = sys.argv[1]
chk = os.path.join(root, 'design', 'checks')
sys.path.insert(0, chk)
sys.path.insert(0, root)
spec = importlib.util.spec_from_file_location('p177s7', os.path.join(chk, '482_177s7_ploc_case_a.py'))
mod = importlib.util.module_from_spec(spec)
sys.modules['p177s7'] = mod
spec.loader.exec_module(mod)
M177, PCS = (mod.M177, mod.PCS)

def wp_step(B, k, ths, w, nsub=40, band_partition=True):
    n, nz, D, Z = (B.n, 4 * B.n, B.D, B.Z)
    q = len(ths) - 1
    R = np.kron(np.eye(4), np.roll(np.eye(n), 1, axis=0))
    ms = [M177.mass_at(B, k + t) for t in ths]
    Fs = [M177.flux_between(B, ms[j], ms[j + 1], ths[j + 1] - ths[j]) for j in range(q)]
    rows = PCS.band_rows_g(B, k, w)
    bi = np.where(rows)[0]
    oi = np.where(~rows)[0]
    par = []
    for r in bi:
        for j in range(q):
            par.append((r, j, j))
    for r in oi:
        par.append((r, 0, q - 1))
    npar = len(par)
    nc = nz + npar
    ncol = nz + nc
    S = nz + npar + nz
    Y = np.zeros((S, ncol))
    Y[:nz, :nz] = np.diag(ms[0])
    Phi = sum((np.matmul(R, F) for F in Fs))
    Dband = D[bi]
    for j in range(q):
        wj = ths[j + 1] - ths[j]
        ma, mb, F = (ms[j], ms[j + 1], Fs[j])
        Fin = np.matmul(R, F)

        def rhs(s, Y):
            m = ma + (mb - ma) * s / wj
            u = Y[:nz] / m[:, None]
            dq = -(F / wj)[:, None] * u
            for i in range(nz):
                dq[i, nz + i] += Fin[i] / wj
            dY = np.zeros_like(Y)
            for kk, (r, ja, jb) in enumerate(par):
                if ja <= j <= jb:
                    dq[:, nz + nz + kk] -= D[r]
                    dY[nz + kk] = (D[r][:, None] * u).sum(axis=0)
            dY[:nz] = dq
            dY[nz + npar:] = (Fin / wj)[:, None] * np.matmul(R, u)
            return dY
        h = wj / nsub
        s = 0.0
        for _ in range(nsub):
            k1 = rhs(s, Y)
            k2 = rhs(s + h / 2, Y + h / 2 * k1)
            k3 = rhs(s + h / 2, Y + h / 2 * k2)
            k4 = rhs(s + h, Y + h * k3)
            Y = Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            s += h
        if j < q - 1:
            u = Y[:nz] / mb[:, None]
            lam = np.linalg.solve(np.matmul(Dband, Dband.T / mb[:, None]), np.matmul(Dband, u))
            u = u - np.matmul(Dband.T, lam) / mb[:, None]
            Y[:nz] = mb[:, None] * u
    A = np.zeros((npar + nz, nc))
    b0 = np.zeros((npar + nz, nz))
    A[:npar] = Y[nz:nz + npar, nz:]
    b0[:npar] = Y[nz:nz + npar, :nz]
    A[npar:] = np.eye(nz, nc) - Y[nz + npar:, nz:] / Phi[:, None]
    b0[npar:] = -(Y[nz + npar:, :nz] / Phi[:, None])
    X = np.linalg.lstsq(A, -b0, rcond=1e-12)[0]
    resid = np.linalg.norm(np.matmul(A, X) + b0) / max(1.0, np.linalg.norm(b0))
    Qend = Y[:nz, :nz] + np.matmul(Y[:nz, nz:], X)
    mq = ms[q]
    Uend = Qend / mq[:, None]
    T = np.matmul(Z, np.linalg.solve(np.matmul(Z.T * mq[None, :], Z), np.matmul(Z.T * mq[None, :], Uend)))
    return (T, resid, npar)
if __name__ == '__main__':
    ratio, C, a = (float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]))
    B = M177.get_a(ratio, C, a)
    for k in [int(x) for x in sys.argv[5].split(',')]:
        for kind in ('A1',):
            ths = mod.sp(B, k, kind, None)
            for w in (2, -1):
                T0 = mod.loc_gen(B, k, ths, w)
                T1, resid, npar = wp_step(B, k, ths, w)
                rng = np.random.default_rng(7)
                z = rng.normal(size=B.Z.shape[1])
                u0 = np.matmul(B.Z, z)
                d = np.linalg.norm(np.matmul(T0, u0) - np.matmul(T1, u0)) / np.linalg.norm(np.matmul(T0, u0))
                dT = np.linalg.norm(np.matmul(T0 - T1, B.Z)) / np.linalg.norm(np.matmul(T0, B.Z))
                print(f'ratio {ratio:g} C={C:g} a={a:g} k={k} 切り {kind}（小区間 {len(ths) - 1}）帯の幅 {w}: 未知数 {npar}、WP の連立の残り {resid:.1e}、Ploc と WP の u1 の相対差 {d:.2e}（Z 上の作用素の相対差 {dT:.2e}）')
