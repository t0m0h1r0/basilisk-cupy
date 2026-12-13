"""順 183 の補題 183-1（ノルム）・183-2（一意性）・183.4（保存）の、独立の数での確かめ。
環の上の n 個の制御体積・乱数の流束と質量（折れる時刻は制御体積ごとに別）・乱数の拘束・圧力のセルごとの乱数の区切り。
形 W（途中の射影なし）と形 WP（区切りの端で、その端を持つセルの拘束へ質量の内積で射影）。
時間の積分は RK4（折れ目・区切りは全て 1/20 の倍数で格子に合わせる）。拘束の小区間の積分と入る値の積分は、状態に足して同じ RK4 で積分。"""
import sys
import numpy as np

def build(seed, n=7, kc=4, ratio=1000.0, maxL=4, grid=20, dup=False):
    rng = np.random.default_rng(seed)
    tk = [np.sort(np.concatenate([[0, grid], rng.choice(np.arange(1, grid), size=rng.integers(1, 4), replace=False)])) for _ in range(n)]
    fv = [rng.uniform(0.2, 1.5, size=len(t)) * (1 + rng.integers(0, 2)) for t in tk]
    jl = int(rng.integers(n))
    fv[jl] = fv[jl] * 0.01

    def Ffun(i, th):
        return np.interp(th * grid, tk[i], fv[i])
    th = np.linspace(0, 1, 20001)
    cum = np.zeros((n, th.size))
    for i in range(n):
        d = Ffun(i - 1, th) - Ffun(i, th)
        cum[i, 1:] = np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(th))
    m0 = np.maximum(0.05 - cum.min(axis=1), 0.05) * rng.uniform(1, 3, n)
    j = jl
    m0[j] = max(0.001, 0.001 - cum[j].min())

    def mfun(i, t):
        return m0[i] + np.interp(t, th, cum[i])
    D = rng.normal(size=(kc, n))
    D -= D.mean(axis=1, keepdims=True)
    if dup:
        D[1] = D[0]
    br = []
    for c in range(kc):
        L = rng.integers(1, maxL + 1)
        pts = np.sort(rng.choice(np.arange(1, grid), size=L - 1, replace=False)) / grid if L > 1 else np.array([])
        br.append(np.concatenate([[0.0], pts, [1.0]]))
    return dict(n=n, kc=kc, D=D, br=br, Ffun=Ffun, mfun=mfun, grid=grid, m0=m0, jlight=j)

def solve(P, project, u0, sub=100):
    n, kc, D, br = (P['n'], P['kc'], P['D'], P['br'])
    grid = P['grid']
    cols = []
    for c in range(kc):
        for l in range(len(br[c]) - 1):
            cols.append((c, l))
    npar = len(cols)
    nc = n + npar
    ncol = 1 + nc
    S = n + npar + n
    Y = np.zeros((S, ncol))
    Y[:n, 0] = P['m0'] * u0
    Ffun, mfun = (P['Ffun'], P['mfun'])
    th_f = np.linspace(0, 1, 20001)
    Phi = np.array([np.trapezoid(Ffun(i - 1, th_f), th_f) for i in range(n)])

    def rhs(t, Y):
        m = np.array([mfun(i, t) for i in range(n)])
        F = np.array([Ffun(i, t) for i in range(n)])
        Fin = np.roll(F, 1)
        q = Y[:n]
        u = q / m[:, None]
        dY = np.zeros_like(Y)
        dq = -(F[:, None] * u)
        for i in range(n):
            dq[i, 1 + i] += Fin[i]
        for k, (c, l) in enumerate(cols):
            if br[c][l] - 1e-12 <= t < br[c][l + 1] - 1e-12 or (l == len(br[c]) - 2 and t >= br[c][l + 1] - 1e-12 and (t <= 1 + 1e-12) and False):
                dq[:, 1 + n + k] -= D[c]
        dY[:n] = dq
        for k, (c, l) in enumerate(cols):
            dY[n + k] = (D[c][:, None] * u).sum(axis=0) if br[c][l] - 1e-12 <= t < br[c][l + 1] - 1e-12 else 0.0
        dY[n + npar:] = Fin[:, None] * np.roll(u, 1, axis=0)
        return dY
    events = {}
    for c in range(kc):
        for l in range(1, len(br[c]) - 1):
            events.setdefault(int(round(br[c][l] * grid)), []).append(c)
    h = 1.0 / grid / sub
    t = 0.0
    for s in range(grid):
        for r in range(sub):

            def f(tt, YY, s=s):
                return rhs(s / grid + 0.5 * h * 0 + (tt - s / grid) * 0 + min(max(tt - s / grid, 0), 1.0 / grid - 1e-09), YY)
            tt = s / grid + r * h
            k1 = f(tt, Y)
            k2 = f(tt + h / 2, Y + h / 2 * k1)
            k3 = f(tt + h / 2, Y + h / 2 * k2)
            k4 = f(tt + h, Y + h * k3)
            Y = Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if project and s + 1 in events:
            cs = events[s + 1]
            tn = (s + 1) / grid
            m = np.array([mfun(i, tn) for i in range(n)])
            Dw = D[cs]
            u = Y[:n] / m[:, None]
            lam = np.linalg.lstsq(np.matmul(Dw, Dw.T / m[:, None]), np.matmul(Dw, u), rcond=1e-12)[0]
            u = u - np.matmul(Dw.T / m[:, None], lam) if False else u - np.matmul(Dw.T, lam) / m[:, None]
            Y[:n] = m[:, None] * u
    A = np.zeros((npar + n, nc))
    b = np.zeros(npar + n)
    A[:npar] = Y[n:n + npar, 1:]
    b[:npar] = Y[n:n + npar, 0]
    A[npar:] = np.eye(n, nc) - Y[n + npar:, 1:] / Phi[:, None]
    b[npar:] = -(Y[n + npar:, 0] / Phi)
    return (A, b, Y, cols, npar, Phi)

def run(seed, project, ratio=1000.0, **kw):
    P = build(seed, ratio=ratio, **kw)
    n = P['n']
    rng = np.random.default_rng(seed + 1000)
    u0 = rng.normal(size=n)
    A, b, Y, cols, npar, Phi = solve(P, project, u0)
    x, res, rk, sv = np.linalg.lstsq(A, -b, rcond=1e-11)
    resid = np.linalg.norm(np.matmul(A, x) + b) / max(1.0, np.linalg.norm(b))
    ycomb = Y[:, 0] + np.matmul(Y[:, 1:], x)
    q1 = ycomb[:n]
    m1 = np.array([P['mfun'](i, 1.0) for i in range(n)])
    m0 = P['m0']
    u1 = q1 / m1
    E0 = 0.5 * np.sum(m0 * u0 ** 2)
    E1 = 0.5 * np.sum(m1 * u1 ** 2)
    mom0 = np.sum(m0 * u0)
    mom1 = np.sum(q1)
    A1, b1, Y1, *_ = solve(P, project, np.ones(n))
    x1 = np.linalg.lstsq(A1, -b1, rcond=1e-11)[0]
    q1u = (Y1[:, 0] + np.matmul(Y1[:, 1:], x1))[:n]
    unif = np.max(np.abs(q1u / m1 - 1.0))
    return dict(rank=rk, nc=A.shape[1], neq=A.shape[0], resid=resid, dE=(E1 - E0) / E0, dmom=(mom1 - mom0) / max(1e-30, np.sum(np.abs(m0 * u0))), unif=unif, mratio=float(np.max(m1 / m0)))
if __name__ == '__main__':
    proj = sys.argv[1] == 'WP'
    for seed in range(int(sys.argv[2]), int(sys.argv[3])):
        r = run(seed, proj)
        print(f"{('WP' if proj else 'W')} seed {seed}: 式 {r['neq']} 未知 {r['nc']} 階数 {r['rank']} 残り {r['resid']:.1e} \u3000ΔE/E {r['dE']:+.3f}\u3000運動量の相対のずれ {r['dmom']:.1e}\u3000一様−1 {r['unif']:.1e}\u3000質量比の最大 {r['mratio']:.0f}")
