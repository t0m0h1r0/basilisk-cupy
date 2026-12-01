"""#268 H2 (audit, docs/notes/160): scheme (a) -- D fixed, only the face gradient raised: the norm of the projection in the
mass inner product. Run: python docs/checks/268_h2_oblique.py   (numpy only, a few minutes)"""
import numpy as np

def op1(n, kind):                      # cells -> faces (face i between cells i-1 and i), unit h
    I = np.eye(n); S = lambda k: np.roll(I, k, 0)
    G2 = I - np.roll(I, 1, 1)
    def diff(a, b):                    # p[i + a] - p[i + b]
        return np.roll(I, a, 1) - np.roll(I, b, 1)
    if kind == "g2":
        return diff(0, -1)
    if kind == "g4":
        return 9 / 8 * diff(0, -1) - 1 / 24 * diff(1, -2)
    if kind == "compact6":
        al, a, b = 9 / 62, 63 / 62, 17 / 62
        A = I + al * (np.roll(I, 1, 1) + np.roll(I, -1, 1))
        return np.linalg.solve(A, a * diff(0, -1) + b / 3 * diff(1, -2))

def build(n, kind, ratio, shape):
    x = (np.arange(n) + 0.5) / n; X, Y = np.meshgrid(x, x, indexing="ij")
    if shape == "uniform":
        rho = np.ones((n, n))
    elif shape == "aligned":
        rho = np.where((Y > 0.25) & (Y < 0.75), ratio, 1.0)
    else:
        rho = np.where(np.cos(2 * np.pi * (X + 2 * Y)) > 0, ratio, 1.0)
    rx = 0.5 * (rho + np.roll(rho, 1, 0)); ry = 0.5 * (rho + np.roll(rho, 1, 1))
    I = np.eye(n)
    Gx = np.kron(op1(n, kind), I); Gy = np.kron(I, op1(n, kind))
    D = np.hstack([-np.kron(op1(n, "g2").T, I), -np.kron(I, op1(n, "g2").T)])
    M = np.concatenate([rx.ravel(), ry.ravel()])
    G = np.vstack([Gx, Gy]) / M[:, None]
    P = np.eye(2 * n * n) - G @ np.linalg.pinv(D @ G, rcond=1e-11) @ D
    sq = np.sqrt(M)
    B = (sq[:, None] * P) / sq[None, :]
    mom = np.abs((M[: n * n] @ (G[: n * n]))).max()          # x momentum given by the pressure force, per unit p
    return np.linalg.norm(B, 2), np.abs(D @ P).max(), np.abs(P @ P - P).max(), mom

for n in (16, 24):
    for shape, ratio in (("uniform", 1), ("aligned", 1000), ("oblique", 10), ("oblique", 1000)):
        for kind in ("g2", "g4", "compact6"):
            nrm, dp, idem, mom = build(n, kind, ratio, shape)
            print(f"n={n} {shape:8s} ratio={ratio:5d} {kind:8s} |P|_M = {nrm:10.4f}  |DP| {dp:.1e}  |PP-P| {idem:.1e}  x-momentum/p {mom:.1e}", flush=True)
for ratio in (10, 100, 1000, 1e4):
    print(f"n=16 oblique ratio={ratio:g}", {k: round(float(build(16, k, ratio, "oblique")[0]), 4) for k in ("g4", "compact6")}, flush=True)
