"""S-β1 の既知の答えの行：e_m = Σ_{k<m} Ψ^k g が、s64 の記録（run.json：L∞・質量のノルム）を再現するか。"""
import json, sys, numpy as np
r = json.load(open('s64_out/run.json'))
for kind in ("S6", "N6"):
    for N in (128, 256, 512):
        try: z = np.load('s68_out/psi_%s_%d_0.5.npz' % (kind, N))
        except FileNotFoundError: continue
        Psi, g, ustar, mu0 = z['Psi'], z['g'], z['ustar'], z['mu0']
        e = np.zeros(N); out = []
        for m in range(1, N + 1):
            e = Psi @ e + g
            if m in (N // 8, N // 4, N // 2, N):
                t = m / N; rec = r["%s|%d|0.5" % (kind, N)][str(t)]
                linf = np.abs(e).max(); mass = np.linalg.norm(np.sqrt(mu0) * e) / np.linalg.norm(np.sqrt(mu0) * ustar)
                out.append("t=%g L∞ %.4e（記録 %.4e、相対差 %.1e）質量 %.4e（記録 %.4e、相対差 %.1e）" % (t, linf, rec["linf"], abs(linf / rec["linf"] - 1), mass, rec["mass"], abs(mass / rec["mass"] - 1)))
        print(kind, N); print("  " + "\n  ".join(out))
