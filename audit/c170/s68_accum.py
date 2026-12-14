"""S-β1：累積の最大のノルム sup_{m ≤ N} ‖Σ_{k<m} Ψ^k g‖ の h・m への依り方（動く枠・位相 0.5）、‖Ψ^k‖ の育ち。"""
import numpy as np, os
rows = {}
for kind in ("S6", "N6"):
    for N in (128, 256, 512):
        f = 's68_out/psi_%s_%d_0.5.npz' % (kind, N)
        if not os.path.exists(f): continue
        z = np.load(f); Psi, g, ustar, mu0 = z['Psi'], z['g'], z['ustar'], z['mu0']
        e = np.zeros(N); P = np.eye(N); Li, L2, M2 = [], [], []; pn = []
        for m in range(1, N + 1):
            e = Psi @ e + g; Li.append(np.abs(e).max()); M2.append(np.linalg.norm(np.sqrt(mu0) * e) / np.linalg.norm(np.sqrt(mu0) * ustar))
            P = Psi @ P
            if m in (1, 2, 4, 8, 16, 32, 64, 128, 256): pn.append((m, np.linalg.norm(P, np.inf), np.linalg.norm(P, 2)))
        Li, M2 = np.array(Li), np.array(M2); ms = np.arange(1, N + 1)
        lo = ms >= N // 4
        a_li = np.polyfit(np.log(ms[lo]), np.log(Li[lo]), 1)[0]; a_m2 = np.polyfit(np.log(ms[lo]), np.log(M2[lo]), 1)[0]
        ev = np.linalg.eigvals(Psi); near = np.sort(np.abs(ev))[::-1][:3]
        rows[(kind, N)] = (Li, M2)
        print("%s N=%d：‖g‖∞ %.3e｜sup_m L∞ %.3e（m=N で %.3e）・質量 %.3e｜m ∈ [N/4,N] の冪：L∞ %.2f・質量 %.2f｜‖Ψ^k‖∞,2（k=%s）：%s｜|λ| 上位 %s" % (
            kind, N, abs(g).max(), Li.max(), Li[-1], M2.max(), a_li, a_m2, "1,2,4,…", " ".join("%d:%.2f/%.2f" % p for p in pn if p[0] in (1, 8, 32, 128, 256)), np.round(near, 6)))
for kind in ("S6", "N6"):
    if (kind, 128) in rows and (kind, 256) in rows:
        for nm, i in (("L∞", 0), ("質量", 1)):
            a, b = rows[(kind, 128)][i], rows[(kind, 256)][i]
            for t in (0.125, 0.25, 0.5, 1.0):
                print("%s %s：t=%g で h=1/128 → 1/256 の次数 %.2f" % (kind, nm, t, np.log2(a[int(128 * t) - 1] / b[int(256 * t) - 1])))
