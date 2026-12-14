"""窓の行を 2 次式まで厳密にした時の、sym(K) の 2 次形式 G（y, y² の張る面）の固有値（s56_quad.py の続き。セル単位）。G11 ＝ γ。G ⪯ 0 が、(iii) の必要条件。"""
import numpy as np, sys
import s55_dist as D
for rho in (1000.0, 10.0):
    D.RHO_H = rho
    for N, phi in ((64, 0.5), (128, 0.5), (64, 0.2)):
        for t in (0.0123, 0.0157, 0.0190):
            m = D.Model(N, phi, '4pt', wwin=3.0)
            T, mex = m.Tbase(t); Kb = T - 0.5 * np.diag(mex); mu, dmu = m.mass(t), m.dmass(t); S = 0.5 * (Kb + Kb.T)
            for edge in (0, 1):
                xe = m.edges(t)[edge]; W, d = m.window(xe); h = m.h; yc = d / h; Nw = S[np.ix_(W, W)]
                def qv(mm):
                    ym = yc ** mm; tgt = 0.5 * dmu * ym - (mm * D.U / h * mu * yc ** (mm - 1) if mm >= 1 else 0.0)
                    return (tgt - Kb @ ym)[W]
                V = [yc[W], yc[W] ** 2]; Qv = [qv(1), qv(2)]
                G = np.array([[V[a] @ Nw @ V[b] + 0.5 * (V[a] @ Qv[b] + V[b] @ Qv[a]) for b in range(2)] for a in range(2)]); sc = rho * D.U
                ev = np.linalg.eigvalsh(G) / sc
                print("ρ=%g N=%d φ=%.1f t=%.4f 縁 %s：G/(ρU)=[[%+.2e %+.2e][%+.2e %+.2e]] 固有値/(ρU)=%s 最大 %s" % (rho, N, phi, t, '後' if edge == 0 else '前', G[0, 0] / sc, G[0, 1] / sc, G[1, 0] / sc, G[1, 1] / sc, np.round(ev, 5), "正" if ev.max() > 1e-12 else "≤0"))
