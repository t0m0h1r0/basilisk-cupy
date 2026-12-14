"""S-β2：源の成分の固有位相への依り方：累積 F(x) = Σ_{|φ_k| ≤ x} |c_k|² の冪（F ∝ x^{1−a}：密度 ρ(φ) ∝ |φ|^{−a}）。累積 ‖e_m‖² ∼ ∫ρ(φ) sin²(mφ/2)/sin²(φ/2) dφ ∼ m^{1+a}（a < 1）。"""
import sys, numpy as np, scipy.linalg as sl, os
for N in (128, 256, 512):
    for kind in ("S6", "N6"):
        f = 's68_out/psi_%s_%d_0.5.npz' % (kind, N)
        if not os.path.exists(f): continue
        z = np.load(f); Psi, g, mu0 = z['Psi'], z['g'], z['mu0']; sm = np.sqrt(mu0)
        Q = sm[:, None] * Psi / sm[None, :]; T, Zs = sl.schur(Q.astype(complex), output='complex'); phi = np.abs(np.angle(np.diag(T)))
        c2 = np.abs(Zs.conj().T @ (sm * g)) ** 2; o = np.argsort(phi); P, C = phi[o], np.cumsum(c2[o])
        xs = np.array([2e-3, 5e-3, 1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5]); F = np.array([C[P <= x][-1] if (P <= x).any() else 0.0 for x in xs])
        ok = F > 0; sl_ = np.polyfit(np.log(xs[ok][-5:]), np.log(F[ok][-5:]), 1)[0] if ok.sum() >= 3 else float('nan')
        print("%s N=%d：F(x)（x = 2e-3,5e-3,1e-2,2e-2,5e-2,0.1,0.2,0.5）= %s｜x ∈ [1e-2, 0.5] の冪 %.2f（→ a = 1 − 冪 = %.2f、予想される累積の冪 (1+a)/2 = %.2f）" % (
            kind, N, " ".join("%.1e" % v for v in F), sl_, 1 - sl_, (2 - sl_) / 2))
