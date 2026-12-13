import sys, numpy as np
root_arg = sys.argv[1]
import s45_ploc_vs_wp as S
B = S.M177.get_a(1000.0, 0.25, 0.0)
ths = S.mod.sp(B, 0, 'A1', None)
T0 = S.mod.loc_gen(B, 0, ths, 2)
z = np.random.default_rng(7).normal(size=B.Z.shape[1])
u0 = np.matmul(B.Z, z)
for ns in (20, 40, 80, 160):
    T1, res, npar = S.wp_step(B, 0, ths, 2, nsub=ns)
    print(f'nsub={ns}: Ploc と WP の u1 の相対差 {np.linalg.norm(np.matmul(T0, u0) - np.matmul(T1, u0)) / np.linalg.norm(np.matmul(T0, u0)):.2e}、連立の残り {res:.1e}')
