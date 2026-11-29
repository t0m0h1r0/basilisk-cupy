"""監修：S1 の定常の不動点は、予測の移流 A_c と輸送の移流が同じ離散作用素の場合にしか Δt に依らないことの確認。
予測の移流だけを (1 + eps) 倍した S1（模型の他の部分は design/checks/240_stage_stokes と同じ）の定常解の誤差。
usage: OMP_NUM_THREADS=1 python -u audit/d240/predictor_mismatch.py"""
import importlib.util
import os

import numpy as np
from scipy.optimize import root

_p = os.path.join(os.path.dirname(__file__), "..", "..", "design", "checks", "240_stage_stokes.py")
_s = importlib.util.spec_from_file_location("v240", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

M = m.v214.model(adv=0.3)
n, P, V = M["n"], M["P"], M["V"] * 0.2
F0 = np.random.default_rng(7).standard_normal(n)
B = lambda c, q: np.einsum("ijk,j,k->i", M["T"], c, q)
S = m.Stage(M, 0.2)


def step(u, dt, eps):
    U, _ = S.coupled(u + 0.5 * dt * ((1 + eps) * B(u, u) + F0), 0.5 * dt)
    a = B(U, U) + F0
    U1, _ = S.coupled(u + m.GAM * dt * a, m.GAM * dt)
    k1 = (U1 - u) / (m.GAM * dt)
    return S.coupled(u + (1 - m.GAM) * dt * k1 + m.GAM * dt * a, m.GAM * dt)[0]


ue = root(lambda u: step(u, 1e-3, 0.0) - u, np.linalg.lstsq(np.vstack([P @ V, np.eye(n) - P]),
                                                            np.concatenate([-P @ F0, np.zeros(n)]), rcond=None)[0],
          tol=1e-14).x
assert np.abs(P @ (B(ue, ue) + V @ ue + F0)).max() < 1e-8
for eps in (0.0, 0.01, 0.1):
    e = []
    for dt in (0.04, 0.02, 0.01, 0.005):
        x = root(lambda u: step(u, dt, eps) - u, ue, tol=1e-14).x
        e.append(np.abs(x - ue).max() / np.abs(ue).max())
    print("predictor advection x (1 + %g): steady error for dt = 0.04 .. 0.005: %s" % (eps, " ".join("%.1e" % v for v in e)))
