"""ノート133 の V0-1 の実際の κ（Δt の立ち上がり）での、反復の写像の半径（ライブラリの作用素、素朴と PC-1）。
  PYTHONPATH=. python audit/v0/actual_kappa.py"""
import importlib.util
import warnings

import numpy as np

warnings.filterwarnings("ignore")
s = importlib.util.spec_from_file_location("p", "audit/v0/pc1_library.py")
p = importlib.util.module_from_spec(s)
s.loader.exec_module(p)
f = np.ones((32, 32))
print("uniform box N 32, library viscous operator: kappa, plain radius, PC-1 radius")
for k in (0.1, 0.5, 0.9, 1.6, 5.8, 20.0, 36.4, 64.0):
    r = p.radius(32, f, k)
    print("  kappa %-5g plain %.3f   PC-1 %.3f" % (k, r[0], r[1]), flush=True)
