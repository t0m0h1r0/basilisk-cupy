"""模型の解を npz に保存する（scipy のある環境で）。  python audit/d240v3/export.py <npz>"""
import importlib.util
import sys

import numpy as np

s = importlib.util.spec_from_file_location("m", "design/checks/240_steady_projection.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
out = {}
for n in (32, 64):
    for nu in (0.1, 4.0):
        for cfl in (0.5, 0.125, 1 / 64):
            u, v, p = m.steady(n, nu, cfl / n)
            key = "%g_%d_%g" % (nu, n, cfl)
            out["u_" + key], out["v_" + key], out["p_" + key] = u, v, p
np.savez(sys.argv[1], **out)
