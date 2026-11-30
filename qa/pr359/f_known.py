"""E: same_point_errors with (i) exact fields on both sides, both flows; (ii) a known error: prototype = exact + 2 d,
current = exact + d (d constant in x, per component) -> every ratio must be 2."""
import sys, os, tempfile
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1 import controls as K, v1
d = tempfile.mkdtemp(); K.FIELDS = d; v1.CURRENT_FIELDS = d
for flow, nu in (("box", 0.18), ("mix", 0.05)):
    for n in (64, 128):
        dt, t = 1 / 1024, 0.5
        c = "D" if flow == "box" else "C"
        K.RUNS.clear(); k = K.key("V1", c, nu, n, dt); K.RUNS[k] = {"steps": 1}
        u, v = v1._exact(flow, n, nu, t)
        ue, ve = v1._exact_cells(flow, nu, n, t)
        cfl = dt * (4 if flow == "box" else 2) * n
        name = "case-%s_cfl-%s_n-%d_nu-%s.npz" % (flow, repr(cfl) if cfl != int(cfl) else cfl, n, nu)
        for label, a in (("exact", 0.0), ("known", 1e-3)):
            np.savez_compressed(K._path(k), key=np.array(k), **{"u_t%g" % t: u + 2 * a, "v_t%g" % t: v + 2 * a})
            np.savez_compressed(os.path.join(d, name), **{"t%g" % t: np.stack([ue + a, ve + a])})
            r = v1.same_point_errors(flow, nu, n, dt, t)
            if label == "exact":
                print(flow, n, label, {w: ("%.1e" % r[w]["prototype"]["max"], "%.1e" % r[w]["current"]["max"]) for w in ("cell", "face")})
            else:
                print(flow, n, label, {w: ("%.6f" % r[w]["ratio_max"], "%.6f" % r[w]["ratio_L2"]) for w in ("cell", "face")})
