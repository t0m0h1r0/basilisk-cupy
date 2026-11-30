"""E: feed v1.same_point_errors with fields that are EXACT on both sides (current = exact cell averages, prototype =
exact face values): whatever error it reports is representation error, not scheme error."""
import json, sys, os, tempfile
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1 import controls as K, v1
from cases.r0_box_exact import cell_averages
pub = json.load(open("docs/figures/mac_v1_main_read.json"))["F_same_points"]
d = tempfile.mkdtemp(); K.FIELDS = d; v1.CURRENT_FIELDS = d
for nu in (0.05, 0.18):
    for n in (64, 128):
        dt, t = 1 / 1024, 0.5
        K.RUNS.clear(); k = K.key("V1", "D", nu, n, dt)
        u, w = v1._exact("box", n, nu, t)
        np.savez_compressed(K._path(k), key=np.array(k), **{"u_t%g" % t: u, "v_t%g" % t: w}); K.RUNS[k] = {"steps": 1}
        ue, ve = cell_averages(n, t)
        cfl = dt * 4 * n
        np.savez_compressed(os.path.join(d, "case-box_cfl-%s_n-%d_nu-%s.npz" % (repr(cfl) if cfl != int(cfl) else cfl, n, nu)), **{"t%g" % t: np.stack([ue, ve])})
        r = v1.same_point_errors("box", nu, n, dt, t)
        p = pub["box|nu=%g|n=%d|dt=1/1024|t=0.5" % (nu, n)]
        for where in ("cell", "face"):
            e, m = r[where], p[where]
            print("nu %-4g N %-3d %-4s  exact fields: current %.2e prototype %.2e ratio %.2f | published errors: current %.2e prototype %.2e ratio %.2f" % (nu, n, where, e["current"]["max"], e["prototype"]["max"], e["ratio_max"], m["current"]["max"], m["prototype"]["max"], m["ratio_max"]))
