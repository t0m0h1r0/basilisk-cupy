"""E: how much of the "cell centre" comparison is the difference between the exact cell average and the exact centre
value (the current scheme's state is compared with cell averages in note 141 and in F)."""
import json, sys, os, collections
sys.path.insert(0, os.getcwd())
import numpy as np
from cases.r0_box_exact import cell_averages, velocity
from cases.r0p1_unsteady_viscous import BOOST, exact_cells, mix
o = json.load(open("docs/figures/mac_v1_main_read.json"))
tab = collections.defaultdict(list)
for k, v in o["F_same_points"].items():
    flow, nu, n, dt, t = k.split("|"); nu = float(nu[3:]); n = int(n[2:]); t = float(t[2:])
    x = (np.arange(n) + 0.5) / n; X, Y = np.meshgrid(x, x, indexing="ij")
    if flow == "box":
        pu, pv = velocity(X, Y, t); au, av = cell_averages(n, t)
        m = np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y)) >= 0.125; q = "max"
    else:
        _, fu, fv, _, _ = mix(nu, BOOST); pu, pv = fu(X, Y, t) + 0 * X, fv(X, Y, t) + 0 * X; au, av = exact_cells("mix", n, t, nu, BOOST)
        m = np.ones((n, n), bool); q = "L2"
    d = np.concatenate([(au - pu)[m], (av - pv)[m]])
    rep = np.abs(d).max() if q == "max" else np.sqrt((d ** 2).mean())
    old = o["F"][k]["current"][q]; new = v["cell"]["current"][q]
    # the current error against its own quantity (cell averages) is F's "current"; the prototype against cell averages:
    tab[(flow, nu, n)].append((rep / old, new / old, v["cell"]["ratio_" + q], o["F"][k]["ratio"]))
for k, v in sorted(tab.items()):
    a = np.array(v)
    print("%s nu=%-4g n=%-3d |avg - point| / current error %.2f..%.2f ; current error (vs point)/(vs average) %.2f..%.2f ; cell ratio %.2f..%.2f ; original F %.2f..%.2f" % (*k, a[:,0].min(), a[:,0].max(), a[:,1].min(), a[:,1].max(), a[:,2].min(), a[:,2].max(), a[:,3].min(), a[:,3].max()))
