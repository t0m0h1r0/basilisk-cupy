"""#343 G6 (the user's check 26, F 12-02 09:25): the whole-domain L1, L2 and max error columns for the (Gb) runs of the
fixed G6 script. The fixed script (g6_coupling.py at e29b3e8) keeps the max and L1 but not L2 nor the fields, so the
same runs are run again with THE SAME functions (g6_coupling.run_err, unchanged) and the three columns recorded. No new
run, no new word. L1 = mean |e|, L2 = sqrt(mean e^2), max = max |e| over all control volumes (the uniform grid's
volumes: the plain means, as the fixed script's L1).
"""

from __future__ import annotations

import json
import sys

import numpy as np

from prototypes.h1 import g6_coupling as G


def main(argv):
    checks, out = argv[0], argv[1]
    G.load(checks)
    res = {"source": "g6_coupling.run_err at e29b3e8 (unchanged)"}
    for kb in G.BANDS:
        for k in G.KS:
            for r in (1e3, 1e6):
                rows = {}
                for n in G.NS:
                    e, _ = G.run_err(n, r, kb, k)
                    rows[n] = {"L1": float(e.mean()), "L2": float(np.sqrt((e ** 2).mean())), "max": float(e.max())}
                ords = {q: [float(np.log2(rows[G.NS[i]][q] / rows[G.NS[i + 1]][q])) for i in range(len(G.NS) - 1)]
                        for q in ("L1", "L2", "max")}
                res["%s|%d|%g" % (kb, k, r)] = {"rows": rows, "orders": ords}
                print("done %s %d %g" % (kb, k, r), flush=True)
    json.dump(res, open(out, "w"), ensure_ascii=False)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
