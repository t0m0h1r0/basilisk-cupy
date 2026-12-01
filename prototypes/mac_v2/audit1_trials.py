"""#319 16.7: the trials of the coupled stage (PR #403), rerunnable: every step's x-uniformity, the outer iterations'
failures, the times, the version.

    python -m prototypes.mac_v2.audit1_trials      # docs/figures/mac_v2_audit1_trials.json
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from prototypes.mac_v2 import audit1 as A

TRIALS = (  # (mode, dt N, viscosity ratio, Anderson, steps)
    ("default", 1.0, 55.0, None, 8), ("coupled", 1.0, 55.0, 5, 8), ("coupled", 1.0, 55.0, 0, 3),
    ("coupled", 0.5, 55.0, 5, 3), ("coupled", 0.29, 55.0, 5, 3), ("coupled", 0.29, 1.0, 5, 3))


def main(out="docs/figures/mac_v2_audit1_trials.json"):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    base = dict(A.COUPLED)
    rows = []
    for mode, dtn, visc, anderson, steps in TRIALS:
        A.COUPLED.clear()
        A.COUPLED.update(base, **({} if anderson is None else {"coupled_anderson": anderson}))
        t0 = time.time()
        r = A.w4_current(mode=mode, visc=visc, dtn=dtn, n=32, t_end=steps * dtn / 32, seed=0.0)
        xu = [x[1] for x in r["series"]]
        rows.append({"mode": mode, "dtn": dtn, "visc": visc, "anderson": anderson, "steps_planned": r["steps_planned"],
                     "steps": r["steps"], "coupled_failures": r["coupled_failures"], "blew": r["blew"],
                     "dt_min": r["dt_min"], "dt_max": r["dt_max"], "seconds": time.time() - t0,
                     "x_uniformity": xu, "x_uniformity_max": max(xu) if xu else None,
                     "over_1e-6": bool(xu and max(xu) > 1e-6)})
        print(rows[-1]["mode"], dtn, visc, anderson, rows[-1]["steps"], rows[-1]["coupled_failures"],
              "%.1fs" % rows[-1]["seconds"], flush=True)
    res = {"commit": commit, "command": "python -m prototypes.mac_v2.audit1_trials", "N": 32, "ratio": 1000.0,
           "position": "face", "seed": 0.0, "coupled": base, "trials": rows}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
