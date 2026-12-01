"""#319 V-1b (design/319 15): the prototype's runs on E-7 (design/319 15.4's list, fixed before the measurement).

  P1    S1 (sdirk2, advection), the force at the face centres, N = 64, 128, dt 1/1024 .. 1/16384      2 x 2 x 5 = 20
  P2    the same, N = 32, dt 1/8192, 1/16384                                                         2 x 2     = 4
  P3    the force averaged along the faces (15.3), N = 32, 64, 128, dt 1/16384                       3 x 2     = 6
  K2'   V-1's K2 switch (backward Euler, no advection: controls.groups' K2a), N = 64, 128, P1's dts   2 x 2 x 5 = 20
  floor N = 64, 128, dt 1/16384: the tolerance 1e-13 (4) and the rounding runs psi x (1 +- 2^-50) (8)        12
                                                                                                   total 62
(the rounding floor is the larger of the two, as V-1's 10.13 / 11.11: PR #397 C's minor 1 -- 4 runs more than 15.4's
table, which counted one side)
nu = 0.05, 0.18; the fields at t = 0.5, 1. The current's 48 runs (C1): ``python -m cases.r0t_v1_b V1b-C1``.

    python -m prototypes.mac_v1.v1b_w0                  # W0, the gate (before any run)
    python -m prototypes.mac_v1.v1b run [--np 8]        # records docs/figures/mac_v1b.json, fields MAC_V1_FIELDS
"""

from __future__ import annotations

import json
import os
import sys

from prototypes.mac_v1 import controls as K

RECORDS = str(K.ROOT / "docs" / "figures" / "mac_v1b.json")
S1 = dict(scheme="sdirk2", advect=True)
NU = (0.05, 0.18)
DTS = tuple(1.0 / 2 ** k for k in range(10, 15))
TIMES = (0.5, 1.0)


def jobs():
    J = []

    def add(control, flow, nu, n, dt, kw, tol=1e-12):
        conf = "E7f" if flow == "box7f" else "E7"
        J.append(dict(key=K.key(control, conf, nu, n, dt), conf=conf, flow=flow, nu=nu, n=n, dt=dt, times=TIMES,
                      tol=tol, kw=kw))
    for nu in NU:
        for n in (64, 128):
            for dt in DTS:
                add("P1", "box7", nu, n, dt, dict(S1))
                add("K2p", "box7", nu, n, dt, dict(scheme="be", advect=False))
            add("F13", "box7", nu, n, DTS[-1], dict(S1), tol=1e-13)
            add("Fr1", "box7", nu, n, DTS[-1], dict(S1, scale=1 + K.ETA))
            add("Fr2", "box7", nu, n, DTS[-1], dict(S1, scale=1 - K.ETA))     # PR #397 C / E: 1 +- 2^-50, the larger
        for dt in DTS[-2:]:
            add("P2", "box7", nu, 32, dt, dict(S1))
        for n in (32, 64, 128):
            add("P3", "box7f", nu, n, DTS[-1], dict(S1))
    J.sort(key=lambda j: -(j["n"] ** 3) / j["dt"])
    return J


def run(np_=8):
    import multiprocessing as mp

    done = json.load(open(RECORDS)) if os.path.exists(RECORDS) else {"meta": K._meta(), "runs": {}}
    todo = [j for j in jobs() if j["key"] not in done["runs"]]
    print("jobs to run: %d (done %d)" % (len(todo), len(done["runs"])), flush=True)
    with mp.get_context("spawn").Pool(np_) as pool:
        for r in pool.imap_unordered(K.run_job, todo):
            done["runs"][r["key"]] = r
            with open(RECORDS + ".tmp", "w") as fh:
                json.dump(done, fh, indent=1, default=float)
            os.replace(RECORDS + ".tmp", RECORDS)
            print("done %s %s %.0fs" % (r["key"], r.get("error") or "div %.1e it %s" % (
                r["divergence_max"], r["stage_iterations_max"]), r["seconds"]), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run(int(sys.argv[sys.argv.index("--np") + 1]) if "--np" in sys.argv else 8)
