"""#180 G2a (F 7347298358, the user's instruction 29; the time gate of #496 / #498 merged): T2 (and T3, the record row) of
P1c run again through the stage-1 gate, WITH one set of tool controls on the same path. The fixing commit of the rerun;
the controls are A's proposal to be decided by C / E before the run (F). Lines and words of the spec #493 5.4 unchanged.

Rows (P1c with K-A, the time gate inside every reading: prototypes.time_alignment.classify_checked with the group built
from each run's own time_record):
  T2, T3  as prototypes/mac_v3/v5c_t23_aligned.py (Y5 moving; N = 32, 64; dt = T / (m0 2^k), m0 = 148; floors k = 3 at
          tol / 10): 20 runs.
  (C on #499, before the run: PC's expectation "(0) or (a)" -- V-5b / P1c's "無い"; NC1 at N = 16; NC2 with floors.)
  PC      the POSITIVE control -- an answer known to be second order in time: Y5's drive with the interface STILL
          (U = 0), density ratio 1, uniform viscosity (no advection: the viscous SDIRK2 and the projection only);
          aligned, m0 = 4 ceil(ceil(T / (0.125/32)) / 4) (a multiple of 4: the T/4, T/2 samples align); N = 32, 64,
          k = 0..3 + floors: 10 runs. Expected word "(0)" or "(a)" (C: the discrete advection of the shear is not exactly
          0; a small h^p term in dt appears, C measured slope ~2.9 in h: "(a) hΔt 型").
  NC1     the NEGATIVE control of the time: T2's configuration with the OLD ceil steps (y5_run without n_steps;
          dt = (0.125/32) / 2^k), N = 16, k = 0..3: 4 runs. Its group (from the time_record) must be INVALID.
  NC2     the NEGATIVE control of the type: K-A on the single-phase T1, path (ii) (the known dt type, V-5b: (b), a = 2.51),
          y0.y011_run(time_record=True), N = 64, 128, dt = T/64 / 2^k: 8 runs + floors k = 3 at tol 1e-13: 2 runs. Expected: the gate OK and "(b) Δt 型".
Reading (fixed; E's condition on #499): the controls are RUN and read first, as their own stage -- PC "(0)" or "(a)", NC1
  "INVALID", NC2 "(b)…"; all three as expected -> T2 / T3 are run and their words read (v5c_t23_aligned.read's);
  otherwise T2 / T3 are NOT run: "対照が外れた（<which>）：T2・T3 は流さない".
PC's expectation, the reason (E's condition): with U = 0 and density ratio 1 there is no transport (the interface and
  the density do not move; the velocity is parallel to the layer, so the advection is expected to vanish -- A's reading,
  not checked on the discrete operators) -- then the step is the predictor and the two SDIRK2 corrections of a linear
  viscous Stokes problem on a fixed configuration, expected second order in time (the same structure as the single-phase
  V-1 rows, which read "時間 2 次"). Not measured on this configuration before: if PC is not "(0)", the gate, the reading
  or this expectation is suspected, and T2 / T3 are not run.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from prototypes.mac_v3 import v5b_run as R
from prototypes.mac_v3 import v5c_t23_aligned as A

DTREF = 0.125 / 32


def pc_period():
    from cases.r0_shear import MU, Shear
    return Shear(n=(1, 2), U=(0.0, 0.0), rho=(1.0, 1.0), mu=(MU[0], MU[0])).period()


def pc_m0():
    return 4 * int(math.ceil(math.ceil(pc_period() / DTREF) / 4))


def runs():
    out = [("PC", n, k, 1e-10) for n in (32, 64) for k in range(4)] + [("PC", n, 3, 1e-11) for n in (32, 64)]
    out += [("NC1", 16, k, 1e-10) for k in range(4)]                       # C on #499: N = 16 suffices (the cost)
    out += [("NC2", n, k, 1e-12) for n in (64, 128) for k in range(4)] + [("NC2", n, 3, 1e-13) for n in (64, 128)]
    return out


def _name(r):
    return "%s_n%d_k%d_tol%g" % r


def _do(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    import time
    outdir, r = a
    p = os.path.join(outdir, _name(r))
    if os.path.exists(p + ".npz"):
        return p
    row, n, k, tol = r
    t0 = time.time()
    if row == "NC2":
        from prototypes.mac_v3.y0 import y011_run
        with default_ka():
            u, v, tr = y011_run(0.25 / 64 / 2 ** k, n=n, nu=0.0, T=0.25, path="ii", tol=tol, time_record=True)
        f, status = np.ones((n, n)), "DONE"
    else:
        from prototypes.mac_v3.stage1 import y5_run
        with default_ka(), default_form("P1c"):
            if row == "PC":
                rec = y5_run(n=n, translate=False, ratio=1.0, uniform_mu=True, tol=tol, keep_fields=True,
                             n_steps=pc_m0() * 2 ** k)
            else:
                rec = y5_run(n=n, translate=True, uniform_mu=True, tol=tol, keep_fields=True, dtn=DTREF / 2 ** k * n)
        status, tr = rec["status"], rec.get("time_record")
        f, u, v = rec["fields"] if "fields" in rec else (np.zeros((n, n)),) * 3
    np.savez(p + ".tmp.npz", f=f, u=u, v=v, status=status, time_record=json.dumps(tr))
    os.replace(p + ".tmp.npz", p + ".npz")
    print("run=%s %s %.0fs" % (_name(r), status, time.time() - t0), flush=True)
    return p


def _load(outdir, r):
    z = np.load(os.path.join(outdir, _name(r) + ".npz"))
    return {"q": np.concatenate([z["u"].ravel(), z["v"].ravel()]), "status": str(z["status"]),
            "time_record": json.loads(str(z["time_record"]))}


def read_controls(outdir):
    from prototypes.time_alignment import check_time_alignment, classify_checked, group_from_records
    dc = R._dc()
    out = {}
    for row, ns, tgt in (("PC", (32, 64), None), ("NC2", (64, 128), 0.25)):
        S = {n: [_load(outdir, (row, n, k, 1e-10 if row == "PC" else 1e-12)) for k in range(4)] for n in ns}
        Fl = {n: _load(outdir, (row, n, 3, 1e-11 if row == "PC" else 1e-13)) for n in ns}   # NC2's floors (C)
        fl = [dc.noise_floor(S[n][3]["q"], Fl[n]["q"]) for n in ns]
        tr0 = S[ns[0]][0]["time_record"]
        tg = {"t_end": tr0["t_end_target"], "t_measure": tr0.get("t_measure_target", [])}
        c = classify_checked([x["q"] for x in S[ns[0]]], [x["q"] for x in S[ns[1]]], tr0["dt"],
                             group_from_records(S[ns[0]]), group_from_records(S[ns[1]]), tg, floors=fl, kind="max")
        out[row] = {"word": c["word"], "s": c.get("s"), "time_check": c["time_check"]["status"]}
    S = [_load(outdir, ("NC1", 16, k, 1e-10)) for k in range(4)]
    tr0 = S[0]["time_record"]
    chk = check_time_alignment(group_from_records(S), {"t_end": tr0["t_end_target"],
                                                       "t_measure": tr0.get("t_measure_target", [])})
    out["NC1"] = {"status": chk["status"], "max_mismatch": chk["max_mismatch"]}
    ok = {"PC": R._regword({"word": out["PC"]["word"], "coarse": None, "fine": None}) == "無い",   # (0) or (a): C on #499
          "NC1": out["NC1"]["status"] == "INVALID",
          "NC2": out["NC2"]["word"].startswith("(b)")}
    out["as_expected"] = ok
    return out


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    jobs = sorted([(outdir, r) for r in runs()], key=lambda a: -(a[1][1] ** 2) * 2 ** a[1][2])
    jobs_t = sorted([(outdir, r) for r in A.runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4])
    # E's condition on #499: the controls FIRST (PC its own stage); T2 / T3 are run only if all three are as expected
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        list(ex.map(_do, jobs))
    res = {"controls": read_controls(outdir)}
    bad = [k for k, v in res["controls"]["as_expected"].items() if not v]
    if bad:
        res["word"] = "対照が外れた（%s）：T2・T3 は流さない" % "・".join(bad)
    else:
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
            list(ex.map(A._do, jobs_t))
        res.update(A.read(outdir))
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: (v.get("word") if isinstance(v, dict) else v) for k, v in res.items()},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
