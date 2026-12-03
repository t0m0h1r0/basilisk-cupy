"""#145 F 7363795510 (G7, a diagnosis within the cap): the boundary between density ratio 1e3 (P1c stable, V-5a E4 (i))
and 1e6 (STOPPED at step 339, #530). The same configuration as E4 (i): stage1.y7_run (Y7, N = 64, dt = 0.25 h,
1024 steps, disturbances L and S), density ratios 1e4 and 1e5, P1c (default_ka + default_form("P1c")) and, to compare,
K-A's plain form (default_ka only, as K0-6) -- 8 runs.

The prediction (fixed before the run; one-sided; D's #482 comment 7363844091, quoted in #518 37 (2)(ii) at head 00d85a8
as "as it was given, not re-read"), for P1c:
  1e4: does not stop within the 1024 steps.               miss: it stops within the 1024 steps.
  1e5: if it stops, not before about step 1000.            miss: it stops before step 900.
  The second prediction (D's #518 comment 7366592436, its last part; F 2026-12-03: copy it here), P1c, disturbance L:
  r_max >= 1.7 (1e4), r_max >= 180 (1e5) (a tenth of the linear r(1) = 17.2, 1.79e3).  miss: below it.
  (No prediction for K-A's plain form, for the disturbance S's r_max, or for the stop from the second one.)
Reading (fixed): per run, the gate first -- the dossier (time: the steps run x dt; scheme: carry KA, the form P1c / not
P1c as the row says), and the status one of DONE / STOPPED; else 確かめられない. Then the row:
  P1c 1e4: DONE -> 当たり; STOPPED -> 外れ.
  P1c 1e5: DONE, or STOPPED at step >= 900 -> 当たり; STOPPED before step 900 -> 外れ.
  P1c L r_max (second prediction): r_max >= R_LINE[ratio] -> 当たり, else 外れ (a stopped run: r_max up to the stop).
  K-A: recorded only (DONE / STOPPED and the step), no prediction.
A prediction row is read from both disturbances: 当たり only if L and S both hit; 外れ if either misses; else
確かめられない. Recorded beside: the stop step and time, r_max, its time, P (the max of r over each quarter), the
speed ratio inf_ratio_max, r_step1, unperturbed_dev_max (F: the keys D named for the mechanism), margin_min, W_min
(not read).
Usage: python -m prototypes.mac_v3.e4i_boundary <outdir> <out.json>
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings

RATIOS = (1e4, 1e5)
ICS = ("L", "S")
FORMS = ("P1c", "KA")
LINE_1E5 = 900
R_LINE = {1e4: 1.7, 1e5: 180.0}


def jobs():
    return [(form, r, ic) for form in FORMS for r in RATIOS for ic in ICS]


def key(form, r, ic):
    return "%s_r%g_%s" % (form, r, ic)


def run_one(form, ratio, ic):
    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.v5a_p1c import _dossier, capture
    import contextlib
    ctx = default_form("P1c") if form == "P1c" else contextlib.nullcontext()
    with default_ka(), ctx, capture() as cap, warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        r = S.y7_run(ratio=ratio, ic=ic)
    unconv = sum(1 for w in ws if "convergence" in str(w.message) and "not reached" in str(w.message))
    inst = cap.built[-1] if cap.built else None
    st = str(r.get("status"))
    r["dossier"] = _dossier(inst, r.get("steps"), r.get("dt"), {"case": "Y7", "N": 64, "ratio": ratio, "ic": ic},
                            st, st == "DONE", int(r.get("unconverged") or 0) + unconv)
    r["built"] = [type(b).__name__ for b in cap.built]
    return r


def _job(a):
    outdir, form, ratio, ic = a
    p = os.path.join(outdir, key(form, ratio, ic) + ".json")
    t0 = time.time()
    try:
        r = run_one(form, ratio, ic)
    except Exception as exc:                                  # noqa: BLE001 -- recorded
        r = {"status": "CRASHED", "blew": repr(exc)[:300]}
    r = dict(r, form=form, wall_seconds=time.time() - t0)
    with open(p + ".tmp", "w") as fh:
        json.dump(r, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(p + ".tmp", p)
    print("run=%s %s %s %.0fs" % (key(form, ratio, ic), r.get("status"), r.get("blew"), time.time() - t0), flush=True)
    return p


def stop_step(r):
    m = re.match(r"at step (\d+)$", str(r.get("blew") or ""))
    return int(m.group(1)) if m else None


def gate(r, form):
    """The run's own gate: the dossier (time = the steps run x dt, scheme carry KA and the row's form), the status."""
    from prototypes import dossier as DS
    if r is None:
        return "確かめられない（本が無い）"
    if r.get("status") not in ("DONE", "STOPPED"):
        return "確かめられない（本が %s）" % r.get("status")
    if r["status"] == "STOPPED" and stop_step(r) != r.get("steps"):
        return "確かめられない（止まったステップが記録と合わない）"
    if r["status"] == "DONE" and r.get("steps") != r.get("steps_planned"):
        return "確かめられない（ステップ数）"
    d = r.get("dossier") or {}
    # the stop is the measured result (checked above against the step): the dossier gate is asked about time and scheme
    dg = dict(d, convergence=dict(d.get("convergence") or {}, status="DONE", finite=True))
    g = DS.check_dossier([dg], {"t_end": r["steps"] * r["dt"], "t_measure": []},
                         {"free": [], "required": {"scheme.carry": "KA"}})
    if g["status"] != "OK":
        return "確かめられない（門：%s）" % g["status"]
    if (d.get("scheme", {}).get("form") == "P1c") != (form == "P1c"):
        return "確かめられない（形が行と違う）"
    return "OK"


def hit(form, ratio, r):
    """当たり / 外れ of one run (the gate passed), by the fixed lines; None for K-A (no prediction)."""
    if form != "P1c":
        return None
    if ratio == 1e4:
        return "当たり" if r["status"] == "DONE" else "外れ"
    s = stop_step(r)
    return "当たり" if r["status"] == "DONE" or (s is not None and s >= LINE_1E5) else "外れ"


def read(outdir):
    out = {"runs": {}, "rows": {}}
    for form, ratio, ic in jobs():
        p = os.path.join(outdir, key(form, ratio, ic) + ".json")
        r = json.load(open(p)) if os.path.exists(p) else None
        g = gate(r, form)
        rec = {"gate": g}
        if r is not None:
            rec.update({x: r.get(x) for x in ("status", "steps", "dt", "r_max", "t_r_max", "P", "inf_ratio_max",
                                              "margin_min", "W_min", "unconverged", "blew", "r_step1",
                                              "unperturbed_dev_max")})
            rec["stop_step"] = stop_step(r)
            rec["t_stop"] = None if rec["stop_step"] is None else rec["stop_step"] * r["dt"]
        rec["hit"] = hit(form, ratio, r) if g == "OK" else None
        if form == "P1c" and ic == "L":
            rec["hit_r_max"] = None if g != "OK" else ("当たり" if r["r_max"] >= R_LINE[ratio] else "外れ")
        out["runs"][key(form, ratio, ic)] = rec
    for ratio in RATIOS:
        hs = [out["runs"][key("P1c", ratio, ic)]["hit"] for ic in ICS]
        if "外れ" in hs:
            w = "外れ"
        elif all(h == "当たり" for h in hs):
            w = "当たり"
        else:
            w = "確かめられない"
        out["rows"]["P1c_r%g" % ratio] = w
        h = out["runs"][key("P1c", ratio, "L")]["hit_r_max"]
        out["rows"]["P1c_r%g_L_r_max" % ratio] = h if h is not None else "確かめられない"
    return out


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    if os.listdir(outdir):
        raise SystemExit("the output directory is not empty: %s" % outdir)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        list(ex.map(_job, [(outdir,) + j for j in jobs()]))
    res = read(outdir)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps(res["rows"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
