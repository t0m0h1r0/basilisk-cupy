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
The margin set (#145 F 7366996949): see MARGIN, PRED_MARGIN and read_margin below (third argument "margin").
The MA set (#145 F 7367523959, path (i)): PATH1, PRED_PATH1 (D 7367691323), read_path1 (third argument "path1").
Usage: python -m prototypes.mac_v3.e4i_boundary <outdir> <out.json> [margin | path1]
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


def key(form, r, ic, dt_h=0.25):
    return "%s_r%g_%s%s" % (form, r, ic, "" if dt_h == 0.25 else "_dt%g" % dt_h)


# the margin set (#145 F 7366996949, G3 / G7): (i) where the growth starts, P1c 2e3 / 3e3 / 5e3 x L / S; (ii) the
# Courant number, P1c 1e3 with dt = 0.5 h x L / S; controls: K-A 5e3 L and K-A 1e3 dt = 0.5 h L (r_max = 1.0 expected)
MARGIN = ([("P1c", r, ic, 0.25) for r in (2e3, 3e3, 5e3) for ic in ICS] + [("P1c", 1e3, ic, 0.5) for ic in ICS]
          + [("KA", 5e3, "L", 0.25), ("KA", 1e3, "L", 0.5)])


# the MA set (#145 F 7367509229 / 7367523959, decision (b)): path (i) (S1V3, prototypes.mac_v3.y7_path1), forms
# "iMA" (P1c, K-A, MA m_w = 16 as (a-2)), "iKA1" (P1c, K-A, the transport Transport3: the control) and "iKA" (K-A's
# plain form); MA x 1e3 / 3e3 / 1e4 x L / S, KA1 x 1e3 / 3e3 / 1e4 x L, K-A x 1e3 x L. dt = 0.25 h.
PATH1 = ([("iMA", r, ic, 0.25) for r in (1e3, 3e3, 1e4) for ic in ICS] + [("iKA1", r, "L", 0.25) for r in (1e3, 3e3, 1e4)]
         + [("iKA", 1e3, "L", 0.25)])
M_W = 16


def run_one(form, ratio, ic, dt_h=0.25):
    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.ma import merged_transport
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.v5a_p1c import _dossier, capture
    from prototypes.mac_v3.y7_path1 import y7_path1_run
    import contextlib
    ctx = default_form("P1c") if form in ("P1c", "iKA1", "iMA") else contextlib.nullcontext()
    ma = merged_transport(m_w=M_W) if form == "iMA" else contextlib.nullcontext()
    with default_ka(), ctx, ma, capture() as cap, warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        if form.startswith("i"):
            r = y7_path1_run(ratio=ratio, ic=ic, dt_h=dt_h)
        else:
            r = S.y7_run(ratio=ratio, ic=ic, dt_h=dt_h)
    unconv = sum(1 for w in ws if "convergence" in str(w.message) and "not reached" in str(w.message))
    inst = cap.built[-1] if cap.built else None
    st = str(r.get("status"))
    st_ = {"case": "Y7", "N": 64, "ratio": ratio, "ic": ic, "dt_h": dt_h}
    if form.startswith("i"):
        st_["path"] = "i"
        st_["m_w"] = getattr(getattr(inst, "T", None), "m_w", None)          # from the instance (MA only)
    r["dossier"] = _dossier(inst, r.get("steps"), r.get("dt"), st_,
                            st, st == "DONE", int(r.get("unconverged") or 0) + unconv)
    r["built"] = [type(b).__name__ for b in cap.built]
    return r


def _job(a):
    outdir, form, ratio, ic = a[:4]
    dt_h = a[4] if len(a) > 4 else 0.25
    p = os.path.join(outdir, key(form, ratio, ic, dt_h) + ".json")
    t0 = time.time()
    try:
        r = run_one(form, ratio, ic, dt_h)
    except Exception as exc:                                  # noqa: BLE001 -- recorded
        r = {"status": "CRASHED", "blew": repr(exc)[:300]}
    r = dict(r, form=form, dt_h=dt_h, wall_seconds=time.time() - t0)
    with open(p + ".tmp", "w") as fh:
        json.dump(r, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(p + ".tmp", p)
    print("run=%s %s %s %.0fs" % (key(form, ratio, ic, dt_h), r.get("status"), r.get("blew"), time.time() - t0), flush=True)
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


# ---- the margin set's prediction (fixed before the run): D's #482 comment 7367123725, copied as given ----------------
# per P1c run: D's linear r(1) and linear r_max (reference, not read), prediction 1 r_step1 in [lo, hi] (both sides,
# r(1) +- 5 %), prediction 2 r_max (one side: "<=" / ">="), prediction 3 the stop ("止まらない"). Grounds as D wrote:
# 1 (確) the one-step formula matches S1Box.step, (未) #518 36-37; 2 (未) #518 37, (仮) the linear growth lasts to the
# bound; 3 (仮), not from the formula. K-A's 2 controls: no prediction from D (F: r_max = 1.0 expected; recorded only).
PRED_MARGIN = {
    "P1c_r2000_L": {"lin_r1": 0.6286, "r1": (0.597, 0.660), "lin_rmax": 1.0, "rmax": ("<=", 4.0), "stop": "止まらない"},
    "P1c_r2000_S": {"lin_r1": 0.9931, "r1": (0.943, 1.043), "lin_rmax": 1.0, "rmax": ("<=", 4.0), "stop": "止まらない"},
    "P1c_r3000_L": {"lin_r1": 1.444, "r1": (1.37, 1.52), "lin_rmax": 3.99e3, "rmax": (">=", 40.0), "stop": "止まらない"},
    "P1c_r3000_S": {"lin_r1": 0.9931, "r1": (0.943, 1.043), "lin_rmax": 18.8, "rmax": (">=", 1.9), "stop": "止まらない"},
    "P1c_r5000_L": {"lin_r1": 4.151, "r1": (3.94, 4.36), "lin_rmax": 6.5e12, "rmax": (">=", 40.0), "stop": "止まらない"},
    "P1c_r5000_S": {"lin_r1": 0.9931, "r1": (0.943, 1.043), "lin_rmax": 5.1e9, "rmax": (">=", 2.0), "stop": "止まらない"},
    "P1c_r1000_L_dt0.5": {"lin_r1": 0.6621, "r1": (0.629, 0.695), "lin_rmax": 1.1e14, "rmax": (">=", 10.0),
                          "stop": "止まらない"},
    "P1c_r1000_S_dt0.5": {"lin_r1": 0.9908, "r1": (0.941, 1.040), "lin_rmax": 5.8e11, "rmax": (">=", 2.0),
                          "stop": "止まらない"},
}


def _pre(r):
    """The checks before the dossier (the margin and MA sets): the run exists, DONE / STOPPED, the planned 1024 steps,
    the stop step equal to the steps run, a DONE run of 1024 steps. None if all pass."""
    if r is None:
        return "確かめられない（本が無い）"
    if r.get("status") not in {"DONE", "STOPPED"}:
        return "確かめられない（本が %s）" % r.get("status")
    if r.get("steps_planned") != 1024:
        return "確かめられない（計画のステップ数）"
    if r["status"] == "STOPPED" and r.get("steps") != stop_step(r):
        return "確かめられない（止まったステップが記録と合わない）"
    if r["status"] == "DONE" and r.get("steps") != 1024:
        return "確かめられない（ステップ数）"
    return None


def gate_expect(r, form, ratio, ic, dt_h):
    """E's minor 1 on #536: the run against its planned values (expect): case, N, ratio, disturbance, dt_h, dt, the
    form and carry; the planned steps 1024; the status DONE / STOPPED with the stop step matching the record."""
    from prototypes import dossier as DS
    why = _pre(r)
    if why:
        return why
    d = r.get("dossier") or {}
    dg = dict(d, convergence=dict(d.get("convergence") or {}, status="DONE", finite=True))
    ex = {"case": "Y7", "N": 64, "ratio": ratio, "ic": ic, "dt_h": dt_h, "dt": [dt_h / 64, 1e-12],
          "scheme.form": "P1c" if form == "P1c" else "plain", "scheme.carry": "KA"}
    g = DS.check_dossier([dg], {"t_end": r["steps"] * r["dt"], "t_measure": []}, {"free": [], "expect": ex})
    return "OK" if g["status"] == "OK" else "確かめられない（門：%s）" % g["status"]


def _side(x, rel):
    op, v = rel
    return "当たり" if (x <= v if op == "<=" else x >= v) else "外れ"


def read_margin(outdir):
    """Per run: the gate, then three columns read apart (F / B): r_step1, r_max (the transient growth, E4 (i)'s line)
    and the stop with the last r (lasting instability); each prediction's hit / miss in its own column."""
    out = {"runs": {}}
    for form, ratio, ic, dt_h in MARGIN:
        k = key(form, ratio, ic, dt_h)
        p = os.path.join(outdir, k + ".json")
        r = json.load(open(p)) if os.path.exists(p) else None
        g = gate_expect(r, form, ratio, ic, dt_h)
        rec = {"gate": g}
        if r is not None:
            rec.update({x: r.get(x) for x in ("status", "steps", "dt", "r_max", "t_r_max", "P", "r_step1",
                                              "unperturbed_dev_max", "inf_ratio_max", "margin_min", "W_min", "blew")})
            rec["r_end"] = (r.get("r") or [None])[-1]
            rec["stop_step"] = stop_step(r)
            rec["t_stop"] = None if rec["stop_step"] is None else rec["stop_step"] * r["dt"]
        pr = PRED_MARGIN.get(k)
        rec["pred"] = pr
        if g == "OK" and pr is not None:
            lo, hi = pr["r1"]
            rec["hit_r_step1"] = "当たり" if lo <= r["r_step1"] <= hi else "外れ"
            rec["hit_r_max"] = _side(r["r_max"], pr["rmax"])
            rec["hit_stop"] = "当たり" if (r["status"] == "DONE") == (pr["stop"] == "止まらない") else "外れ"
        else:
            rec["hit_r_step1"] = rec["hit_r_max"] = rec["hit_stop"] = None if pr is None else "確かめられない"
        out["runs"][k] = rec
    return out


# ---- the MA set's prediction (fixed before the run): D's #482 comment 7367691323, copied as given --------------------
# r1: prediction 1 (both sides, linear r(1) +- 5 %), rmax: prediction 2 (one side; None = 置かない), stop: prediction 3.
# Grounds as D wrote: 1 (確) the one-step formula matches S1V3's step on path (i) (MA 7.7e-6, K-A 5.5e-5), (未) #518 36;
# 2 the bound only from r_max >= r_step1 (0.95 r(1)), the two "no growth" controls from the linear r_max 1.0000 and
# path (ii)'s records; 3 (仮). The tool row (F 7367523959 / 7367691323): the four controls' r_step1 inside D's
# prediction 1 range; if one is outside, nothing of the set is read (F: stop, one line to F).
PRED_PATH1 = {
    "iMA_r1000_L": {"lin_r1": 22.14, "r1": (21.0, 23.2), "rmax": (">=", 21.0), "stop": "止まらない"},
    "iMA_r1000_S": {"lin_r1": 0.9892, "r1": (0.940, 1.039), "rmax": None, "stop": "止まらない"},
    "iMA_r3000_L": {"lin_r1": 176.6, "r1": (168.0, 185.0), "rmax": (">=", 168.0), "stop": "止まらない"},
    "iMA_r3000_S": {"lin_r1": 0.9900, "r1": (0.940, 1.039), "rmax": None, "stop": "止まらない"},
    "iMA_r10000_L": {"lin_r1": 1878.0, "r1": (1785.0, 1972.0), "rmax": (">=", 1785.0), "stop": "止まらない"},
    "iMA_r10000_S": {"lin_r1": 0.9925, "r1": (0.943, 1.042), "rmax": None, "stop": "止まらない"},
    "iKA1_r1000_L": {"lin_r1": 0.1732, "r1": (0.165, 0.182), "rmax": ("<=", 1.0 + 1e-6), "stop": "止まらない"},
    "iKA1_r3000_L": {"lin_r1": 1.444, "r1": (1.37, 1.52), "rmax": (">=", 1.37), "stop": "止まらない"},
    "iKA1_r10000_L": {"lin_r1": 17.20, "r1": (16.3, 18.1), "rmax": (">=", 16.3), "stop": "止まらない"},
    "iKA_r1000_L": {"lin_r1": 0.0763, "r1": (0.0725, 0.0801), "rmax": ("<=", 1.0 + 1e-6), "stop": "止まらない"},
}
TOOL_ROW = ("iKA1_r1000_L", "iKA1_r3000_L", "iKA1_r10000_L", "iKA_r1000_L")
E4I_LINE = 1.0 + 1e-6


def gate_path1(r, form, ratio, ic):
    """gate_expect's checks with path (i)'s scheme: S1V3, the transport TransportMA (m_w 16) / Transport3, the form."""
    from prototypes import dossier as DS
    why = _pre(r)
    if why:
        return why
    d = r.get("dossier") or {}
    dg = dict(d, convergence=dict(d.get("convergence") or {}, status="DONE", finite=True))
    ex = {"case": "Y7", "N": 64, "ratio": ratio, "ic": ic, "dt_h": 0.25, "dt": [0.25 / 64, 1e-12], "path": "i",
          "scheme.integrator": "S1V3", "scheme.carry": "KA", "scheme.form": "plain" if form == "iKA" else "P1c",
          "scheme.transport": "TransportMA" if form == "iMA" else "Transport3"}
    if form == "iMA":
        ex["m_w"] = M_W
    g = DS.check_dossier([dg], {"t_end": r["steps"] * r["dt"], "t_measure": []}, {"free": [], "expect": ex})
    return "OK" if g["status"] == "OK" else "確かめられない（門：%s）" % g["status"]


def read_path1(outdir):
    """The tool row first (the controls' r_step1 inside D's range), then per run: r_step1 / r_max / the stop and the
    last r in their own columns with each prediction's hit / miss, and note 167's E4 (i) word (r_max <= 1 + 1e-6 with
    margin_min, W_min >= 0 -> 過渡の増幅は無い; r_max above -> 増幅がある)."""
    out = {"runs": {}}
    R = {}
    for form, ratio, ic, dt_h in PATH1:
        k = key(form, ratio, ic)
        p = os.path.join(outdir, k + ".json")
        R[k] = json.load(open(p)) if os.path.exists(p) else None
        out["runs"][k] = {"gate": gate_path1(R[k], form, ratio, ic)}
    tool = {}
    for k in TOOL_ROW:
        r = R[k]
        tool[k] = out["runs"][k]["gate"] == "OK" and PRED_PATH1[k]["r1"][0] <= r["r_step1"] <= PRED_PATH1[k]["r1"][1]
    out["tool_row"] = {"ok": all(tool.values()), "per_run": tool}
    for form, ratio, ic, dt_h in PATH1:
        k = key(form, ratio, ic)
        r, rec, pr = R[k], out["runs"][k], PRED_PATH1[k]
        if r is not None:
            rec.update({x: r.get(x) for x in ("status", "steps", "dt", "r_max", "t_r_max", "P", "r_step1", "r_end",
                                              "unperturbed_dev_max", "inf_ratio_max", "margin_min", "W_min", "blew")})
            rec["stop_step"] = stop_step(r)
        rec["pred"] = pr
        if rec["gate"] == "OK" and out["tool_row"]["ok"]:
            rec["hit_r_step1"] = "当たり" if pr["r1"][0] <= r["r_step1"] <= pr["r1"][1] else "外れ"
            rec["hit_r_max"] = None if pr["rmax"] is None else _side(r["r_max"], pr["rmax"])
            rec["hit_stop"] = "当たり" if (pr["stop"] == "止まらない") == (r["status"] == "DONE") else "外れ"
            pre = (r.get("margin_min") is not None and r["margin_min"] >= 0) and (r.get("W_min") is not None and r["W_min"] >= 0)
            if r["status"] != "DONE":
                rec["e4i"] = "確かめられない（本が %s）" % r["status"]
            elif r["r_max"] > E4I_LINE:
                rec["e4i"] = "増幅がある"
            elif not pre:
                rec["e4i"] = "確かめられない（前提）"
            else:
                rec["e4i"] = "過渡の増幅は無い"
        else:
            why = "確かめられない" if rec["gate"] != "OK" else "読まない（道具の行が外れ）"
            rec["hit_r_step1"] = rec["hit_r_max"] = rec["hit_stop"] = rec["e4i"] = why
        out["runs"][k] = rec
    return out


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    if os.listdir(outdir):
        raise SystemExit("the output directory is not empty: %s" % outdir)
    which = argv[2] if len(argv) > 2 else "boundary"
    todo = [(outdir,) + j for j in {"margin": MARGIN, "path1": PATH1}.get(which, jobs())]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        list(ex.map(_job, todo))
    res = {"margin": read_margin, "path1": read_path1}.get(which, read)(outdir)
    margin = which != "boundary"
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps(res["runs"] if margin else res["rows"], ensure_ascii=False, default=str)[:2000],
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
