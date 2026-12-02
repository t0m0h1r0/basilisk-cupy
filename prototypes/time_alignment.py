"""#180 (the user's caution 28 item 1; E's method, #180 comment 7347147899; A implements): the common check of the
time alignment, and the time-order readings that ALWAYS go through it.

check_time_alignment(group, targets, rtol=1e-9)
  group: a list of runs, each a dict with
    "steps" (int, the steps actually taken), "dt" (the fixed step) or "dts" (the list of each step's dt; or "dt" with
    "last_dt" for a shortened last step), "t0" (the start time), "measure_steps" (the step numbers of the intermediate
    measurements; may be empty).
  targets: {"t_end": float, "t_measure": [floats]} (t_measure may be empty).
  Allowed: every run and every time |t_actual - t_target| <= rtol * max(|t_target|, 1), and between the runs of the
  group the max difference of each actual time within the same bound. Not loosened.
  Returns {"valid", "status": "OK" | "INVALID" | "確かめられない", "reasons", "max_mismatch", "per_run"}.
grid_word_checked / classify_checked: design/checks/319_dt_coefficient.grid_word / classify (D's, loaded as they are)
  called ONLY after check_time_alignment of the group(s) returns OK; otherwise they return the word
  "INVALID（終わりの時刻の不一致）" or "確かめられない（時刻の情報が無い）" and no type word. There is no unchecked path
  in this module; A's readers use only these.
"""

from __future__ import annotations

import importlib.util
import math
import os

RTOL = 1e-9
_DC = None


def _dc():
    global _DC
    if _DC is None:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        spec = importlib.util.spec_from_file_location("dc", os.path.join(root, "design", "checks", "319_dt_coefficient.py"))
        _DC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_DC)
    return _DC


def _finite(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _step_times(run):
    """The actual times: (t_end_actual, [t at measure_steps]) or None if the input is missing / not finite."""
    steps, t0 = run.get("steps"), run.get("t0")
    if steps is None or not _finite(t0) or not _finite(steps) or int(steps) != steps or steps < 0:
        return None
    steps = int(steps)
    if "dts" in run and run["dts"] is not None:
        dts = list(run["dts"])
        if len(dts) != steps or not all(_finite(d) for d in dts):
            return None
    elif _finite(run.get("dt")):
        dts = [float(run["dt"])] * steps
        if "last_dt" in run and run["last_dt"] is not None:
            if not _finite(run["last_dt"]) or steps == 0:
                return None
            dts[-1] = float(run["last_dt"])
    else:
        return None
    ms = run.get("measure_steps", []) or []
    if any((not _finite(m)) or int(m) != m or m < 0 or m > steps for m in ms):
        return None
    t = float(t0)
    cum = [t]
    for d in dts:
        t += d
        cum.append(t)
    return cum[-1], [cum[int(m)] for m in ms]


def check_time_alignment(group, targets, rtol=RTOL):
    reasons, per, mism = [], [], 0.0
    if not group or targets is None or not _finite(targets.get("t_end")):
        return {"valid": False, "status": "確かめられない", "reasons": ["群か目標の終わりの時刻が無い"], "max_mismatch": None,
                "per_run": []}
    t_end = float(targets["t_end"])
    t_meas = [float(x) for x in (targets.get("t_measure") or [])]
    if not all(_finite(x) for x in t_meas):
        return {"valid": False, "status": "確かめられない", "reasons": ["目標の途中の時刻が非有限"], "max_mismatch": None,
                "per_run": []}
    actual = []
    for i, run in enumerate(group):
        st = _step_times(run)
        if st is None:
            return {"valid": False, "status": "確かめられない", "reasons": ["本 %d：steps・dt・t0・measure_steps が欠けるか非有限" % i],
                    "max_mismatch": None, "per_run": per}
        te, tm = st
        if len(tm) != len(t_meas):
            return {"valid": False, "status": "確かめられない",
                    "reasons": ["本 %d：途中の測定の数 %d が目標の数 %d と違う" % (i, len(tm), len(t_meas))],
                    "max_mismatch": None, "per_run": per}
        e = abs(te - t_end)
        tol = rtol * max(abs(t_end), 1.0)
        rec = {"t_end_actual": te, "end_mismatch": e, "measure_actual": tm, "measure_mismatch": []}
        if e > tol:
            reasons.append("本 %d：終わり %.17g は目標 %.17g から %.3e" % (i, te, t_end, e))
        mism = max(mism, e)
        for j, (a, b) in enumerate(zip(tm, t_meas)):
            ej = abs(a - b)
            rec["measure_mismatch"].append(ej)
            mism = max(mism, ej)
            if ej > rtol * max(abs(b), 1.0):
                reasons.append("本 %d：途中の測定 %d（%.17g）は目標 %.17g から %.3e" % (i, j, a, b, ej))
        per.append(rec)
        actual.append([te] + tm)
    for j in range(len(actual[0])):
        vals = [a[j] for a in actual]
        spread = max(vals) - min(vals)
        mism = max(mism, spread)
        ref = t_end if j == 0 else t_meas[j - 1]
        if spread > rtol * max(abs(ref), 1.0):
            reasons.append("時刻 %d：本どうしの差 %.3e" % (j, spread))
    ok = not reasons
    return {"valid": ok, "status": "OK" if ok else "INVALID", "reasons": reasons, "max_mismatch": mism, "per_run": per}


def _gate(groups, targets, rtol):
    for g in groups:
        c = check_time_alignment(g, targets, rtol)
        if c["status"] != "OK":
            return c
    return None


def grid_word_checked(fields, dt0, floor, group, targets, w=None, kind="max", rtol=RTOL):
    """D's grid_word after the time check of the group (the runs of these fields). Returns (word, a, info, check)."""
    why = _correspondence(fields, group, dt0)
    if why is not None:
        return "確かめられない（時刻の情報が無い）", None, {}, {"status": "確かめられない", "reasons": [why]}
    bad = _gate([group], targets, rtol)
    if bad is not None:
        word = "INVALID（終わりの時刻の不一致）" if bad["status"] == "INVALID" else "確かめられない（時刻の情報が無い）"
        return word, None, {}, bad
    w_, a, info = _dc().grid_word(fields, dt0, floor, w, kind)
    return w_, a, info, {"status": "OK"}


def _correspondence(fields, group, dt0):
    """C's minor on #496: the group and the fields correspond (the same count) and dt0 is the group's first run's dt."""
    if group is None or len(group) != len(fields):
        return "群の本の数 %s が場の数 %d と違う" % (None if group is None else len(group), len(fields))
    d = group[0].get("dt")
    if d is None and group[0].get("dts"):
        d = group[0]["dts"][0]
    if not _finite(d) or abs(float(d) - dt0) > RTOL * max(abs(dt0), 1e-300):
        return "dt0 %.17g が群の最初の本の dt %s と違う" % (dt0, d)
    return None


def classify_checked(coarse, fine, dt0, group_coarse, group_fine, targets, floors=(0.0, 0.0), weights=(None, None),
                     kind="max", rtol=RTOL):
    """D's classify after the time check of both groups. Returns the classify dict with "time_check"; on a failed check
    the word is "INVALID（終わりの時刻の不一致）" / "確かめられない（時刻の情報が無い）" and no type word."""
    for flds, grp in ((coarse, group_coarse), (fine, group_fine)):
        why = _correspondence(flds, grp, dt0)
        if why is not None:
            bad = {"valid": False, "status": "確かめられない", "reasons": [why], "max_mismatch": None, "per_run": []}
            return {"word": "確かめられない（時刻の情報が無い）", "time_check": bad, "info": ({}, {})}
    bad = _gate([group_coarse, group_fine], targets, rtol)
    if bad is not None:
        word = "INVALID（終わりの時刻の不一致）" if bad["status"] == "INVALID" else "確かめられない（時刻の情報が無い）"
        return {"word": word, "time_check": bad, "info": ({}, {})}
    out = _dc().classify(coarse, fine, dt0, floors=floors, weights=weights, kind=kind)
    out["time_check"] = {"status": "OK"}
    return out


def time_dict(steps, dt, t0, measure_steps, dts=None, last_dt=None):
    """The ONE maker of a run's time entry (E on #519): the drivers build both their time_record and the dossier's
    "time" from it, so a varying (dts) or shortened last step (last_dt) reaches both or neither."""
    out = {"steps": steps, "dt": dt, "t0": t0, "measure_steps": list(measure_steps)}
    if dts is not None:
        out["dts"] = list(dts)
    if last_dt is not None:
        out["last_dt"] = last_dt
    return out


def group_from_records(records):
    """The group from the runs' own time records (stage1.y5_run's "time_record": the actual steps, dt, t0 and
    measure_steps) -- never rebuilt from the target (C's important 1 on #496). A run without the record gives an entry
    that check_time_alignment reports as "確かめられない". "dts" and "last_dt" are copied when the record has them
    (#422 F: without them a run with a shortened last step was judged by steps x dt)."""
    out = []
    for r in records:
        tr = (r or {}).get("time_record") if isinstance(r, dict) else None
        if tr is None:
            out.append({})
            continue
        e = {"steps": tr.get("steps"), "dt": tr.get("dt"), "t0": tr.get("t0"), "measure_steps": tr.get("measure_steps", [])}
        for k in ("dts", "last_dt"):                  # #422 F: a varying or shortened step must reach the gate
            if tr.get(k) is not None:
                e[k] = tr[k]
        out.append(e)
    return out
