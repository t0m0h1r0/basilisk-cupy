"""#180 (the user's instructions 29-30 stage 2; E's method in its PLAN form, #180 E 7348362466 replacing 7347515792;
A implements): the run's DOSSIER and the gate that reads a time / space order only for the differences the reading's
PLAN allows ("the experiment's plan and its constraints, and no other change", #502 7.).

Dossier (written by the running code, never rebuilt from targets or declarations):
  "time"        the actual steps, dt, t0, measure_steps (#498's time_record)
  "settings"    the effective settings: N, rho, mu, uniform_mu, translate, U, tol, nvec, the initial condition id, ...
  "scheme"      the scheme actually run, read from the INSTANCE (scheme_of): the integrator class, its form, carry,
                advect, the transport class and carry, the stage solver class, the sha256 of the modules' sources
  "convergence" unconverged solves (counted from the warnings), the status, the fields finite, the warning count
A run's VIEW (the names a plan uses): the settings' keys, "scheme.<key>" for the scheme, "dt" and "steps" from the time.
PLAN (declared by each reading): {"free": [names], "relations": [relation], "required": {name: value},
  "expect": {name: spec}} -- expect (その 47 の 3): the pre-run plan's values, read by the reading from the run table,
  checked against EVERY run (a view name, or derived: dtN, rho_ratio, mu_ratio, T_over_dt); spec = a value, [value,
  rtol] or "integer"; a value not computable from the dossier -> 確かめられない, a mismatch -> INVALID
  free       the names that may differ between the runs (e.g. ["dt", "steps"], ["N", "dt", "steps"])
  relations  product(a, b[, value]) -- a*b equal in all runs (and = value if given): dt*N const (CFL), dt*steps = T;
             table(keys, rows[, complete]) -- each run's (view[k] for k in keys) is one of the rows; complete: every row
             exactly once (F その 36: a dt column with a run missing, or a run twice, is INVALID)
  required   values every run must have, e.g. {"scheme.form": "P1c", "scheme.integrator": "S1V3"}
check_dossier(group, targets, plan) -> {"status": OK | INVALID | 確かめられない, "reasons": [...]} (+ "axes": the counts of
  every axis the reading uses, when not OK -- F その 36)
  0 no plan -> 確かめられない; a missing dossier or part, a key absent in a run, or a name the plan uses being None
    -> 確かめられない (a None of another setting, e.g. ratio when uniform_mu, is a value: compared exactly)
  1 every name NOT in free equal in all runs (floats rtol 1e-9, others exact), else INVALID (the name and values)
  2 no two runs with the same values of all free names (the same run twice), else INVALID; every relation holds,
    else INVALID;  3 every required value equal, else INVALID
  4 time: prototypes.time_alignment.check_time_alignment (unchanged): its INVALID -> INVALID, its 確かめられない -> same
  5 convergence: every run unconverged 0, status DONE, finite -> else 確かめられない (the runs listed)
classify_gated (plan within each group and plan_between for both) / grid_word_gated: check_dossier first; not OK -> no type word. OK -> time_alignment.classify_checked /
  grid_word_checked (the time gate and the correspondence again).
Limits: the warning count is recorded but not a condition (only the convergence warnings count, as unconverged);
  scheme_of trusts the names the running code carries (the code's correctness is C's).
"""

from __future__ import annotations

import hashlib
import json
import inspect
import math

from prototypes import time_alignment as TA

RTOL = 1e-9


def _hash_modules(objs):
    """sha256 of the source files of the objects' classes; None if any class has no readable source (E on #508:
    an empty hash would make every unreadable scheme 'equal')."""
    h = hashlib.sha256()
    seen = set()
    for o in objs:
        try:
            p = inspect.getsourcefile(type(o) if not inspect.isclass(o) else o)
        except TypeError:
            p = None
        if not p:
            return None
        if p not in seen:
            seen.add(p)
            h.update(open(p, "rb").read())
    return h.hexdigest()[:16]


def scheme_of(I):
    """The scheme actually run, from the integrator instance (not from any argument or declaration)."""
    T, S = getattr(I, "T", None), getattr(I, "S", None)
    return {"integrator": type(I).__name__, "form": getattr(I, "form", "plain"), "carry": getattr(I, "carry", None),
            "advect": getattr(I, "advect", None), "transport": type(T).__name__ if T is not None else None,
            "transport_carry": getattr(T, "carry", None), "stage_solver": type(S).__name__ if S is not None else None,
            "code": _hash_modules([x for x in (I, T, S) if x is not None])}


def make(time_record, settings, scheme, convergence):
    return {"time": time_record, "settings": settings, "scheme": scheme, "convergence": convergence}


def _same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError):
            return False
        return a == b or abs(a - b) <= RTOL * max(abs(a), abs(b), 1e-300)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def product(a, b, value=None):
    return {"kind": "product", "keys": [a, b], "value": value, "name": "%s*%s 一定" % (a, b)}


def table(keys, rows, complete=False):
    """complete=True (F その 36 on #508): every row must appear exactly once in the group (no row missing, none twice)."""
    return {"kind": "table", "keys": list(keys), "rows": [list(r) for r in rows], "complete": bool(complete),
            "name": "(%s) が表の組%s" % (", ".join(keys), "（全ての組を 1 回ずつ）" if complete else "")}


def view(d):
    v = dict(d["settings"])
    v.update({"scheme." + k: x for k, x in d["scheme"].items()})
    v["dt"], v["steps"] = d["time"].get("dt"), d["time"].get("steps")
    return v


def _rel_ok(rel, views):
    vals = [[v[k] for k in rel["keys"]] for v in views]
    if rel["kind"] == "product":
        p = [float(x[0]) * float(x[1]) for x in vals]
        ok = all(_same(p[0], q) for q in p[1:]) and (rel["value"] is None or _same(p[0], float(rel["value"])))
        return ok, "%s：%s" % (rel["name"], ", ".join("%.12g" % q for q in p))
    if rel["kind"] == "table":
        bad = [x for x in vals if not any(_same(x, r) for r in rel["rows"])]
        if bad:
            return False, "%s：表に無い組 %s" % (rel["name"], bad)
        if rel.get("complete"):
            cnt = [sum(1 for x in vals if _same(x, r)) for r in rel["rows"]]
            miss = [r for r, c in zip(rel["rows"], cnt) if c == 0]
            twice = [r for r, c in zip(rel["rows"], cnt) if c > 1]
            if miss or twice:
                return False, "%s：欠けた組 %s、2 回以上の組 %s" % (rel["name"], miss, twice)
        return True, rel["name"]
    return False, "関係の種類が不明：%r" % rel.get("kind")


def _axes(group, plan):
    """The counts of every axis the reading uses (F その 36: shown when no word is returned)."""
    try:
        views = [view(d) for d in group if d is not None and all(k in d for k in ("time", "settings", "scheme"))]
        names = sorted(set((plan or {}).get("free", [])) | {k for r in (plan or {}).get("relations", []) for k in r["keys"]})
        ax = {k: sorted({json.dumps(v.get(k), default=str) for v in views}) for k in names}
        return {"runs": len(group or []), "runs_with_dossier": len(views),
                "distinct": {k: {"count": len(v), "values": [json.loads(x) for x in v]} for k, v in ax.items()}}
    except Exception as e:                                         # the counts are a report; never a reason to pass
        return {"runs": len(group or []), "error": repr(e)}


def derived(v, name, targets):
    """A run's value of a plan quantity: a view name as it is, or one of the derived ones (None if not computable):
    dtN = dt * N; rho_ratio = rho[0] / rho[1]; mu_ratio = mu[0] / mu[1]; T_over_dt = targets' t_end / dt."""
    try:
        if name == "dtN":
            return float(v["dt"]) * float(v["N"])
        if name == "rho_ratio":
            return float(v["rho"][0]) / float(v["rho"][1])
        if name == "mu_ratio":
            return float(v["mu"][0]) / float(v["mu"][1])
        if name == "T_over_dt":
            return float(targets["t_end"]) / float(v["dt"])
        return v[name]
    except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError):
        return None


def _plan_ok(got, spec):
    """spec: a value (rtol 1e-9 for floats, exact otherwise), [value, rtol], or "integer" (within 1e-9 of an integer)."""
    if spec == "integer":
        return isinstance(got, (int, float)) and math.isfinite(got) and abs(got - round(got)) <= 1e-9 * max(1.0, abs(got))
    if isinstance(spec, (list, tuple)) and len(spec) == 2 and isinstance(spec[1], float) and not isinstance(got, (list, tuple)):
        want, rtol = spec
        return isinstance(got, (int, float)) and abs(float(got) - float(want)) <= rtol * abs(float(want))
    return _same(got, spec)


def check_dossier(group, targets, plan):
    out = _check_dossier(group, targets, plan)
    if out["status"] != "OK":
        out["axes"] = _axes(group, plan)
    return out


def _check_dossier(group, targets, plan):
    if not isinstance(plan, dict) or "free" not in plan:
        return {"status": "確かめられない", "reasons": ["計画（free・relations・required）が宣言されていない"]}
    if not group or any((d is None) or not all(k in d for k in ("time", "settings", "scheme", "convergence")) for d in group):
        return {"status": "確かめられない", "reasons": ["身上書が無いか、項目が欠ける"]}
    views = [view(d) for d in group]
    free, rels, req = set(plan["free"]), plan.get("relations", []), plan.get("required", {})
    named = free | set(req) | {k for r in rels for k in r["keys"]} | {"scheme.code"}   # the code hash is always required
    keys = set().union(*[set(v) for v in views]) | named
    for k in sorted(keys):
        miss = [i for i, v in enumerate(views) if k not in v or (k in named and v[k] is None)]
        if miss:
            return {"status": "確かめられない", "reasons": ["%s が欠ける本：%s" % (k, miss)]}
    reasons = []
    for k in sorted(keys - free):
        vals = [v[k] for v in views]
        if not all(_same(vals[0], x) for x in vals[1:]):
            reasons.append("計画の外の差：%s = %s" % (k, vals))
    fk = sorted(free)
    seen = {}
    for i, v in enumerate(views):                                  # F その 36: the same run twice is INVALID
        key = json.dumps([v[k] for k in fk], default=str, sort_keys=True)
        seen.setdefault(key, []).append(i)
    dup = [ix for ix in seen.values() if len(ix) > 1]
    if dup:
        reasons.append("同じ本が 2 回以上（free の値が全て同じ）：本 %s" % dup)
    for r in rels:
        ok, why = _rel_ok(r, views)
        if not ok:
            reasons.append("関係が成り立たない：" + why)
    for k, want in req.items():
        bad = [(i, v[k]) for i, v in enumerate(views) if not _same(v[k], want)]
        if bad:
            reasons.append("期待と違う：%s（期待 %r、本と値 %s）" % (k, want, bad))
    for k, spec in (plan.get("expect") or {}).items():          # the pre-run plan against each run (その 47 の 3)
        for i, d in enumerate(group):
            got = derived(views[i], k, targets)
            if got is None:
                return {"status": "確かめられない", "reasons": ["本 %d：計画の量 %s が身上書から作れない" % (i, k)]}
            if not _plan_ok(got, spec):
                reasons.append("計画と違う：本 %d の %s = %r（計画 %r）" % (i, k, got, spec))
    t = TA.check_time_alignment([d["time"] for d in group], targets)
    if t["status"] == "確かめられない":
        return {"status": "確かめられない", "reasons": ["時刻：" + "；".join(t["reasons"])]}
    reasons += ["時刻：" + x for x in t["reasons"]]          # its OK has no reasons; its INVALID lists them
    if reasons:
        return {"status": "INVALID", "reasons": reasons}
    bad = []
    for i, d in enumerate(group):
        c = d["convergence"]
        if c.get("unconverged", 1) != 0 or c.get("status") != "DONE" or c.get("finite") is not True:
            bad.append("本 %d：未収束 %s・状態 %s・有限 %s" % (i, c.get("unconverged"), c.get("status"), c.get("finite")))
    if bad:
        return {"status": "確かめられない", "reasons": bad}
    return {"status": "OK", "reasons": []}


def _word(st):
    return "INVALID（身上書の不一致）" if st == "INVALID" else "確かめられない（身上書）"


def classify_gated(coarse, fine, dt0, dossiers_coarse, dossiers_fine, targets, plan, plan_between, floors=(0.0, 0.0),
                   weights=(None, None), kind="max"):
    """plan: within each group (one N, the dt column); plan_between: the two groups together (e.g. free N, dt, steps
    with the relation table of the (N, dt) pairs). Both declared by the reading. The plans must agree with this
    reading's definition (E's minor 2 on #508): plan's free must not contain N (a group is one N), and plan_between's
    free must contain plan's free and N; otherwise 確かめられない (an error of the plan, not of the runs)."""
    if isinstance(plan, dict) and isinstance(plan_between, dict) and "free" in plan and "free" in plan_between:
        if "N" in plan["free"] or not (set(plan["free"]) | {"N"}) <= set(plan_between["free"]):
            return {"word": _word("確かめられない"), "info": ({}, {}),
                    "gate": {"status": "確かめられない", "reasons": ["計画の不整合：群内の free に N、または群の間の free が群内の free と N を含まない"]}}
    for grp, pl in ((dossiers_coarse, plan), (dossiers_fine, plan), (list(dossiers_coarse) + list(dossiers_fine), plan_between)):
        c = check_dossier(grp, targets, pl)
        if c["status"] != "OK":
            return {"word": _word(c["status"]), "gate": c, "info": ({}, {})}
    out = TA.classify_checked(coarse, fine, dt0, [d["time"] for d in dossiers_coarse], [d["time"] for d in dossiers_fine],
                              targets, floors=floors, weights=weights, kind=kind)
    out["gate"] = {"status": "OK"} if not out["word"].startswith(("INVALID", "確かめられない")) else out.get("time_check")
    return out


def grid_word_gated(fields, dt0, floor, dossiers, targets, plan, w=None, kind="max"):
    c = check_dossier(dossiers, targets, plan)
    if c["status"] != "OK":
        return _word(c["status"]), None, {}, c
    return TA.grid_word_checked(fields, dt0, floor, [d["time"] for d in dossiers], targets, w=w, kind=kind)


def finite(*arrays):
    import numpy as np
    return bool(all(np.isfinite(np.asarray(a)).all() for a in arrays))
