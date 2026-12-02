"""#180 (the user's instruction 29 stage 2; E's method, #180 comment 7347515792; A implements): the run's DOSSIER and the
gate that reads a time order only when "everything but the declared one point is the same".

Dossier (written by the running code, never rebuilt from targets or declarations):
  "time"        the actual steps, dt, t0, measure_steps (#498's time_record)
  "settings"    the effective settings: N, rho, mu, uniform_mu, translate, U, tol, nvec, the initial condition id, ...
  "scheme"      the scheme actually run, read from the INSTANCE: the integrator class, its form, carry, advect, the
                transport class and carry, the stage solver class, and the sha256 of the modules' source files
  "convergence" unconverged solves, the status, the fields finite, the warning count
check_dossier(group, targets, expected_scheme, varying=("dt", "steps")) -> {"status": OK | INVALID | 確かめられない, ...}
  1 identity: within the group, settings and scheme equal except the declared varying items (floats rtol 1e-9, others
    exact); 2 time: prototypes.time_alignment.check_time_alignment (unchanged); 3 scheme: every key of expected_scheme
    equal to the dossier's; 4 convergence: all good (else 確かめられない); a missing dossier -> 確かめられない.
classify_gated / grid_word_gated: the readings through check_dossier, then time_alignment.classify_checked /
  grid_word_checked (the time gate and the correspondence again). Not OK -> no type word.
"""

from __future__ import annotations

import hashlib
import inspect
import math

from prototypes import time_alignment as TA

RTOL = 1e-9


def _hash_modules(objs):
    h = hashlib.sha256()
    seen = set()
    for o in objs:
        try:
            p = inspect.getsourcefile(type(o) if not inspect.isclass(o) else o)
        except TypeError:
            p = None
        if p and p not in seen:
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


def check_dossier(group, targets, expected_scheme, varying=("dt", "steps")):
    reasons = []
    if not group or any((d is None) or not all(k in d for k in ("time", "settings", "scheme", "convergence")) for d in group):
        return {"status": "確かめられない", "reasons": ["身上書が無いか、項目が欠ける"]}
    for part in ("settings", "scheme"):
        keys = set().union(*[set(d[part]) for d in group]) - set(varying)
        for k in sorted(keys):
            vals = [d[part].get(k, "<欠け>") for d in group]
            if any(v == "<欠け>" for v in vals):
                return {"status": "確かめられない", "reasons": ["%s.%s が欠ける本がある" % (part, k)]}
            if not all(_same(vals[0], v) for v in vals[1:]):
                reasons.append("同一でない：%s.%s" % (part, k))
    for k, v in (expected_scheme or {}).items():
        for i, d in enumerate(group):
            if k not in d["scheme"]:
                return {"status": "確かめられない", "reasons": ["本 %d：scheme.%s が欠ける" % (i, k)]}
            if not _same(d["scheme"][k], v):
                reasons.append("方式の印が仕様と違う：本 %d の scheme.%s = %r（期待 %r）" % (i, k, d["scheme"][k], v))
    t = TA.check_time_alignment([d["time"] for d in group], targets)
    if t["status"] == "確かめられない":
        return {"status": "確かめられない", "reasons": ["時刻：" + "；".join(t["reasons"])]}
    if t["status"] == "INVALID":
        reasons += ["時刻：" + x for x in t["reasons"]]
    if reasons:
        return {"status": "INVALID", "reasons": reasons}
    bad = []
    for i, d in enumerate(group):
        c = d["convergence"]
        if c.get("unconverged", 1) != 0 or c.get("status") != "DONE" or not c.get("finite", False):
            bad.append("本 %d：未収束 %s・状態 %s・有限 %s" % (i, c.get("unconverged"), c.get("status"), c.get("finite")))
    if bad:
        return {"status": "確かめられない", "reasons": bad}
    return {"status": "OK", "reasons": []}


def _word(st):
    return "INVALID（身上書の不一致）" if st == "INVALID" else "確かめられない（身上書）"


def classify_gated(coarse, fine, dt0, dossiers_coarse, dossiers_fine, targets, expected_scheme, floors=(0.0, 0.0),
                   weights=(None, None), kind="max", varying=("dt", "steps")):
    for grp in (dossiers_coarse, dossiers_fine):
        c = check_dossier(grp, targets, expected_scheme, varying)
        if c["status"] != "OK":
            return {"word": _word(c["status"]), "gate": c, "info": ({}, {})}
    out = TA.classify_checked(coarse, fine, dt0, [d["time"] for d in dossiers_coarse], [d["time"] for d in dossiers_fine],
                              targets, floors=floors, weights=weights, kind=kind)
    out["gate"] = {"status": "OK"} if not out["word"].startswith(("INVALID", "確かめられない")) else out.get("time_check")
    return out


def grid_word_gated(fields, dt0, floor, dossiers, targets, expected_scheme, w=None, kind="max", varying=("dt", "steps")):
    c = check_dossier(dossiers, targets, expected_scheme, varying)
    if c["status"] != "OK":
        return _word(c["status"]), None, {}, c
    return TA.grid_word_checked(fields, dt0, floor, [d["time"] for d in dossiers], targets, w=w, kind=kind)


def finite(*arrays):
    import numpy as np
    return bool(all(np.isfinite(np.asarray(a)).all() for a in arrays))
