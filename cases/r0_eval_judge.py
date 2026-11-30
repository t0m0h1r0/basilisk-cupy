"""#168 (C's review of PR #235, the user's decision of 2026-11-29): the verdicts of cases/r0_eval, rewritten so that
no row can PASS on a diverged run, a missing run, a NaN, an empty comparison or an inconsistent reference.

Every measurement gets one status:
  PASS     every required value present, finite, and within its threshold
  FAIL     every required value present and finite, and one is outside its threshold (or the run diverged where
           not diverging is the condition itself: R8, R10, R11 case 2, A1, A7)
  MISSING  a required run or value is absent (not run, not saved, an empty comparison)
  INVALID  a required run stopped / diverged where the row measures something else, or a value is NaN / inf, or a
           reference is inconsistent
  NOT RUN  --quick (no verdict) or a row that is not implemented
A row is PASS only when every one of its required measurements is PASS. Otherwise the worst status, in the order
INVALID > MISSING > FAIL, is the row's. Each judge receives the runs it expects (``keys``: the run keys of the row's
job list), so a run that is absent from ``res`` is MISSING, never silently skipped.
"""

from __future__ import annotations

import math

PASS, FAIL, MISSING, INVALID, NOT_RUN = "PASS", "FAIL", "MISSING", "INVALID", "NOT RUN"
# #264 (the user's conditions 2 and 6, B 2026-11-30): a PASS that rests on the limit (3) of design/264 9.8.5 is its own
# status. It is never a PASS of a row or of the overall verdict (R0-S's "pass" is not counted before the user decides).
PASS_L3 = "PASS (limit 3)"
ORDER = (INVALID, MISSING, NOT_RUN, FAIL, PASS_L3, PASS)
STATUSES = set(ORDER)
JUDGE_VERSION = "2026-11-30i"   # #264: f seeded runs, g design/264 8 + minors, h design/264 9 (S0, rules G and L);
#                                  i: R4 includes t = 0 (#247 E's Major 1)
TOL_LEVEL = 1e-8
G_FLOOR = 1e-8            # design/168 section 1: values below the tolerance's level are read as 1e-8 in g
G_LIMIT, OLD_LIMIT = 1.5, 1.1


def worst(statuses):
    statuses = list(statuses)
    if not statuses:
        return MISSING                                  # an empty set of measurements is never a pass
    if any(s not in STATUSES for s in statuses):
        return INVALID                                  # an unknown status is never read as a pass (C's finding 1)
    for s in ORDER:
        if s in statuses:
            return s
    return INVALID


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def measure(value, limit=None, status=None, **extra):
    """One measurement: ``status`` given, or from ``value <= limit``."""
    if status is None:
        if value is None:
            status = MISSING
        elif not finite(value):
            status = INVALID
        else:
            status = PASS if (limit is None or value <= limit) else FAIL
    out = {"status": status, "value": value}
    if limit is not None:
        out["limit"] = limit
    out.update(extra)
    return out


def row(measures, quick=False, **extra):
    if quick:
        return dict(status=NOT_RUN, measures=measures, **extra)
    return dict(status=worst(m["status"] for m in measures.values()), measures=measures, **extra)


def run_state(res, key, divergence_is_fail=False):
    """(status or None, run). Absent: MISSING. Not applicable to the configuration: NOT RUN. A program error: INVALID.
    Diverged / stopped before its target / NaN in any step (the per-step monitor of cases/r0_eval.run_one): FAIL where
    not diverging is the row's condition, else INVALID. Stopped by the monitor's divergence check (``diverged``, #252):
    FAIL. A multigrid solve that ended above its tolerance or non-finite (``solves``, #168 C1): INVALID. No
    completion record, or no record of the solves (an older run): MISSING (E2, #168 C1)."""
    r = res.get(key)
    if r is None:
        return MISSING, None
    if r.get("not_run"):
        return NOT_RUN, r
    if r.get("error") or r.get("invalid_reference"):
        return INVALID, r
    if r.get("diverged"):                               # #252: stopped by the monitor (multigrid / speed cap)
        return FAIL, r
    bad = FAIL if divergence_is_fail else INVALID
    if r.get("failed") or r.get("blew"):
        return bad, r
    c = r.get("completion")
    if not isinstance(c, dict) or c.get("reached") is None:
        return MISSING, r
    mon = r.get("monitor") or {}
    if any(isinstance(v, float) and not math.isfinite(v) for v in mon.values()):
        return bad, r                                   # NaN / inf met by the per-step monitor
    if c.get("nan") or not c.get("reached"):
        return bad, r
    sol = r.get("solves")
    if not isinstance(sol, dict) or not sol or not (sol.get("pressure") or {}).get("solves"):
        return MISSING, r                               # #168 C1: no record (or no pressure solve recorded: E's minor 1)
    if any(v.get("unconverged") or v.get("nonfinite") for v in sol.values()):
        return INVALID, r                               # #168 C1: a solve above its tolerance: not usable
    return None, r


def get(r, *path):
    for p in path:
        if r is None:
            return None
        if isinstance(p, int):
            r = r[p] if isinstance(r, (list, tuple)) and len(r) > p else None
        else:
            r = r.get(p) if isinstance(r, dict) else None
    return r


def value_of(res, key, *path, divergence_is_fail=False):
    st, r = run_state(res, key, divergence_is_fail)
    if st is not None:
        return st, None
    v = get(r, *path)
    if v is None:
        return MISSING, None
    if not finite(v):
        return INVALID, v
    return None, v


def threshold(res, key, path, limit, divergence_is_fail=False, **extra):
    st, v = value_of(res, key, *path, divergence_is_fail=divergence_is_fail)
    if st is not None:
        return measure(v, status=st, key=key, **extra)
    return measure(v, limit, key=key, **extra)


def growth(intervals, halves=None):
    """design/168 section 1 "does not grow": g = max_{2 <= j < k <= 8} m_k / m_j (m below 1e-8 read as 1e-8) <= 1.5
    and the old reading (last half / first half) <= 1.1. Returns (status, g, old, size = max(m_2..m_8))."""
    if not intervals or len(intervals) != 8 or any(v is None for v in intervals):
        return MISSING, None, None, None
    if not all(finite(v) for v in intervals):
        return INVALID, None, None, None
    m = [max(v, G_FLOOR) for v in intervals]
    g = max(m[k] / m[j] for j in range(1, 8) for k in range(j + 1, 8))
    old = None
    if halves is not None:
        if any(v is None for v in halves):
            return MISSING, g, None, max(intervals[1:])
        old = max(halves[0], G_FLOOR) / max(halves[1], G_FLOOR)
    ok = g <= G_LIMIT and (old is None or old <= OLD_LIMIT)
    st = PASS if ok else FAIL
    if halves is None:
        st = MISSING                                    # the old reading is required
    return st, g, old, max(intervals[1:])


def not_worse(mine, others, spreads=None):
    """"Not worse" (design/168 section 1): my worst <= each other's worst + the larger spread of the two. Every value
    must be present; an empty set of others is MISSING."""
    if mine is None or not others:
        return MISSING
    if not finite(mine) or any(v is not None and not finite(v) for v in others.values()):
        return INVALID
    if any(v is None for v in others.values()):
        return MISSING
    spreads = spreads or {}
    ok = True
    for name, v in others.items():
        w = max([x for x in (spreads.get(name), spreads.get("_mine")) if x is not None and finite(x)], default=0.0)
        ok = ok and mine <= v + w
    return PASS if ok else FAIL
