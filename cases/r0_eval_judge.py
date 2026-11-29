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
ORDER = (INVALID, MISSING, FAIL, PASS)
JUDGE_VERSION = "2026-11-29a"
TOL_LEVEL = 1e-8
G_FLOOR = 1e-8            # design/168 section 1: values below the tolerance's level are read as 1e-8 in g
G_LIMIT, OLD_LIMIT = 1.5, 1.1


def worst(statuses):
    statuses = list(statuses)
    if not statuses:
        return MISSING                                  # an empty set of measurements is never a pass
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
    """(status or None, run): MISSING if absent, FAIL / INVALID if it stopped, None if usable."""
    r = res.get(key)
    if r is None:
        return MISSING, None
    if r.get("failed") or r.get("blew"):
        return (FAIL if divergence_is_fail else INVALID), r
    # a run that stopped before its end without saying so (t < t_end, or fewer steps than asked) is not usable
    t, te, st_, sa = r.get("t"), r.get("t_end"), r.get("steps"), r.get("steps_asked")
    if finite(te) and finite(t) and t < te * (1 - 1e-9) - 1e-12:
        return INVALID, r
    if finite(sa) and finite(st_) and st_ < sa:
        return INVALID, r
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
