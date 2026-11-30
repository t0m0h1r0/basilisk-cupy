"""#319 V-2: the seeded procedure of design/198 8.8 (vii) for one W4-type configuration (one job): the seed-0 run
(n0 = the first interval's max of the x-uniformity), then s1 = max(1e-12, 100 n0) and s2 = 10 s1; m_1 >= 30 n0 is
required, else both seeds x 10 once; n0 > 1e-9: no seeded runs (to F). The reading: design/checks/319_v2_reading.py."""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np

from prototypes.mac_v2.runs import series_of, w4

ROOT = pathlib.Path(__file__).resolve().parents[2]


def reading_module():
    spec = importlib.util.spec_from_file_location("v2_reading", ROOT / "design" / "checks" / "319_v2_reading.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _first_max(rec, t_end):
    t, xu, _ = series_of(rec)
    if t.size == 0:
        return None
    return float(xu[t <= t_end / 8 + 1e-12].max()) if (t <= t_end / 8 + 1e-12).any() else None


def run_seeded(cfg, t_end=8.0, read_t_end=8.0, one_seed=False):
    """cfg: the w4 keyword arguments (without seed / t_end). Returns the compound record."""
    R = reading_module()
    out = {"cfg": cfg, "t_end": t_end, "attempts": []}
    r0 = w4(seed=0.0, t_end=t_end, **cfg)
    out["S0"] = r0
    n0 = _first_max(r0, read_t_end) if not r0["blew"] else None   # the reading's first interval (PR #364 C's minor 1)
    out["n0"] = n0
    if r0["blew"]:
        out["reading"] = "不成立（発散）"
        return out
    if n0 is None or n0 > 1e-9:
        out["reading"] = "確かめられない（雑音）"
        return out
    s1 = max(1e-12, 100 * n0)
    if one_seed:                                              # 12.3 (PR #362): the record rows, seed 0 and s1 only
        a = w4(seed=s1, t_end=t_end, **cfg)
        t, xu, _ = series_of(a)
        m, tc = R.intervals(t, xu, t_end) if not a["blew"] and t.size and t.max() >= t_end * (1 - 1e-9) else (None, None)
        out["attempts"].append({"s1": s1, "S1": a})
        out["growth_rate_s1"] = R.slope(m, tc) if m is not None and (m > 0).all() else None
        out["reading"] = "記録（発散）" if a["blew"] else "記録"
        out["records_complete"] = a["steps"] == a.get("steps_planned", a["steps"]) or bool(a["blew"])
        return out
    for attempt in range(2):
        a = w4(seed=s1, t_end=t_end, **cfg)
        b = w4(seed=10 * s1, t_end=t_end, **cfg)
        v, d = R.verdict(series_of(a), series_of(b), n0, t_end=read_t_end)
        if a["blew"] or b["blew"]:                            # 12.5: a run recorded as diverged (stopped): fails
            v = "不成立（発散）"
        out["attempts"].append({"s1": s1, "S1": a, "S2": b, "reading": v,
                                "details": {k: (x if not isinstance(x, dict) else {kk: (list(vv) if isinstance(vv, np.ndarray) else vv) for kk, vv in x.items()}) for k, x in d.items()}})
        if v != "INVALID" or 10 * 10 * s1 > 1e-7:
            break
        s1 *= 10
    last = out["attempts"][-1]
    out["records_complete"] = all(x["steps"] == x.get("steps_planned", x["steps"]) or bool(x["blew"])
                                  for x in (last["S1"], last["S2"], r0))     # 12.6 Q6 (PR #362)
    v = last["reading"]
    out["reading"] = "確かめられない（INVALID）" if v == "INVALID" else v
    if t_end > read_t_end:                                    # the record reading on [0, t_end]
        a, b = out["attempts"][-1]["S1"], out["attempts"][-1]["S2"]
        out["reading_full"] = R.verdict(series_of(a), series_of(b), n0, t_end=t_end)[0]
    return out
