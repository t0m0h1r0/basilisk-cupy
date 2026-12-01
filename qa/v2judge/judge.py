"""E (QA, basilisk-cupy #185): an independent judge of the V-2 production records.

    python judge.py <records.json[.gz]> [--out judge.json]

Written from design/319 sections 12.3, 12.4, 12.5 and 12.14 (main 9949be1); it imports nothing of the prototype and not
design/checks/319_v2_reading.py.  Only the record FORMAT (field names) follows the prototype's runner.

Two separate results:
  * "verdict_12_5" -- the pre-registered judgement of V-2 (the only one that counts);
  * "posthoc_sigma_12_14" -- sigma and the classes A-D, added DURING the production run (post hoc); it never changes
    the verdict.  Class A means only "no growth seen in the seeded component (mainly mode 8)", not "no unstable mode".
Not checked here: the method's approval (12.6; E confirmed it on PR #364 at 4cb665d), the discretisation, the cost.
Taken from the record's own summaries (not recomputable from the stored series): the divergence of W3 / W4, the
errors of W3, W3's slowest time, W2's maxima (its series is thinned).
"""

from __future__ import annotations

import gzip
import json
import math
import sys
from collections import Counter

import numpy as np

WITHIN, WORSE, FAIL, UNCONF = "within", "beyond-requirement (stop)", "failed: diverged/stopped (stop)", "not confirmed"
EPS_REL = 1e-9


def nsteps(t_end, dt):
    x = t_end / dt
    k = round(x)
    return int(k) if abs(x - k) <= EPS_REL * max(1.0, abs(x)) else int(math.ceil(x))


def sig(*a):
    return tuple(round(float(v), 12) if isinstance(v, (int, float)) and not isinstance(v, bool) else
                 (tuple(round(float(q), 12) for q in v) if isinstance(v, (list, tuple)) else v) for v in a)


# ---------------------------------------------------------------------------------------------------------------------
# the planned list, rebuilt from 12.3
GRIDS = (32, 64)
US = ((1.0, 0.0), (0.0, 1.0), (1.0, 0.37))
W3_RATIOS = ((1.0, 1.0), (1.0, 55.0), (1000.0, 55.0), (1000.0, 1.0))
W3_POS = ("face", "centre", "0.3h")
OFFS = (0.0, 0.001, 0.01)
RATIOS = (100.0, 300.0, 1000.0)
VISCS = (55.0, 1.0)


def planned():
    P = {}
    for n in GRIDS:
        for tol in (1e-10, 1e-12):
            P[("W1",) + sig(n, tol)] = {}
    for layer in ("cell", "face"):
        for U in US:
            for v in (False, True):
                for n in (32, 64, 128):
                    P[("W2",) + sig(layer, U, v, n)] = {}
    for U in US:
        for v in (False, True):
            for n in GRIDS:
                for cfl in (0.5, 0.4999):
                    P[("W2a",) + sig(U, v, n, cfl)] = {}
    for kind in ("couette", "poiseuille"):
        for ratio in W3_RATIOS:
            for pos in W3_POS:
                for n in (16, 32, 64, 128):
                    for shear in ("harmonic_line", "arithmetic_cell"):
                        P[("W3",) + sig(kind, ratio, pos, n, shear)] = {}
    for n in GRIDS:
        for ratio in RATIOS:
            for visc in VISCS:
                for off in OFFS:
                    P[("W4",) + sig(n, ratio, visc, off, 0.098)] = {}
                    for dtn in (0.29, 0.5, 1.0):
                        P[("W4r",) + sig(n, ratio, visc, off, dtn)] = {}
                    if ratio == 1000.0 and off in (0.0, 0.01):
                        for dtn in (0.057, 0.031) + ((0.0098,) if n == 32 else ()):
                            P[("W4r",) + sig(n, ratio, visc, off, dtn)] = {}
        P[("W4p",) + sig(n, 1.0, 55.0, 0.0, 0.098)] = {}
        for V in (0.1, 0.02):
            for seed in (0.0, 1e-9):
                P[("W4m",) + sig(V, n, seed)] = {}
    return P


def identify(key, r):
    row = key.split("|")[0]
    kw = r.get("kw") or {}
    if row == "W1":
        return (row,) + sig(kw["n"], kw["tol"])
    if row == "W2":
        return (row,) + sig(kw["layer"], kw["U"], kw["viscous"], kw["n"])
    if row == "W2a":
        return (row,) + sig(kw["U"], kw["viscous"], kw["n"], kw["cfl"])
    if row == "W3":
        return (row,) + sig(kw["kind"], kw["ratio"], kw["position"], kw["n"], kw["shear"])
    if row in ("W4", "W4r", "W4p"):
        c = kw["cfg"]
        if c.get("kind", "poiseuille") != "poiseuille" or c.get("explicit_force"):
            return ("other", key)
        return (row,) + sig(c["n"], c["ratio"], c["visc"], c["offset"], c["dtn"])
    if row == "W4m":
        return (row,) + sig(kw["V"], kw["n"], kw["seed"])
    return ("other", key)


def status(r):
    if r is None:
        return "missing"
    if r.get("error"):
        return "tool-error"          # an exception of the runner: a missing run, not a divergence
    return "ok"


def finite(*arrays):
    return all(np.isfinite(np.asarray(a, float)).all() for a in arrays)


# ---------------------------------------------------------------------------------------------------------------------
# stop rows
def basic(r, steps_expected, series_len_expected=None):
    """None if the run can be read, else (reading, why)."""
    s = status(r)
    if s != "ok":
        return UNCONF, s
    if r.get("blew"):
        return FAIL, "blew: %s" % str(r["blew"])[:60]
    if r.get("steps") != steps_expected:
        return UNCONF, "record count %s != planned %d" % (r.get("steps"), steps_expected)
    ser = r.get("series")
    if series_len_expected is not None and (ser is None or len(ser) != series_len_expected):
        return UNCONF, "series length %s != %d" % (None if ser is None else len(ser), series_len_expected)
    if ser is not None and not finite([[x for x in p if isinstance(x, (int, float))] for p in ser]):
        return FAIL, "non-finite"
    return None


def thinned(n):
    k = max(1, n // 2000)
    return len(range(0, n, k))


def lim(value, bound):
    if value is None:
        return UNCONF
    if not np.isfinite(value):
        return FAIL
    return WITHIN if value <= bound else WORSE


def judge_w1_w2(runs_by_id):
    rows = {"W1": [], "W2": [], "W2a": []}
    A = {"divergence": [], "mass": [], "momentum": []}
    for ident in planned():
        row = ident[0]
        if row not in rows:
            continue
        r = runs_by_id.get(ident)
        if row == "W1":
            n, tol = ident[1], ident[2]
            n = int(n)
            dt = 0.25 / n
            T = 1.0 / 0.37
            steps = nsteps(T, dt)
            slen = thinned(steps)
            idx_div, idx_mom = 3, 4
        elif row == "W2":
            n = int(ident[4])
            dt = 0.25 / n
            steps = nsteps(10.0, dt)
            slen = thinned(steps)
            tol, idx_div, idx_mom = 1e-10, 4, 3
        else:
            U, n, cfl = ident[1], int(ident[3]), ident[4]
            dt = cfl / n / max(abs(U[0]), abs(U[1]))
            t_end = max(10.0, 600 * dt)
            steps = nsteps(t_end, dt)
            slen = steps
            tol, idx_div, idx_mom = 1e-10, 4, 3
        bad = basic(r, steps, slen)
        if bad:
            rows[row].append((ident, bad[0], bad[1]))
            for k in A:
                A[k].append((ident, UNCONF if bad[0] != FAIL else FAIL, bad[1]))
            continue
        ser = r["series"]
        dev = max(r.get("dev_max", math.nan), max(p[1] for p in ser))
        reading = lim(dev, 1e-8)
        extra = {"dev": dev}
        if row == "W2a" and reading == WITHIN:
            t = np.array([p[0] for p in ser])
            x = np.maximum(np.array([p[1] for p in ser]), 1e-8)
            t_end = max(10.0, 600 * dt)
            m = [x[(t > t_end * k / 8) & (t <= t_end * (k + 1) / 8 + (dt if k == 7 else 0))].max() for k in range(8)]
            g = max(m[k] / m[j] for j in range(1, 8) for k in range(j + 1, 8))
            old = x[t > t_end / 2].max() / x[t <= t_end / 2].max()
            extra.update(g=float(g), old=float(old))
            if not (g <= 1.5 and old <= 1.1):
                reading = WORSE
        rows[row].append((ident, reading, extra))
        A["divergence"].append((ident, lim(max(r.get("div_max", math.nan), max(p[idx_div] for p in ser)), 1e-8), None))
        if tol == 1e-10:
            A["mass"].append((ident, lim(max(r.get("mass_max", math.nan), max(p[2] for p in ser)), 1e-10), None))
            A["momentum"].append((ident, lim(max(r.get("momentum_max", math.nan), max(p[idx_mom] for p in ser)), 1e-9), None))
        else:        # 12.4: momentum / mass read on the tolerance 1e-10 runs
            A["mass"].append((ident, lim(r.get("mass_max"), 1e-10), None))
    return rows, A


def w1_gate(runs_by_id):
    out = {}
    for n in GRIDS:
        a, b = runs_by_id.get(("W1",) + sig(n, 1e-10)), runs_by_id.get(("W1",) + sig(n, 1e-12))
        if status(a) != "ok" or status(b) != "ok" or a.get("blew") or b.get("blew"):
            out[n] = None
            continue
        T = 1.0 / 0.37

        def late_early(r):
            t = np.array([p[0] for p in r["series"]])
            x = np.array([p[1] for p in r["series"]])
            return float(x[t > 0.72 * T].max()), float(x[t <= 0.72 * T].max())
        la, ea = late_early(a)
        lb, _ = late_early(b)
        out[n] = {"late": la, "early": ea, "late_1e-12": lb, "same_as_247": bool(la >= 10 * ea and la >= 1e-10 and lb > la / 10)}
    return {"per_grid": out, "triggered": any(v and v["same_as_247"] for v in out.values()),
            "complete": all(v is not None for v in out.values())}


def judge_w3(runs_by_id):
    groups, A = [], []
    for kind in ("couette", "poiseuille"):
        for ratio in W3_RATIOS:
            for pos in W3_POS:
                rs = [runs_by_id.get(("W3",) + sig(kind, ratio, pos, n, "harmonic_line")) for n in (16, 32, 64, 128)]
                ident = ("W3", kind, ratio, pos)
                bad = None
                for n, r in zip((16, 32, 64, 128), rs):
                    st = status(r)
                    if st != "ok":
                        bad = bad if bad and bad[0] == FAIL else (UNCONF, st)
                        A.append((ident, UNCONF, st))
                        continue
                    if r.get("blew") or not finite([[e["max"], e["L2"]] for e in r.get("errors", [])] or [[0.0]]):
                        bad = (FAIL, "blew / non-finite")
                        A.append((ident, FAIL, "blew"))
                        continue
                    planned_steps = nsteps(r["tau"], 0.069 / n) if r.get("tau") else None
                    if r.get("steps") != planned_steps or len(r.get("errors", [])) != 3:
                        bad = bad if bad and bad[0] == FAIL else (UNCONF, "record count / samples")
                        A.append((ident, UNCONF, "record count"))
                        continue
                    A.append((ident, lim(r.get("div_max"), 1e-8), None))
                if bad:
                    groups.append((ident, bad[0], bad[1]))
                    continue
                ok = True
                for i in range(3):
                    for q in ("max", "L2"):
                        e = [r["errors"][i][q] for r in rs]
                        if max(e) <= 1e-11:
                            continue
                        ok = ok and all(e[k + 1] < e[k] for k in range(3))
                groups.append((ident, WITHIN if ok else WORSE, None))
    return groups, A


# ---------------------------------------------------------------------------------------------------------------------
# (vii) -- own implementation
def series(p):
    s = p["series"]
    if isinstance(s, np.ndarray):
        return s[:, 0].astype(float), s[:, 1].astype(float), s[:, 2].astype(float)
    return (np.array([x[0] for x in s], float), np.array([x[1] for x in s], float), np.array([x[2] for x in s], float))


def intervals(t, x, t_end):
    out = []
    for k in range(8):
        a, b = t_end * k / 8, t_end * (k + 1) / 8
        m = (t >= a) & (t <= b * (1 + 1e-12))   # both edges closed, as design/checks/319_v2_reading.py
        out.append(float(x[m].max()) if m.any() else math.nan)
    return np.array(out), np.array([t_end * (k + 0.5) / 8 for k in range(8)])


def read_part(p, dtn, n, t_long):
    """(status, t, xu, df) of one seeded or unseeded run; read on [0, 8] (+ the step that passes 8)."""
    if p is None:
        return "missing", None, None, None
    if p.get("blew"):
        return "diverged", None, None, None
    t, xu, df = series(p)
    if not finite(t, xu, df):
        return "diverged", None, None, None
    dt = dtn / n
    if p.get("steps") != nsteps(t_long, dt) or len(t) != nsteps(t_long, dt):
        return "gap", None, None, None
    keep = t <= nsteps(8.0, dt) * dt * (1 + 1e-12)
    if not keep.any() or t[keep].max() < 8.0 * (1 - 1e-9):
        return "short", None, None, None
    keep = t <= 8.0 * (1 + 1e-9)
    return "ok", t[keep], xu[keep], df[keep]


def n0_of(r, dtn, n, t_long, window=8.0):
    st, t, xu, _ = read_part(r.get("S0"), dtn, n, t_long)
    if st != "ok":
        return st, None
    return "ok", float(xu[t <= window / 8 + 1e-9].max())


def vii(r, dtn, n, t_long):
    """The W4 word of one configuration, from the raw series."""
    st, n0 = n0_of(r, dtn, n, t_long)
    if st == "diverged":
        return "diverged", {}
    if st != "ok":
        return "unread(" + st + ")", {}
    if n0 > 1e-9:
        return "noise>1e-9", {"n0": n0}
    s1 = max(1e-12, 100 * n0)
    att = r.get("attempts") or []
    if not att:
        return "unread(no seeded runs)", {"n0": n0}
    last = att[-1]
    s_used = last.get("s1")
    expected = s1 * (10 ** (len(att) - 1))
    if s_used is None or abs(s_used - expected) > 1e-6 * expected or len(att) > 2:
        return "unread(seed rule broken)", {"n0": n0, "s1_used": s_used, "s1_expected": expected}
    ms, sg, gs, abs_ok, valid = [], [], [], [], []
    for name in ("S1", "S2"):
        st, t, xu, df = read_part(last.get(name), dtn, n, t_long)
        if st == "diverged":
            return "diverged", {"n0": n0}
        if st != "ok":
            return "unread(" + st + ")", {"n0": n0}
        m, tc = intervals(t, xu, 8.0)
        if not np.isfinite(m).all():
            return "unread(empty interval)", {"n0": n0}
        ms.append(m)
        fl = np.maximum(m, 1e-9)
        gs.append(max(fl[k] / fl[j] for j in range(1, 8) for k in range(j + 1, 8)))
        sg.append(float(np.polyfit(tc[1:], np.log(m[1:]), 1)[0]) if (m[1:] > 0).all() else math.nan)
        abs_ok.append(bool(xu.max() <= 1e-6 and df.max() <= 1e-6))
        valid.append(bool(m[0] > 0 and m[0] >= 30 * n0))
    info = {"n0": n0, "s1": s_used, "g": max(gs), "sigma": sg}
    if not all(valid):
        return "INVALID", info
    if not all(abs_ok):
        return "absolute-limit-exceeded", info
    ratio = ms[1][1:] / ms[0][1:]
    grow = bool(sg[0] > 0.05 and sg[1] > 0.05 and abs(sg[0] - sg[1]) <= 0.2 * max(sg) and ratio.min() >= 3 and ratio.max() <= 30)
    if max(gs) <= 1.5 and not grow:
        return "no-growth", info
    if max(gs) > 1.5 and grow:
        return "grows", info
    return "disagreement", info


WORD = {"no-growth": WITHIN, "grows": WORSE, "absolute-limit-exceeded": WORSE, "diverged": FAIL}


def judge_w4(runs_by_id):
    rows, A = [], []
    for ident in planned():
        if ident[0] != "W4":
            continue
        _, n, ratio, visc, off, dtn = ident
        n = int(n)
        r = runs_by_id.get(ident)
        if status(r) != "ok":
            rows.append((ident, UNCONF, status(r)))
            A.append((ident, UNCONF, status(r)))
            continue
        t_long = 16.0 if (ratio == 1000.0 and off == 0.0) else 8.0
        word, info = vii(r, dtn, n, t_long)
        rows.append((ident, WORD.get(word, UNCONF), dict(info, word=word)))
        parts = [r.get("S0")] + ([r["attempts"][-1].get("S1"), r["attempts"][-1].get("S2")] if r.get("attempts") else [])
        for p in parts:
            if p is None or p.get("blew"):
                continue
            A.append((ident, lim(p.get("div_max_t8"), 1e-8), None))
    return rows, A


def combine(readings):
    if not readings:
        return UNCONF
    if FAIL in readings:
        return FAIL
    if WORSE in readings:
        return WORSE
    return WITHIN if all(x == WITHIN for x in readings) else UNCONF


# ---------------------------------------------------------------------------------------------------------------------
# 12.14 (post hoc, never part of the verdict)
def sigma_book(m, tc, n0, abs_ok, completed=8):
    """sigma of one seeded run from its 8 interval maxima over [0, 8] (m[0] is k = 1). Returns a dict."""
    ks = list(range(1, completed))                                  # k = 2 .. completed
    if len(ks) < 1 or not np.isfinite(m[ks]).all():
        return {"kind": "unreadable", "why": "too few completed intervals"}
    above = [k for k in ks if m[k] >= 30 * n0]

    def slope(idx):
        idx = [k for k in idx if m[k] > 0]
        return float(np.polyfit(tc[idx], np.log(m[idx]), 1)[0]) if len(idx) >= 2 else None
    s_all = slope(ks)
    contiguous = not above or above == list(range(above[0], above[0] + len(above)))
    out = {"all_k_slope": s_all, "above": [k + 1 for k in above], "contiguous": contiguous}
    if len(above) >= 3:
        if not contiguous:      # 12.14: dropped below and exceeded again -> record it, class D (sigma kept as a record)
            return dict(out, kind="class-D", why="exceeds 30 n0 again after dropping below (not contiguous)", sigma_record=slope(above))
        return dict(out, kind="sigma", sigma=slope(above))
    head = list(range(1, 1 + len(above)))
    decayed = above and above == head or (not above and m[0] >= 30 * n0)
    if decayed:
        tail = [k for k in ks if k not in above]
        s_tail = slope(tail)
        rising = (s_all is not None and s_all > 0.05) or (s_tail is not None and s_tail > 0.05)
        if completed < 8 or not abs_ok:
            return dict(out, kind="unreadable", why="decayed but incomplete or absolute limit exceeded", tail_slope=s_tail)
        if rising:
            return dict(out, kind="class-D", why="rising inside the noise", tail_slope=s_tail)
        return dict(out, kind="not-seen", why="decayed into the noise", tail_slope=s_tail)
    if not above:
        if s_all is not None and s_all > 0.05:
            return dict(out, kind="class-D", why="noise level only, rising")
        return dict(out, kind="not-seen", why="noise level only")
    return dict(out, kind="unreadable", why="fewer than 3 intervals above 30 n0 (not a decay from k = 2)")


def book_from_record(r, dtn, n, t_long):
    s0 = r.get("S0")
    att = r.get("attempts") or []
    s1run = att[-1].get("S1") if att else None
    if s0 is None or s1run is None or s0.get("blew"):
        return {"kind": "unreadable", "why": "no noise level or no seeded run"}
    t0, x0, _ = series(s0)
    n0 = float(x0[t0 <= 1.0 + 1e-9].max())
    t, xu, df = series(s1run)
    ok = np.isfinite(xu)
    t, xu, df = t[ok], xu[ok], df[ok]
    keep = t <= 8.0 + 1e-9
    m, tc = intervals(t[keep], xu[keep], 8.0)
    broke = bool(s1run.get("blew")) or not ok.all()
    t_break = float(t.max()) if broke else None
    completed = 8 if not broke else int(min(8, math.floor(t_break + 1e-9)))
    abs_ok = bool(keep.any() and np.nanmax(xu[keep]) <= 1e-6 and np.nanmax(df[keep]) <= 1e-6)
    out = sigma_book(m, tc, n0, abs_ok, completed)
    out.update(n0=n0, broke_at=t_break)
    dt = dtn / n
    fac = np.array([p[4] for p in s1run["series"] if p[0] >= 2.0 and len(p) > 4 and p[4] is not None], float)
    fac = fac[np.isfinite(fac) & (fac > 0)]
    if fac.size:
        step = float(math.log(np.median(fac)) / dt)
        out["sigma_step"] = step
        if out.get("sigma") is not None and out["sigma"] > 0.05 and abs(step - out["sigma"]) > 0.2 * out["sigma"]:
            out["two_estimates_differ"] = True
    if out.get("sigma") is not None:
        out["gamma_minus_1"] = math.expm1(out["sigma"] * dt)
    return out


def classify(books):
    """books: [(dtn, book)] of one configuration. A / B / C / D (12.14)."""
    books = sorted(books, key=lambda b: -b[0])                     # largest dt first
    vals = []
    for dtn, b in books:
        if b["kind"] == "sigma":
            vals.append((dtn, b["sigma"], b["gamma_minus_1"]))
        elif b["kind"] == "not-seen":
            vals.append((dtn, None, None))
        else:
            return "D", "a time step is not readable (%s)" % b.get("why", b["kind"])
    if not vals:
        return "D", "no runs"
    small = lambda v: v[1] is None or v[1] <= 0.05                  # noqa: E731
    if all(small(v) for v in vals):
        return "A", "no growth seen at any measured dt"
    if len(vals) >= 2 and small(vals[-1]) and small(vals[-2]) and not small(vals[0]):
        return "B", "growth at the large dt, <= 0.05 at the two smallest"
    first, last = vals[0], vals[-1]
    if not small(first) and not small(last):
        g = [v[2] for v in vals if v[2] is not None]
        if all(g[i + 1] < g[i] for i in range(len(g) - 1)) and last[1] > 0.5 * first[1]:
            return "C", "per-step growth falls, growth per unit time stays"
    return "D", "none of A-C"


def posthoc(runs_by_id):
    configs = {}
    for ident in planned():
        if ident[0] not in ("W4", "W4r"):
            continue
        _, n, ratio, visc, off, dtn = ident
        r = runs_by_id.get(ident)
        t_long = 16.0 if (ratio == 1000.0 and off == 0.0 and dtn in (0.098, 0.057, 0.031)) else 8.0
        b = {"kind": "unreadable", "why": status(r)} if status(r) != "ok" else book_from_record(r, dtn, int(n), t_long)
        configs.setdefault((n, ratio, visc, off), []).append((dtn, b))
    table = []
    for cfg, books in sorted(configs.items()):
        cls, why = classify(books)
        table.append({"N": cfg[0], "density_ratio": cfg[1], "viscosity_ratio": cfg[2], "offset": cfg[3], "class": cls, "why": why,
                      "dt_N": [d for d, _ in sorted(books, key=lambda b: -b[0])],
                      "books": [dict(b, dt_N=d) for d, b in sorted(books, key=lambda b: -b[0])]})
    w4m = []
    for V in (0.1, 0.02):
        for n in GRIDS:
            r0, r1 = runs_by_id.get(("W4m",) + sig(V, n, 0.0)), runs_by_id.get(("W4m",) + sig(V, n, 1e-9))
            ent = {"V": V, "N": n, "peak_jumps": "LOWER BOUND (the record is thinned)"}
            if status(r0) != "ok" or status(r1) != "ok":
                ent["sigma"] = "not readable (missing)"
                w4m.append(ent)
                continue
            jumps = r1.get("jumps") or []
            ent["max_jump_lower_bound"] = float(max(jumps)) if jumps else None
            for name, window in (("by_time_[0,20]", 20.0), ("by_crossings", 4.0 if V == 0.1 else 20.0)):
                t0 = np.array([p[0] for p in r0["series"]]); x0 = np.array([p[1] for p in r0["series"]])
                t = np.array([p[0] for p in r1["series"]]); x = np.array([p[1] for p in r1["series"]])
                if t.size == 0 or t.max() < window * (1 - 1e-2) or not finite(x, x0):
                    ent[name] = "not readable (short or broken)"
                    continue
                n0 = float(x0[t0 <= window / 8 + 1e-9].max())
                m, tc = intervals(t[t <= window + 1e-9], x[t <= window + 1e-9], window)
                b = sigma_book(m, tc, n0, True)
                if b.get("sigma") is not None:
                    b["sigma_times_h_over_V"] = b["sigma"] / n / V
                ent[name] = b
            w4m.append(ent)
    return {"label": "POST HOC (12.14, fixed during the production run). Not part of the V-2 verdict.",
            "meaning_of_A": "no growth seen in the seeded component (mainly mode 8) over the measured dt; it does not say that no unstable mode exists",
            "classes": dict(Counter(t["class"] for t in table)), "table": table, "W4m": w4m}


# ---------------------------------------------------------------------------------------------------------------------
def judge(records):
    runs = records.get("runs", records)
    by_id, extra = {}, []
    for key, r in runs.items():
        ident = identify(key, r) if (r.get("kw") is not None) else ("other", key)
        if ident in planned():
            by_id[ident] = r
        else:
            extra.append(key)
    rows, A = judge_w1_w2(by_id)
    w3, a3 = judge_w3(by_id)
    w4, a4 = judge_w4(by_id)
    A["divergence"] += a3 + a4
    all_rows = {"W1": rows["W1"], "W2": rows["W2"], "W2a": rows["W2a"], "W3": w3, "W4": w4,
                "A-divergence": A["divergence"], "A-mass": A["mass"], "A-momentum": A["momentum"]}
    readings = {k: combine([x[1] for x in v]) for k, v in all_rows.items()}
    gate = w1_gate(by_id)
    failed = any(v in (FAIL, WORSE) for v in readings.values())
    if failed:
        verdict = "V-2: NOT ESTABLISHED (a stop row fails)" + ("; the W1 gate also triggered" if gate["triggered"] else "")
    elif gate["triggered"]:
        verdict = "V-2: not confirmed (W1 gate: back to D before W2)"
    elif all(v == WITHIN for v in readings.values()):
        verdict = "V-2: ESTABLISHED (requires the method approval, 12.6: confirmed separately)"
    else:
        verdict = "V-2: not confirmed"
    commits = Counter(str(r.get("commit"))[:7] for r in by_id.values())
    P = planned()
    counts = {k: {"rows": dict(Counter(x[1] for x in v)),
                  "examples_not_within": [[list(map(str, x[0])), x[1], str(x[2])[:120]] for x in v if x[1] != WITHIN][:6]}
              for k, v in all_rows.items()}
    return {"verdict_12_5": {"verdict": verdict, "rows": readings, "detail": counts, "W1_gate": gate,
                             "planned": len(P), "found": len(by_id), "missing": len([k for k in P if k not in by_id]),
                             "unplanned_keys": len(extra), "commits": dict(commits)},
            "posthoc_sigma_12_14": posthoc(by_id)}


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return json.load(fh)


if __name__ == "__main__":
    out = judge(load(sys.argv[1]))
    if "--out" in sys.argv:
        with open(sys.argv[sys.argv.index("--out") + 1], "w") as fh:
            json.dump(out, fh, indent=1, default=str)
    v = out["verdict_12_5"]
    print(v["verdict"])
    print(json.dumps({"rows": v["rows"], "planned": v["planned"], "found": v["found"], "commits": v["commits"],
                      "W1_gate_triggered": v["W1_gate"]["triggered"]}, indent=1))
    print("post hoc classes:", out["posthoc_sigma_12_14"]["classes"], "--", out["posthoc_sigma_12_14"]["label"])
