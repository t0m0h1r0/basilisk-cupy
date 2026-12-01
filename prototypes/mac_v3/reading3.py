"""#319 V-3's reading (design/319 17.5, 17.6, 17.6a (3); the words of each row fixed before any value). The input is
a dict of rows of run records; every record has a ``status`` among DONE, STOPPED, NONFINITE, UNCONVERGED,
INTERRUPTED, CRASHED (17.6a (3)'s words), and None for a run that has no record. Premise flags of a DONE run:
``points_ok`` (the planned steps all recorded), ``time_premise`` and ``seed_premise`` (False when not met).

Rows (★: stop rows; ◆: the design check of the oblique angles; the others are records):
  Y1      [{"status", "div_max"}]                                ★ div_max <= 1e-8 (planned configurations given)
  Y2_0    [{"status", "vmax_t1"}]                                ★ (G-exact, 0 degrees, U runs) vmax_t1 <= 1e-8
  Y2_obl  [{"status", "vmax_t1"}]                                ◆ (G-exact, oblique, U runs) <= 1e-8
  Y3_U    [{"status", "parasitic", "drift"}]                     ★ each <= 1e-8
  Y3_seed [seeded_state]   ★ design/319 17.9 (4): cases.r0_eval_seeded.seeded_state's word per placement, mapped by
                           ``seeded_word`` (PASS in; FAIL by divergence fails; other FAIL out; INVALID / MISSING not
                           confirmed); the row's word is the worse with Y3_U's
  Y2_seed [seeded_state]   a record row (17.9 (4)): a FAIL by divergence raises "F に上げる"
  Y4      R7 (design/264 2.5, 7.3; 17.5): see ``y4``
  Y5_i    [{"status", "mass", "momentum", "div"}]                ★ 1e-10, 1e-9, 1e-8
  Y5_ii   {time: [L2 at N = 32, 64, 128, 256]}                   ★ strictly decreasing at every time
  records [{"status"}]     STOPPED / NONFINITE -> the "F に上げる" flag; the conclusion unchanged
Each ★ / ◆ row may carry ``prediction_miss`` (recorded only).

Order (17.6, 17.6a (3)): a ★ excess or a ★ STOPPED / NONFINITE stops (不成立), whatever else is missing (row 21);
a Y4 FAIL stops (row 22: the divergence row above the missing row); a ◆ excess / STOPPED / NONFINITE -> "止めて、D に
戻す" and the conclusion "確かめられない" (never 不成立), unless a ★ row fails (row 23); otherwise a missing / not
completed / premise-failed run -> "確かめられない". A CRASHED run in a ★ / ◆ / Y4 row adds the flag "止めて F に上げる"
(17.6a (3)); in Y4 it reads INVALID.
"""

from __future__ import annotations

import math

LIMITS = {"Y1": {"div_max": 1e-8}, "Y2_0": {"vmax_t1": 1e-8}, "Y2_obl": {"vmax_t1": 1e-8},
          "Y3_U": {"parasitic": 1e-8, "drift": 1e-8}, "Y5_i": {"mass": 1e-10, "momentum": 1e-9, "div": 1e-8}}
BAD_STATUS = ("STOPPED", "NONFINITE")
NOT_DONE = ("UNCONVERGED", "INTERRUPTED", "CRASHED")


def _unconverged(r):
    """C's important 1: a run whose recorded solves have an unconverged one (``solves``) reads as UNCONVERGED."""
    sol = (r or {}).get("solves") or {}
    return any((v or {}).get("unconverged") or (v or {}).get("nonfinite") for v in sol.values())


def _norm_status(r):
    if r is not None and r.get("status") == "DONE" and _unconverged(r):
        return dict(r, status="UNCONVERGED")
    return r


def _premises_ok(r):
    return r.get("points_ok", True) and r.get("time_premise", True) and r.get("seed_premise", True)


def star_row(name, runs, planned=None):
    """One ★ / ◆ row of value limits: "in", "out", "failed" (STOPPED / NONFINITE), "unconfirmed"; and CRASHED."""
    lim = LIMITS[name]
    runs = [_norm_status(r) for r in runs]
    crashed = any(r is not None and r.get("status") == "CRASHED" for r in runs)
    if any(r is not None and r.get("status") in BAD_STATUS for r in runs):
        return "failed", crashed
    done = [r for r in runs if r is not None and r.get("status") == "DONE"]
    if any(any(not math.isfinite(r[k]) or r[k] > v for k, v in lim.items()) for r in done):
        return "out", crashed
    if (len(done) < len(runs) or any(not _premises_ok(r) for r in done)
            or (planned is not None and len(runs) < planned)):
        return "unconfirmed", crashed
    return "in", crashed


def seeded_word(state):
    """design/319 17.9 (4): seeded_state's word (cases.r0_eval_seeded) -> V-3's: PASS -> "in"; FAIL by a run that
    diverged -> "failed" (不成立 → 止める); any other FAIL (both g > 1.5, U above the absolute condition) -> "out"
    (悪い側の外れ → 止める); INVALID, MISSING, anything else -> "unconfirmed"."""
    st = (state or {}).get("status")
    if st == "PASS":
        return "in"
    if st == "FAIL":
        return "failed" if "diverged" in str(state.get("why", "")) else "out"
    return "unconfirmed"


def y3_seed(states):
    """Y3's seeded rows (one seeded_state per placement): the worse word, 不成立 > 悪い側の外れ > 確かめられない > 要件の内
    (17.9 (4)); none -> unconfirmed."""
    words = [seeded_word(s) for s in states]
    if not words:
        return "unconfirmed"
    for w in ("failed", "out", "unconfirmed"):
        if w in words:
            return w
    return "in"


def y2_seed_flag(states):
    """Y2's seeded runs are a record row (17.9 (4)): a FAIL by divergence raises the flag only."""
    return any((s or {}).get("status") == "FAIL" and "diverged" in str(s.get("why", "")) for s in states)


def y5_ii(series, need=4):
    """{time: [L2 over N = 32, 64, 128, 256]}: strictly decreasing at every time -> in; None / short -> unconfirmed.
    need = 2: stage 1's line (17.6a (2): N = 32 -> 64 decreasing at the three times)."""
    if not series:
        return "unconfirmed"
    for vals in series.values():
        if vals is None or len(vals) < need or any(v is None for v in vals):
            return "unconfirmed"
        if any(not (b < a) for a, b in zip(vals, vals[1:])):
            return "out"
    return "in"


def _status_class(r):
    r = _norm_status(r)
    if r is None:
        return "MISSING"
    s = r.get("status")
    if s == "STOPPED":
        return "FAIL"
    if s in ("UNCONVERGED", "NONFINITE", "INTERRUPTED", "CRASHED"):
        return "INVALID"
    if s != "DONE":
        return "MISSING"
    return None


def y4(data):
    """R7 (17.5): data = {"positions": {pos: {"U": run, "perturbed": [3 runs], "tolerance": [2 runs]}} (planned 5),
    "existing": {"i": {"parasitic", "drift", "spread_parasitic", "spread_drift", "runs": [...]}, "ii": {...}},
    "parasitic_by_n": [worst over the positions at N = 32, 64, 128]}; a run: {"status", "parasitic", "drift"}.
    Returns (word, crashed): FAIL / INVALID / MISSING / PASS (the order of design/264 2.5)."""
    pos = data.get("positions", {})
    runs = []
    for p in pos.values():
        runs += [p.get("U")] + list(p.get("perturbed", [None] * 3)) + list(p.get("tolerance", [None] * 2))
    for e in data.get("existing", {}).values():
        runs += list(e.get("runs", []))
    crashed = any(r is not None and r.get("status") == "CRASHED" for r in runs)
    classes = [_status_class(r) for r in runs]
    if "FAIL" in classes:
        return "FAIL", crashed
    if "INVALID" in classes:
        return "INVALID", crashed
    complete = (len(pos) == 5 and all(len(p.get("perturbed", [])) == 3 and len(p.get("tolerance", [])) == 2
                                      for p in pos.values()) and set(data.get("existing", {})) == {"i", "ii"})
    if "MISSING" in classes or not complete or not data.get("parasitic_by_n"):
        return "MISSING", crashed
    ex = data["existing"]

    def worse(par, dri):
        return any(par > e["parasitic"] + e["spread_parasitic"] or dri > e["drift"] + e["spread_drift"]
                   for e in ex.values())
    par_u = max(p["U"]["parasitic"] for p in pos.values())
    dri_u = max(p["U"]["drift"] for p in pos.values())

    def med(xs):
        return sorted(xs)[1]
    par_m = max(med([r["parasitic"] for r in p["perturbed"]]) for p in pos.values())
    dri_m = max(med([r["drift"] for r in p["perturbed"]]) for p in pos.values())
    byn = data["parasitic_by_n"]
    mono = all(b < a for a, b in zip(byn, byn[1:]))
    if worse(par_u, dri_u) or worse(par_m, dri_m) or not mono:
        return "FAIL", crashed
    return "PASS", crashed


def read(rec, planned_y1=None, y5_ii_need=4):
    """The rows' readings and the V-3 conclusion with its action and flags."""
    out, flags = {}, []
    crash = False
    for name in ("Y1", "Y2_0", "Y3_U", "Y5_i"):
        v, c = star_row(name, rec.get(name, []), planned_y1 if name == "Y1" else None)
        out[name] = v
        crash |= c
    out["Y3_seed"] = y3_seed(rec.get("Y3_seed", []))
    out["Y5_ii"] = y5_ii(rec.get("Y5_ii"), y5_ii_need)
    v, c = star_row("Y2_obl", rec.get("Y2_obl", []))
    out["Y2_obl"] = v
    crash_diamond = c
    y4w, c4 = y4(rec.get("Y4", {}))
    out["Y4"] = y4w
    star = [out[k] for k in ("Y1", "Y2_0", "Y3_U", "Y3_seed", "Y5_i", "Y5_ii")]
    rec_rows = rec.get("records", [])
    if any(r is not None and r.get("status") in BAD_STATUS for r in rec_rows) or y2_seed_flag(rec.get("Y2_seed", [])):
        flags.append("F に上げる（記録の行の発散・非有限）")
    if crash or c4 or crash_diamond:
        flags.append("止めて F に上げる（CRASHED）")
    preds = [k for k in rec.get("prediction_miss", [])]
    if any(s == "out" for s in star):
        word, concl = "悪い側の外れ → 止める", "不成立"
    elif any(s == "failed" for s in star):
        word, concl = "不成立 → 止める", "不成立"
    elif y4w == "FAIL":
        word, concl = "FAIL → 止める", "不成立"
    elif out["Y2_obl"] in ("out", "failed"):
        word, concl = "止めて、D に戻す", "確かめられない"
    elif any(s == "unconfirmed" for s in star) or out["Y2_obl"] == "unconfirmed" or y4w in ("INVALID", "MISSING"):
        word = "確かめられない"
        if y4w in ("INVALID", "MISSING") and all(s == "in" for s in star) and out["Y2_obl"] == "in":
            word = y4w
        concl = "確かめられない"
    else:
        word, concl = "要件の内", "成立"
    return {"rows": out, "word": word, "conclusion": concl, "flags": flags, "prediction_miss": preds}


# --- the seeded runs (design/319 16.2; Y0-5): the reference implementation, called as is --------------------------------
def _seed_module():
    import importlib.util
    import pathlib

    p = pathlib.Path(__file__).resolve().parents[2] / "design" / "checks" / "319_v3_seed_rule.py"
    spec = importlib.util.spec_from_file_location("seed_rule", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_SEED = None


def seed_plan(n0, probe, uref=1.0, t_end=8.0, probe_run=None):
    """(state, s1, s2, c): the reference's plan; what it does not look at (17.3 Y0-5) is checked first: a probe run's
    status (STOPPED / NONFINITE -> 不成立（発散）, other not DONE -> 確かめられない) and its points."""
    global _SEED
    _SEED = _SEED or _seed_module()
    if probe_run is not None:
        st = probe_run.get("status")
        if st in BAD_STATUS:
            return _SEED.DIVERGED, None, None, float("nan")
        if st != "DONE" or not probe_run.get("points_ok", True):
            return "確かめられない", None, None, float("nan")
    return _SEED.plan(n0, probe, uref=uref, t_end=t_end)


def seed_verdict(run1, run2, n0, t_end=8.0, uref=1.0, runs=None):
    """(word, details): the reference's verdict (n0' as the noise line) after the checks it does not make: the runs'
    status (STOPPED / NONFINITE -> 不成立（発散）; UNCONVERGED / INTERRUPTED / CRASHED / missing -> 確かめられない) and
    the recorded points (``points_ok``)."""
    global _SEED
    _SEED = _SEED or _seed_module()
    for r in runs or []:
        if r is None:
            return "確かめられない（本の欠け）", {}
        if r.get("status") in BAD_STATUS:
            return _SEED.DIVERGED, {}
        if r.get("status") != "DONE":
            return "確かめられない（求解・中断）", {}
        if not r.get("points_ok", True):
            return "確かめられない（記録の点の不足）", {}
    return _SEED.verdict(run1, run2, n0, t_end=t_end, uref=uref)
