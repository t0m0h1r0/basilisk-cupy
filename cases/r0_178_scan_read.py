"""#178 / #291: the readings of design/178 section 14.3 (2nd edition + PR #294), applied mechanically to the scan
(cases.r0_178_scan). No new run.

Per job (placement x form), fixed before the results (#291, A's comment): "grows" = design/264 state FAIL with the
breakdown I; "does not grow" = state PASS; "undecided" = anything else. 11.2's verdicts are listed beside them.
Question 1 (45 degrees, m >= 3, per N, per form pair P0 / P0x and P2 / P2x) and question 2 (m = 0, per N, per axis-
fixed form): the rows of the tables; a combination in no row (and any "undecided" input) is "not in the table" and
goes back to D with its values.

    python -m cases.r0_178_scan_read 1     # docs/figures/r0_178_scan_1_read.json
"""

from __future__ import annotations

import json
import os
import sys

GROWS, NOT, UNDEC = "grows", "does not grow", "undecided"


def job_class(rec):
    from cases.r0_eval_seeded import breakdown, seeded_state

    if not rec or rec.get("error"):
        return UNDEC, {"why": "error" if rec else "absent"}
    st = seeded_state(rec)
    if st["status"] == "PASS":
        return NOT, st
    bd = breakdown(rec, st["status"], st)
    if st["status"] == "FAIL" and bd["class"] == "I":
        return GROWS, dict(st, breakdown=bd)
    return UNDEC, dict(st, breakdown=bd)


READ_STAGES = (1,)     # the tables of 14.3 are written for stage 1's phases (E's minor 3 on PR #296)


def record_missing(rec):
    """True when the job's record lacks a run or a field the reading needs (design/264's state MISSING, or the
    reading itself fails on it): such a job is incomplete (never "undecided") and is run again."""
    from cases.r0_eval_seeded import seeded_state

    try:
        st = seeded_state(rec)
        if st.get("status") == "MISSING":
            return True
        job_class(rec)
    except Exception:  # noqa: BLE001
        return True
    return False


def completeness(stage, doc):
    """The expected jobs of the stage (cases.r0_178_scan.jobs) against the file: (missing keys, errored keys)."""
    from cases.r0_178_scan import jobs, key

    from cases.r0_eval_seeded import sub_runs

    want = [key(j) for j in jobs(stage)]
    got = doc.get("jobs") or {}

    def bad(k):
        rec = got[k]
        if not isinstance(rec, dict) or not rec or rec.get("error") or not rec.get("seeded"):
            return True
        if record_missing(rec):                     # E's Major on PR #303: a run or a field absent is incomplete
            return True
        args = rec.get("case_args")                 # E's minor 2: the record must be the key's job
        if not isinstance(args, dict) or any(a not in args for a in ("stage", "theta", "n", "offset_cells", "form")) \
                or key(args) != k:
            return True
        return any(sub is not None and sub.get("error") for _, sub in (sub_runs(rec) or []))
    return [k for k in want if k not in got], [k for k in want if k in got and bad(k)]


def load(stage, doc=None):
    doc = doc if doc is not None else json.load(open(os.path.join("docs", "figures", "r0_178_scan_%d.json" % stage)))
    rows = []
    for k, rec in doc["jobs"].items():
        if not isinstance(rec, dict) or not isinstance(rec.get("case_args"), dict):
            continue                                # an empty / broken record: reported by completeness()
        a = rec["case_args"]
        try:
            cl, st = job_class(rec)
        except Exception:  # noqa: BLE001  (a broken record: reported by completeness, never read)
            continue
        att = (rec.get("attempts") or [{}])[-1]
        runs = {"U": rec.get("U"), "S1": att.get("S1"), "S2": att.get("S2")}
        rows.append({"key": k, "n": a["n"], "m": a["m"], "s": a["s"], "theta": a["theta"],
                     "offset_cells": a["offset_cells"], "form": a["form"], "class": cl,
                     "state": st.get("status"), "why": st.get("why"),
                     "breakdown": (st.get("breakdown") or {}).get("class"),
                     "g": {q: (v.get("g_S1"), v.get("g_S2")) for q, v in (st.get("quantities") or {}).items()},
                     "sigma": {nm: (r or {}).get("sigma") for nm, r in runs.items()},
                     "v11_2": {nm: (r or {}).get("verdict") for nm, r in runs.items()},
                     "eps": [x["eps"] for x in rec.get("attempts") or []],
                     "place": (rec.get("summary") or {}).get("place"),
                     "K": doc["static_K"].get("%s|%s|%s" % (a["theta"], a["n"], a["offset_cells"]))})
    return rows


def _get(rows, n, form, ms, ss):
    return [r for r in rows if r["n"] == n and r["form"] == form and r["m"] in ms and r["s"] in ss]


def _all(xs, c):
    return bool(xs) and all(x["class"] == c for x in xs)


def _incomplete(rows, n, forms, missing):
    """E's M1 on PR #296: a combination with a missing or errored job is not judged ("incomplete")."""
    bad = [k for k in missing if ("|n=%d|" % n) in k and any(k.endswith("|form=%s" % f) for f in forms)]
    return bad


def question1(rows, n, base, far, missing=()):
    bad = _incomplete(rows, n, (base, base + "x"), missing)
    if bad:
        return "incomplete (%d jobs missing or errored): no row" % len(bad), {"missing": bad}
    ms = (3, far)
    p0 = _get(rows, n, base, ms, (0.0,))
    pp = _get(rows, n, base, ms, (0.25, 0.5))
    px = _get(rows, n, base + "x", ms, (0.25, 0.5))
    vals = {"P_phase0": [(x["m"], x["class"]) for x in p0], "P_phase": [(x["m"], x["s"], x["class"]) for x in pp],
            "Px_phase": [(x["m"], x["s"], x["class"]) for x in px]}
    if any(x["class"] == UNDEC for x in p0 + pp + px):
        return "not in the table (an undecided job)", vals
    if any(x["class"] == GROWS for x in p0):
        return "row 4: phase 0 grows somewhere", vals
    if _all(p0, NOT) and _all(pp, GROWS):
        if _all(px, NOT):
            return "row 1: the phase decides, and its source is the axis tie switching (H-g)", vals
        if _all(px, GROWS):
            return "row 2: the phase decides, but not through the axis switching", vals
        return "not in the table (the controls mixed)", vals
    if _all(p0, NOT) and any(x["class"] == GROWS for x in pp) and any(x["class"] == NOT for x in pp):
        return "row 3: the phase alone does not decide (mixed with m)", vals
    return "not in the table", vals


def question2(rows, n, xform, far, missing=()):
    bad = _incomplete(rows, n, (xform,), missing)
    if bad:
        return "incomplete (%d jobs missing or errored): no row" % len(bad), {"missing": bad}
    m0 = _get(rows, n, xform, (0,), (0.25, 0.5))
    mf = _get(rows, n, xform, (3, far), (0.25, 0.5))
    vals = {"m0": [(x["s"], x["class"]) for x in m0], "m>=3": [(x["m"], x["s"], x["class"]) for x in mf]}
    if any(x["class"] == UNDEC for x in m0 + mf):
        return "not in the table (an undecided job)", vals
    if _all(m0, GROWS) and _all(mf, NOT):
        return "row 1: a corner growth apart from the axis switching (M-corner)", vals
    if _all(m0, NOT) and _all(mf, NOT):
        return "row 2: no separate corner growth at these places", vals
    if _all(m0, GROWS) and _all(mf, GROWS):
        return "row 3: the far places grow with the axis fixed (question 1, row 2)", vals
    return "not in the table", vals


def sigma_m_independence(rows, n, form, far):
    """The additional reading: same N, s: sigma independent of m (3 and far) within +-30 % (S1's sigma)."""
    out = {}
    for s in (0.25, 0.5):
        a = _get(rows, n, form, (3,), (s,))
        b = _get(rows, n, form, (far,), (s,))
        if a and b and a[0]["sigma"]["S1"] and b[0]["sigma"]["S1"]:
            sa, sb = a[0]["sigma"]["S1"], b[0]["sigma"]["S1"]
            out[str(s)] = {"m3": sa, "far": sb, "within_30pct": abs(sa - sb) <= 0.3 * max(abs(sa), abs(sb))}
    return out


def read(stage, doc):
    from cases.r0_178_scan import FAR

    if stage not in READ_STAGES:
        raise SystemExit("stage %d: the tables of design/178 14.3 are not written for it (only %s)"
                         % (stage, READ_STAGES))
    missing, errored = completeness(stage, doc)
    rows = load(stage, doc)
    res = {"stage": stage, "complete": not (missing or errored), "missing": missing, "errored": errored,
           "meta": doc.get("meta"), "jobs": sorted(rows, key=lambda r: (r["n"], r["form"], r["m"], r["s"])),
           "question1": {}, "question2": {}, "sigma_m": {}}
    for n in (32, 64):
        for base in ("P0", "P2"):
            res["question1"]["N=%d %s/%sx" % (n, base, base)] = question1(rows, n, base, FAR[n], missing + errored)
            res["question2"]["N=%d %sx" % (n, base)] = question2(rows, n, base + "x", FAR[n], missing + errored)
            for f in (base, base + "x"):
                res["sigma_m"]["N=%d %s" % (n, f)] = sigma_m_independence(rows, n, f, FAR[n])
    return res


def main():
    stage = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    if stage not in READ_STAGES:
        raise SystemExit("stage %d: the tables of design/178 14.3 are not written for it (only %s)"
                         % (stage, READ_STAGES))
    res = read(stage, json.load(open(os.path.join("docs", "figures", "r0_178_scan_%d.json" % stage))))
    missing, errored = res["missing"], res["errored"]
    with open(os.path.join("docs", "figures", "r0_178_scan_%d_read.json" % stage), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res["jobs"]:
        print("N=%d %-3s m=%-2s s=%-4s %-14s state %-7s bd %-4s sigma S1 %s 11.2 %s K %s" % (
            r["n"], r["form"], r["m"], r["s"], r["class"], r["state"], r["breakdown"],
            "%.3f" % r["sigma"]["S1"] if r["sigma"]["S1"] is not None else None, r["v11_2"].get("S1"),
            {k: round(v, 3) for k, v in (r["K"] or {}).items()}))
    if missing or errored:
        print("INCOMPLETE: %d missing, %d errored jobs: the tables are not applied to their combinations"
              % (len(missing), len(errored)))
    for q in ("question1", "question2"):
        for k, (row, vals) in res[q].items():
            print(q, k, "->", row)


if __name__ == "__main__":
    main()
