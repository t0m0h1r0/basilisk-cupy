"""#178 / #291: the scan of design/178 section 14.3 (2nd edition; fixed before the measurement). Not a fix.

Placements: the plane at the angle theta, offset delta = (m + s) / N (45 degrees: m + s cells from the corner; m the
integer part, s the phase); face density mean, reduced gravity, density ratio 1000, t = 20 (cases.r0_178_p).
Forms: P0, P2 and their axis-fixed controls P0x, P2x (the height axis of ``position`` fixed to x: not a fix).
  stage 1  45, N = 32 / 64, m = 0, 3, far (N = 32: 6, N = 64: 10), s = 0, 0.25, 0.5 (not m = s = 0), 4 forms
  stage 2  45, N = 32 / 64, m = 0, 3, far, s = 0.02, 0.75, 0.98, 4 forms
  stage 3  45, N = 128, m = 1, 10, s = 0, 0.25, 0.5, 0.98, 4 forms
  stage 4  26.565 (a record), N = 32 / 64, offset 0.5, 4.0, 4.25, 4.5 cells, P0 / P2
  stage 5  40, N = 32 / 64, offset 0.44, 4.44 cells, P0 / P2
Per placement x form: one compound job (cases.r0_eval_seeded.seeded_loop, as R5 of the evaluation entry): U (no
perturbation), n0, eps = max(1e-12, 100 n0) (capped at 1e-6), S1 (eps) and S2 (10 eps) with design/264's
perturbation after start(), the retries; window t in [0, 20], the envelope in the speed, the absolute condition in
the largest component (design/264 8.3). The state (design/264 2.5) and 11.2's sigma / verdict of every run, the
place of the growth (cases.r0_178_p.where_growth: every 0.1; read at the end of the interval where m_k first exceeds
100 eps_1, and at t = 20), and the static kink index K of the placement (design/checks/178_position_kink.py, with the
library's position and with the axis fixed to x).

    python -m cases.r0_178_scan count            # the numbers of the stages
    python -m cases.r0_178_scan 1 [2 ...]         # docs/figures/r0_178_scan_<stage>.json (NP workers, resumable)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import math
import sys
import time

FAR = {32: 6, 64: 10}
FORMS4 = ("P0", "P2", "P0x", "P2x")


STAGE_2P = (                                   # design/178 15.5: (group, n, offsets, forms, dt_scale)
    ("a", 32, (6.02, 6.1, 6.3, 6.75, 6.98), ("P0", "P0x"), 1.0),
    ("b", 32, (3.02, 3.75, 3.98), ("P0", "P0x"), 1.0),
    ("c", 32, (0.02, 0.75, 0.98), ("P0x",), 1.0),
    ("d", 32, (6.25, 6.5, 0.25), ("P0xg",), 1.0),
    ("e", 32, (6.25, 6.5), ("P0g",), 1.0),
    ("f", 32, (6.25,), ("P0x",), 0.5),
    ("g", 32, (6.1, 6.75), ("P2", "P2x"), 1.0),
    ("h", 64, (10.02, 10.1, 10.75), ("P0", "P0x"), 1.0),
    ("h", 64, (10.25,), ("P0xg",), 1.0),
)


def placements(stage):
    """[(theta, n, offset_cells, m, s, forms)]."""
    if stage == "2p":
        return [(45.0, n, d, int(d), round(d - int(d), 2), forms) for _, n, ds, forms, _ in STAGE_2P for d in ds]
    if stage in (1, 2):
        ss = (0.0, 0.25, 0.5) if stage == 1 else (0.02, 0.75, 0.98)
        return [(45.0, n, m + s, m, s, FORMS4) for n in (32, 64) for m in (0, 3, FAR[n]) for s in ss
                if not (m == 0 and s == 0.0)]
    if stage == 3:
        return [(45.0, 128, m + s, m, s, FORMS4) for m in (1, 10) for s in (0.0, 0.25, 0.5, 0.98)]
    if stage == 4:
        return [(26.565, n, d, None, None, ("P0", "P2")) for n in (32, 64) for d in (0.5, 4.0, 4.25, 4.5)]
    if stage == 5:
        return [(40.0, n, d, None, None, ("P0", "P2")) for n in (32, 64) for d in (0.44, 4.44)]
    raise ValueError(stage)


def jobs(stage):
    if stage == "2p":
        return [dict(stage=stage, group=g, theta=45.0, n=n, offset_cells=d, m=int(d), s=round(d - int(d), 2), form=f,
                     dt_scale=dts) for g, n, ds, forms, dts in STAGE_2P for d in ds for f in forms]
    return [dict(stage=stage, theta=th, n=n, offset_cells=d, m=m, s=s, form=f)
            for th, n, d, m, s, forms in placements(stage) for f in forms]


def key(j):
    k = "|".join("%s=%s" % (k, j[k]) for k in ("stage", "theta", "n", "offset_cells", "form"))
    return k + ("|dt_scale=%s" % j["dt_scale"] if j.get("dt_scale", 1.0) != 1.0 else "")


def is_divergence(failed):
    """cases.r0p2_pressure_momentum.hydrostatic's own stops: "blow-up" (max |u| above 1e3 or not finite) and the
    step limit (the time step collapsed). Every other text is a caught exception."""
    return failed == "blow-up" or "step limit" in failed


def _sub(r, probe, window, quantities):
    """A run of cases.r0_178_p in the shape the verdicts of cases.r0_eval_seeded read."""
    t_last = probe.t[-1] if probe.t else 0.0
    vals = [v for q in quantities for v in probe.q.get(q, [])]
    out = {k: r.get(k) for k in ("form", "cell_coefficient", "axis_fixed_x", "n", "theta", "offset", "offset_cells",
                                 "sigma", "verdict", "envelope",
                                 "sigma_linear_range", "sigma_range_k", "eps1", "eps1_in_corner", "interface_sets",
                                 "where", "usable", "steps", "seconds", "failed", "error")}
    out["solves"] = r.get("solves")
    f = str(r.get("failed") or "")
    if f and is_divergence(f):      # E's minor 1 / M1 on PR #296: ONLY a blow-up / the step limit is a divergence
        out["diverged"] = [{"reason": f[:200]}]
    elif f:                         # any other caught exception is a program error (INVALID; its combination
        out["error"] = f[:300]      # is incomplete), never a physical growth
    out["completion"] = {"reached": t_last >= window[1] * (1 - 1e-9) - 1e-12, "nan": not all(map(math.isfinite, vals)),
                         "t": t_last, "t_target": window[1]}
    out["monitor"] = {}
    out["probe"] = probe.summary(window, quantities)
    return out


def place_of_growth(sub):
    """design/178 14.3: the place records at the end of the interval where m_k first exceeds 100 eps_1, and at t =
    20 (the records every 0.1 are kept in the run)."""
    m, e1, w = sub.get("envelope") or [], sub.get("eps1") or 0.0, sub.get("where") or []
    k = next((i + 1 for i, v in enumerate(m) if v is not None and e1 and v > 100 * e1), None)

    def at(t):
        return min(w, key=lambda x: abs(x["t"] - t)) if w else None
    return {"k_first_100eps1": k, "at_k": at(float(k)) if k else None, "at_t20": at(20.0)}


def static_k(theta, n, offset_cells):
    """K of design/checks/178_position_kink.py for the library's position and with the axis fixed to x."""
    import importlib.util

    from cases.r0_178_p import axis_fixed_x

    path = os.path.join("design", "checks", "178_position_kink.py")
    spec = importlib.util.spec_from_file_location("kink178", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {"library": mod.kink(n, offset_cells, theta)["K"]}
    with axis_fixed_x() as pos:
        orig, mod.position = mod.position, pos         # the module imported the name at its load
        try:
            out["axis_x"] = mod.kink(n, offset_cells, theta)["K"]
        finally:
            mod.position = orig
    return out


def run_job(j):
    from cases.r0_178_p import run
    from cases.r0_eval_seeded import CRITERIA, Probe, seeded_loop

    t0 = time.time()
    window, quantities, absq = (0.0, 20.0), ["speed"], ["component"]

    def one(eps, ref):
        p = Probe(eps, ref)
        r = run(j["form"], eps=0.0, kind_p="none", n=j["n"], offset=j["offset_cells"] / j["n"], theta=j["theta"],
                probe=p, dt_scale=j.get("dt_scale", 1.0))
        return _sub(r, p, window, quantities + absq), p.first

    rec = {"seeded": True, "row": "178-14.3", "case": "r0_178_p", "case_args": dict(j), "window": list(window),
           "quantities": quantities, "abs_quantities": absq, "criteria": CRITERIA, "attempts": []}
    try:
        seeded_loop(rec, one, quantities, absq, t0)
    except Exception as exc:  # noqa: BLE001
        import traceback

        rec["error"], rec["traceback"] = repr(exc)[:300], traceback.format_exc()[-1500:]
    rec["key"] = key(j)
    return rec


def summarise(rec):
    from cases.r0_eval_seeded import seeded_state

    st = seeded_state(rec)
    runs = [("U", rec.get("U"))] + [("S%d" % (i + 1), (rec.get("attempts") or [{}])[-1].get(s))
                                    for i, s in enumerate(("S1", "S2"))]
    return {"state": st.get("status"), "why": st.get("why"),
            "g": {q: (v.get("g_S1"), v.get("g_S2")) for q, v in (st.get("quantities") or {}).items()},
            "eps": [a["eps"] for a in rec.get("attempts", [])],
            "sigma": {nm: (r or {}).get("sigma") for nm, r in runs}, "verdict": {nm: (r or {}).get("verdict")
                                                                                 for nm, r in runs},
            "place": {nm: place_of_growth(r) for nm, r in runs if r}}


def metadata():
    """E's minor 2 on PR #296: the code, judge and environment the runs came from; a resume needs the same."""
    import platform
    import subprocess

    import numpy

    from cases.r0_eval_judge import JUDGE_VERSION

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--", "cases", "basilisk_cupy", "design")),
            "judge_version": JUDGE_VERSION, "python": platform.python_version(), "numpy": numpy.__version__,
            "platform": platform.platform()}


def needs_run(rec, j):
    """E's minor on PR #296 (1504cfe): a job runs again when absent, errored at the top, errored in any of its runs
    (U, S0, any attempt's S1 / S2), or a record of another job (the same condition as the reading's completeness)."""
    from cases.r0_eval_seeded import sub_runs

    if not isinstance(rec, dict) or not rec or rec.get("error") or not rec.get("seeded"):
        return True
    if key(rec.get("case_args") or {}) != key(j) if isinstance(rec.get("case_args"), dict) else True:
        return True
    from cases.r0_178_scan_read import record_missing

    if record_missing(rec):                         # E's Major on PR #303: a run or a field absent
        return True
    return any(sub is None or sub.get("error") for _, sub in (sub_runs(rec) or [("U", None)]))


def resumable(old, meta):
    """A partial file is extended only with the same commit, judge and environment, both trees clean, and a commit
    known (E's minor 2 on PR #296; E's minor 1 on 75562cb)."""
    return (old is not None and bool(meta["commit"]) and not meta["dirty"] and not old.get("dirty")
            and all(old.get(k) == meta[k] for k in ("commit", "judge_version", "python", "numpy")))


def main():
    import multiprocessing as mp

    args = sys.argv[1:] or ["count"]
    if args[0] == "count":
        for st in (1, 2, 3, 4, 5):
            J = jobs(st)
            print("stage %d: %d placements, %d jobs (x 3 runs = %d runs before retries)"
                  % (st, len(placements(st)), len(J), 3 * len(J)))
        return
    for st in [a if a == "2p" else int(a) for a in args]:
        path = os.path.join("docs", "figures", "r0_178_scan_%s.json" % st)
        meta = metadata()
        doc = json.load(open(path)) if os.path.exists(path) else {"stage": st, "jobs": {}, "static_K": {}, "meta": meta}
        old = doc.get("meta")
        if doc["jobs"] and not resumable(old, meta):
            raise SystemExit("%s: made by another commit / judge / environment (or a dirty tree): not resumed. "
                             "Move it aside to start afresh." % path)
        doc["meta"] = meta
        for th, n, d, m, s, forms in placements(st):            # the static K (no solver)
            kk = "%s|%s|%s" % (th, n, d)
            if kk not in doc["static_K"]:
                doc["static_K"][kk] = static_k(th, n, d)
        todo = [j for j in sorted(jobs(st), key=lambda j: -j["n"]) if needs_run(doc["jobs"].get(key(j)), j)]
        with mp.get_context("spawn").Pool(int(os.environ.get("NP", "3"))) as pool:
            for rec in pool.imap_unordered(run_job, todo):
                rec["summary"] = summarise(rec) if not rec.get("error") else None
                doc["jobs"][rec["key"]] = rec
                with open(path + ".tmp", "w") as fh:
                    json.dump(doc, fh, default=float)
                os.replace(path + ".tmp", path)
                sm = rec.get("summary") or {}
                print(rec["key"], rec.get("error") or (sm.get("state"), sm.get("g"), sm.get("sigma"),
                                                         "eps", sm.get("eps")), "%.0fs" % rec.get("seconds", 0),
                      flush=True)


if __name__ == "__main__":
    main()
