"""#264 design/264 section 9.9.2 (fixed before the measurement): the additional verification of the placements that are
"PASS (limit 3)" targets after the full rerun with judge 2026-11-30h. Not a verdict: the version h verdicts are not
rewritten; the result (per placement, one of four records) is material for the user's decision (condition 6).

Per target placement (its compound record of judge h gives the case, the configuration, the window, n0, eps):
  T series  the probe S0 (seed eps0 = 1e-12, design/264's random draw) and the unperturbed U at the solvers'
            tolerances (pressure, viscous; the same scale for all) x 1 (stage 0: the iteration counts to compare
            with), 1/10, 1/100, 1/1000, all run here (C's important 1 on PR #309: the full rerun's runs carry no
            iteration counts). Per stage: S0's 8 interval maxima, U's, the entry level
            eps_hat = min(eps1_q, 10 eps0) against the SAME stage's U, r_k = max(eps_hat, m_k^U), the solvers' total
            iterations (``cycles_total``).
  A series  seeds eps / 10, eps / 100, ... (eps the version h placement's last eps), while seed >= 10 n0 and >= eps0,
            at the version h tolerance; rho_k = m_k(seed) - m_k(S1) seed / eps.
  Every run's premises (read before any reading): the seed went in (the first step's difference with the
  unperturbed run of the SAME tolerance >= 0.1 x the seed and > 0; the record's seed / eps), the window reached, all
  intervals finite, all solves converged (run_state); for T, the stage's U too. A stage / series failing them is not
  read. A stage whose iterations and intervals equal the previous stage's (bit for bit) is "the tolerance did not
  act": it and the later stages are not read.
  Readings: T-back / T-stays / T-midway (upper bound L_j) / could not verify; A-proportional / A-off / could not
  verify; per placement (in this order): suspected / could not verify / not found (bounded) / not found by these two.

    python -m cases.r0_264_verify <version h JSON> [--np N]   # docs/figures/r0_264_verify_<configuration>.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import math
import sys
import time

T_STAGES = (0.1, 0.01, 0.001)
RISE, DROP, A_BAND, ENTRY = 1.5, 3.0, 3.0, 10.0


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def runner(conf, rec):
    """one(eps, ref, tol_scale) for the placement of the compound record ``rec`` (as run_seeded's)."""
    from cases import r0_eval
    from cases.r0_eval_seeded import Probe

    fn, kw, window = rec["case"], dict(rec["case_args"]), tuple(rec["window"])
    qs = list(dict.fromkeys(list(rec["quantities"]) + list(rec.get("abs_quantities") or [])))

    def one(eps, ref, tol_scale=1.0):
        p = Probe(eps, ref)
        r0_eval._PROBE["p"] = p
        k = dict(kw)
        if tol_scale != 1.0:
            k["tolerance"] = tol_scale * (kw.get("tolerance") or conf.get("tolerance") or 1e-10)
        try:
            out = r0_eval.run_one(conf, fn, k)
        finally:
            r0_eval._PROBE["p"] = None
        out["probe"] = p.summary(window, qs)
        out["tol_scale"] = tol_scale
        return out, (p.first, p.first_um, ("U@%g" % tol_scale) if eps == 0 else None)
    return one


def run_verification(conf, key, rec):
    """The runs of one target placement (T: 3 stages x (U, S0), the 1/10 stage from rule E when present; A)."""
    from cases.r0_eval_seeded import S0_EPS

    t0 = time.time()
    one = runner(conf, rec)
    out = {"key": key, "T": [], "A": [], "eps_h": None, "n0": rec.get("n0")}
    # C's important 1 on PR #309: the full rerun's runs carry no iteration counts, so the stage "the tolerance did not
    # act" can not be told from the version h runs. Stage 0 (the version h tolerance) is run here too, and every
    # stage (also 1/10: rule E's Ut / S0t are not reused) is run with the counts.
    U0, first0 = one(0.0, None, 1.0)
    S00, _ = one(S0_EPS, first0, 1.0)
    out["T0"] = {"tol_scale": 1.0, "U": U0, "S0": S00, "from": "this verification (version h tolerance)"}
    for ts in T_STAGES:
        U, first = one(0.0, None, ts)
        S0, _ = one(S0_EPS, first, ts)
        out["T"].append({"tol_scale": ts, "U": U, "S0": S0, "from": "this verification"})
    att = (rec.get("attempts") or [{}])[-1]
    eps = att.get("eps")
    out["eps_h"] = eps
    n0max = max(v for v in (rec.get("n0") or {}).values() if _fin(v)) if rec.get("n0") else None
    ref = None
    if eps:
        ref = first0                                  # the reference field of the version h tolerance (no seed)
        out["A_reference_U"] = U0
        e = eps / 10
        while n0max is not None and e >= max(ENTRY * n0max, S0_EPS) * (1 - 1e-12):
            S, _ = one(e, ref, 1.0)
            out["A"].append({"seed": e, "S": S})
            e /= 10
    out["note"] = ("the version h full rerun's runs carry no iteration counts; stage 0 (the version h tolerance) is "
                   "run here with them, and every stage is run here (F, PR #309)")
    out["seconds"] = time.time() - t0
    return out


# --- the readings ------------------------------------------------------------------------------------------------------
def _usable(run, seed, label):
    """The premises (9.9.2): None when usable, else the reason."""
    from cases.r0_eval_judge import run_state
    from cases.r0_eval_seeded import PRE_EPS1, SEED

    if not isinstance(run, dict):
        return "%s absent" % label
    st, _ = run_state({"r": run}, "r")
    if st is not None:
        return "%s is %s" % (label, st)
    p = run.get("probe") or {}
    if any(v is None or not _fin(v) for x in (p.get("intervals") or {}).values() for v in x):
        return "%s: a non-finite / absent interval" % label
    if seed:
        e1 = p.get("eps1")
        if not (_fin(e1) and e1 > 0 and e1 >= PRE_EPS1 * seed):
            return "%s: the seed did not go in (eps1 = %s)" % (label, e1)
        if p.get("eps") != seed or p.get("seed") != SEED:
            return "%s: not seeded as specified" % label
    return None


def read_T(v, rec, q):
    from cases.r0_eval_seeded import S0_EPS

    m_prev = ((((rec.get("S0") or {}).get("probe") or {}).get("intervals") or {}).get(q))
    if not m_prev:
        return {"result": "could not verify", "why": "version h's S0 absent"}
    t0 = v.get("T0")                                  # the stage at the version h tolerance (iteration counts)
    why0 = (_usable(t0.get("U"), 0.0, "U (version h tolerance)") or
            _usable(t0.get("S0"), S0_EPS, "S0 (version h tolerance)")) if t0 else "stage 0 absent"
    if why0:
        return {"result": "could not verify", "why": why0}
    prev_cycles = sum(((t0[r].get("solves") or {}).get(k) or {}).get("cycles_total", 0) or 0
                      for r in ("U", "S0") for k in ("pressure", "viscous"))
    stages = [{"tol_scale": 1.0, "m": t0["S0"]["probe"]["intervals"][q], "cycles": prev_cycles,
               "field": t0["S0"]["probe"].get("field_sha256")}]
    for st in v["T"]:
        why = _usable(st["U"], 0.0, "U") or _usable(st["S0"], S0_EPS, "S0")
        if why:
            stages.append({"tol_scale": st["tol_scale"], "unusable": why})
            break
        if st["S0"].get("probe", {}).get("eps1_ref") not in ("Ut", "U@%g" % st["tol_scale"]):
            stages.append({"tol_scale": st["tol_scale"], "unusable": "S0's eps1 not read against the stage's U"})
            break
        m = st["S0"]["probe"]["intervals"][q]
        mu = st["U"]["probe"]["intervals"][q]
        cyc = sum(((st[r].get("solves") or {}).get(k) or {}).get("cycles_total", 0) or 0
                  for r in ("U", "S0") for k in ("pressure", "viscous"))
        fld = st["S0"]["probe"].get("field_sha256")
        # F's rule (PR #309, fixed before the measurement, final form): every stage is compared with the BASELINE
        # (stage 0: the version h tolerance, with iteration counts). It did not act when its iterations AND its final
        # field (bit for bit) are both the baseline's; if either differs, it acted. A stage that did not act, and the
        # later ones, are not read; no stage that acted: could not verify.
        base_cyc, base_fld = stages[0]["cycles"], stages[0].get("field")
        if fld is None or base_fld is None:
            stages.append({"tol_scale": st["tol_scale"], "unusable": "the field's digest absent: not shown to act"})
            break
        if cyc == base_cyc and fld == base_fld:
            stages.append({"tol_scale": st["tol_scale"], "unusable": "the tolerance did not act (iterations %s and the "
                           "field as the baseline's)" % cyc})
            break
        e1 = (st["S0"]["probe"].get("eps1_q") or {}).get(q)
        if not _fin(e1):
            stages.append({"tol_scale": st["tol_scale"], "unusable": "the entry level of %s absent" % q})
            break
        eh = min(e1, ENTRY * S0_EPS)
        r = [max(eh, x) for x in mu]
        stages.append({"tol_scale": st["tol_scale"], "m": m, "r": r, "L": max(m), "cycles": cyc, "field": fld})
        prev_cycles = cyc
        if all(m[k] <= RISE * r[k] for k in range(8)):
            return {"result": "T-back", "stages": stages[1:]}
        stay = [k + 1 for k in range(8) if m[k] > RISE * r[k] and m[k] > m_prev[k] / DROP]
        if stay:
            return {"result": "T-stays", "intervals": stay, "stages": stages[1:]}
        m_prev = m
    read = [s for s in stages[1:] if "m" in s]
    if not read:
        return {"result": "could not verify", "why": stages[-1].get("unusable") if len(stages) > 1 else "no stage",
                "stages": stages[1:]}
    return {"result": "T-midway", "upper_bound": read[-1]["L"], "stopped": stages[-1].get("unusable", "stages done"),
            "stages": stages[1:]}


def read_A(v, rec, q):
    att = (rec.get("attempts") or [{}])[-1]
    s1 = (((att.get("S1") or {}).get("probe") or {}).get("intervals") or {}).get(q)
    m0 = ((((rec.get("S0") or {}).get("probe") or {}).get("intervals") or {}).get(q))
    eps = v.get("eps_h")
    if not v["A"]:
        return {"result": "could not verify", "why": "no seed in the range (>= 10 n0 and >= eps0)"}
    if not s1 or not m0 or not eps:
        return {"result": "could not verify", "why": "version h's S1 / S0 / eps absent"}
    if _usable(v.get("A_reference_U"), 0.0, "U (reference)"):
        return {"result": "could not verify", "why": _usable(v.get("A_reference_U"), 0.0, "U (reference)")}
    rows, off = [], []
    for a in v["A"]:
        why = _usable(a["S"], a["seed"], "S(%g)" % a["seed"])
        if why:
            return {"result": "could not verify", "why": why}
        m = a["S"]["probe"]["intervals"][q]
        rho = [m[k] - s1[k] * a["seed"] / eps for k in range(8)]
        rows.append({"seed": a["seed"], "rho": rho})
        off += [(a["seed"], k + 1, rho[k]) for k in range(8) if abs(rho[k]) > A_BAND * m0[k]]
    return {"result": "A-off" if off else "A-proportional", "off": off, "rows": rows}


def read_placement(v, rec):
    per = {q: {"T": read_T(v, rec, q), "A": read_A(v, rec, q)} for q in rec["quantities"]}
    Ts = [x["T"]["result"] for x in per.values()]
    As = [x["A"]["result"] for x in per.values()]
    if "T-stays" in Ts or "A-off" in As:
        rec_ = "suspected"
    elif "could not verify" in Ts + As:
        rec_ = "could not verify"
    elif "T-midway" in Ts:
        rec_ = "not found (bounded)"
    else:
        rec_ = "not found by these two series"
    return {"record": rec_, "per_quantity": per}


def targets(doc):
    """The placements whose measure is "PASS (limit 3)" in a version h JSON: [(key of the compound record, rec)]."""
    from cases.r0_eval_judge import PASS_L3

    out = []
    for row in ("R5", "R6"):
        for name, m in ((doc.get("rows") or {}).get(row) or {}).get("measures", {}).items():
            if name.startswith("placement|") and m.get("status") == PASS_L3:
                k = name.split("|", 1)[1].replace("|", "z|", 1)
                out.append((k, doc["runs"][k]))
    return out


def _job(a):
    conf, key, rec = a
    try:
        return run_verification(conf, key, rec)
    except Exception as exc:  # noqa: BLE001
        import traceback

        return {"key": key, "error": repr(exc)[:300], "traceback": traceback.format_exc()[-1500:]}


def main():
    import multiprocessing as mp

    src = sys.argv[1]
    np_ = int(sys.argv[sys.argv.index("--np") + 1]) if "--np" in sys.argv else 4
    from cases.r0_eval import load_json

    doc = load_json(src)
    if (doc.get("meta") or {}).get("judge_version") != "2026-11-30h":
        raise SystemExit("not a judge 2026-11-30h record")
    conf = doc["config"]
    path = os.path.join("docs", "figures", "r0_264_verify_%s.json" % conf["name"])
    out = json.load(open(path)) if os.path.exists(path) else {"source": os.path.basename(src), "placements": {}}
    T = targets(doc)
    todo = [(conf, k, r) for k, r in T if k not in out["placements"] or out["placements"][k].get("error")]
    print("targets:", [k for k, _ in T], "to run:", len(todo), flush=True)
    with mp.get_context("spawn").Pool(np_) as pool:
        for v in pool.imap_unordered(_job, todo):
            if not v.get("error"):
                v["reading"] = read_placement(v, doc["runs"][v["key"]])
            out["placements"][v["key"]] = v
            with open(path + ".tmp", "w") as fh:
                json.dump(out, fh, default=float)
            os.replace(path + ".tmp", path)
            print(v["key"], v.get("error") or v["reading"]["record"], "%.0fs" % v.get("seconds", 0), flush=True)


if __name__ == "__main__":
    main()
