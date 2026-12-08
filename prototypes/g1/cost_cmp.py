"""#145 the user's instruction 91 3 (B 7527526771): G1 -- the cost of reaching the same error line, two arms on the
problem of #599 / #605 (prototypes/g1/advect_nonlinear: single phase, periodic, nonlinear transport + viscosity +
projection, D's manufactured solution, nu = 0.05, T = 0.25; the skew-symmetric form N_s; the time form S-a; the chord
solve with #603's stop test). A comparison RECORD, not a pass / fail line. The spec: A #145 7527606203 with the
correction 7527611747, D's addition 7527653764 (D 7527647957) and E's four additions 7527684956 (E 7527661721).

Arms (only the three 1-D operators differ; everything else is advect_nonlinear's code):
  ccdd  "CCD から導いた作用素＋CCD の D₂": delta = D0 T6, iota = FCCD 6th order (prototypes/g1/ccd_stagger), the
        viscosity the library's CCD D2 -- advect_nonlinear.sops, unchanged.
  cd    "CD（Padé 4 次）": the staggered 4th-order Pade difference, the 4th-order compact midpoint interpolation, the 4th-order
        Pade D2 (prototypes/g1/cd_stagger).
Error: max over the velocity points of |u(T) - the manufactured solution| (advect_nonlinear.space_one's "error").
Lines EPS = 1e-4, 1e-5, 1e-6. Ladder: N in NS, s in SS (tau = T/s); per N, s from the smallest until
|e(s) - e(s/2)| <= 0.1 e(s) or s = 512 (a stage solve stopped by the stop test: that (N, s) "届かない", the next s);
per arm, N from the smallest; stop at the N after the first N that reaches 1e-6; N = 64 only with --allow-64 (E's 4th
addition: at N = 48 without 1e-6, stop and ask F). The order: the arms alternate at each N (E's 1st addition).
A (N, s) reaches eps if e <= eps; the table's row per (arm, eps) = the reaching (N, s) with the shortest wall time (ties:
fewer DOF); that row is run REPEATS more times (median wall / CPU). Each (N, s) runs in a NEW child process: wall (build
of the operators / steps), CPU (ru_utime + ru_stime of the child), peak resident memory (ru_maxrss of the child; and of
an idle child with the same imports, E's 2nd addition), LU nonzeros (L + U of the stage matrix at u(T), outside the
timing), DOF 3 N^2, steps / solves / chord iterations / LU factorisations, /proc/loadavg before and after.
CPU only (scipy sparse; no GPU). Both arms keep the compact operators as dense circulant rows, kron'ed and solved by a
sparse LU: the cost of THIS prototype, not of the best implementation (note 111 sec. 0: no rejection by cost per step).
Usage: python -m prototypes.g1.cost_cmp --tools
       python -m prototypes.g1.cost_cmp <runs dir> <out.json> [--allow-64]
       python -m prototypes.g1.cost_cmp --one <arm> <n> <s>      (one child: prints one JSON line)
"""

from __future__ import annotations

import json
import os
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from prototypes import opclass as OC
from prototypes.g1 import advect_nonlinear as AN
from prototypes.g1 import cd_stagger as CDS

ARMS = ("ccdd", "cd")
ARM_NAME = {"ccdd": "CCD から導いた作用素＋CCD の D₂", "cd": "CD（Padé 4 次）"}
EPS = (1e-4, 1e-5, 1e-6)
NS = (8, 12, 16, 24, 32, 48, 64)
NMAX_PLAIN = 48                                   # N = 64 needs F's leave (--allow-64)
SS = (16, 32, 64, 128, 256, 512)
TIME_TOL = 0.1                                    # |e(s) - e(s/2)| <= 0.1 e(s): the time error is small
REPEATS = 2                                       # the chosen rows: 1 (ladder) + 2 = 3 runs, the median
FORM, TR = "S-a", "s"
# tool row: the ccdd arm reproduces #605's record (docs/figures/g1_advect_nonlinear_rerun.json, space s_n12_s256)
REC_605 = {"n": 12, "s": 256, "error": 4.077561694959542e-06}


# ---------------------------------------------------------------- the CD arm's operators (as advect_steady.ops)
_CD = {}


def ops_cd(n):
    if n in _CD:
        return _CD[n]
    dvc, ic, L1 = OC.call(CDS.delta_vc, n), OC.call(CDS.iota_c, n), OC.call(CDS.d2, n)
    dcv, iv = -dvc.T, ic.T
    I = np.eye(n)
    X = lambda A: np.kron(A, I)                     # noqa: E731
    Y = lambda A: np.kron(I, A)                     # noqa: E731
    O = {"Dxvc": X(dvc), "Dxcv": X(dcv), "Ixc": X(ic), "Ixv": X(iv), "Dyvc": Y(dvc), "Dycv": Y(dcv),
         "Iyc": Y(ic), "Iyv": Y(iv)}
    O["D"] = np.hstack([O["Dxvc"], O["Dyvc"]])
    O["G"] = -O["D"].T
    lap = X(L1) + Y(L1)
    O["L"] = np.block([[lap, np.zeros_like(lap)], [np.zeros_like(lap), lap]])
    S = {k: sp.csr_matrix(np.where(np.abs(v) > 0.0, v, 0.0)) for k, v in O.items()}
    S["n"] = n
    _CD[n] = S
    return S


def sops(arm, n):
    if arm == "ccdd":
        return AN.sops(n)
    if arm == "cd":
        return ops_cd(n)
    raise ValueError(arm)


class Solver(AN.NL):
    """advect_nonlinear.NL with the arm's operators (the same stage solve, stop test and stats)."""

    def __init__(self, arm, n, nu=AN.NU, tr=TR):                       # noqa: D401 -- NL.__init__ with O = the arm's
        self.O, self.n, self.nu, self.tr = sops(arm, n), n, nu, tr
        self.m2, self.mp = 2 * n * n, n * n
        self.its = self.factors = 0
        self.stats = {"solves": 0, "max_res": 0.0, "max_div": 0.0, "max_its": 0}
        self._D, self._one = self.O["D"], sp.csr_matrix(np.ones((1, self.mp)))


def lu_nnz(S, u, s):
    """L + U nonzeros of the stage matrix (S-a, c = gamma tau) at u (outside the timing)."""
    O, c = S.O, AN.GAM * AN.T_END / s
    J = sp.eye(S.m2) + c * AN.adv_sp(O, u, S.tr) - c * S.nu * O["L"] + c * AN.bmat_sp(O, u, S.tr)
    K = sp.bmat([[J, c * O["G"], None], [S._D, None, S._one.T], [None, S._one, None]], format="csc")
    lu = spla.splu(K)
    return int(lu.L.nnz + lu.U.nnz)


def one(arm, n, s):
    """One (arm, N, s) in this process: the record (no rusage: the child adds it)."""
    t0 = time.perf_counter()
    S = Solver(arm, n)
    t1 = time.perf_counter()
    rec = {"arm": arm, "n": n, "s": s, "dof": 3 * n * n, "build_s": t1 - t0}
    try:
        u = AN.project(S.O, AN.exact(n, 0.0))
        tau = AN.T_END / s
        for k in range(s):
            u = S.step(u, k * tau, tau, FORM, lambda t: AN.force(n, t))
        t2 = time.perf_counter()
        rec.update(ok=True, error=float(np.abs(u - AN.exact(n, AN.T_END)).max()))
    except AN.StageSolveError as exc:
        t2 = time.perf_counter()
        rec.update(ok=False, error=None, stop=str(exc))
        u = None
    rec.update(step_s=t2 - t1, wall_s=t2 - t0, solves=S.stats["solves"], its=S.its, factors=S.factors,
               solve=dict(S.stats))
    rec["lu_nnz"] = lu_nnz(S, u, s) if u is not None else None
    return rec


def _child_main(arm, n, s):
    load0 = open("/proc/loadavg").read().split()[:3]
    rec = one(arm, int(n), int(s)) if arm != "idle" else {"arm": "idle"}
    ru = resource.getrusage(resource.RUSAGE_SELF)
    rec.update(cpu_s=ru.ru_utime + ru.ru_stime, maxrss_kb=ru.ru_maxrss, load_before=load0,
               load_after=open("/proc/loadavg").read().split()[:3])
    print("ONE " + json.dumps(rec, default=float), flush=True)


def _inline(arm, n, s):
    """One (arm, N, s) in this process (the small end-to-end test only: no child, memory 0)."""
    c0 = time.process_time()
    rec = one(arm, n, s)
    return dict(rec, cpu_s=time.process_time() - c0, maxrss_kb=0, load_before=None, load_after=None)


def child(arm, n, s):
    """One (arm, N, s) in a new child process (the same interpreter and environment)."""
    p = subprocess.run([sys.executable, "-m", "prototypes.g1.cost_cmp", "--one", arm, str(n), str(s)],
                       capture_output=True, text=True, check=False)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("ONE ")]
    if p.returncode != 0 or len(lines) != 1:
        raise RuntimeError("child failed (%s %s %s, code %d): %s" % (arm, n, s, p.returncode, p.stderr[-400:]))
    return json.loads(lines[0][4:])


# ---------------------------------------------------------------- the ladder and the table
def time_ok(e_s, e_half):
    return e_s is not None and e_half is not None and abs(e_s - e_half) <= TIME_TOL * e_s


def ladder(runner, store, nmax, log=print):
    """Run the ladder (the arms alternate at each N); store: has / put / get. Returns {key: record}.
    Per arm: N from the smallest; after the first N reaching the smallest line, one more N, then stop."""
    recs, first = {}, {a: None for a in ARMS}
    ns = [m for m in NS if m <= nmax]
    for i, n in enumerate(ns):
        for arm in ARMS:
            if first[arm] is not None and i > ns.index(first[arm]) + 1:
                continue
            prev = None
            for s in SS:
                key = "%s_n%d_s%d" % (arm, n, s)
                if not store.has(key):
                    store.put(key, runner(arm, n, s))
                r = recs[key] = store.get(key)
                log("run=%s error=%s wall=%.1f" % (key, r.get("error"), r["wall_s"]))
                e = r["error"] if r["ok"] else None
                if time_ok(e, prev):
                    break
                prev = e
            if first[arm] is None and reached(recs, arm, n, EPS[-1]):
                first[arm] = n
    return recs


def reached(recs, arm, n, eps):
    return any(r["ok"] and r["error"] <= eps for k, r in recs.items() if r["arm"] == arm and r["n"] == n)


def choose(recs, arm, eps, key="wall_s"):
    """The reaching (N, s) with the least `key` (ties: fewer DOF), or None."""
    cand = [r for r in recs.values() if r["arm"] == arm and r["ok"] and r["error"] <= eps]
    if not cand:
        return None
    return min(cand, key=lambda r: (r[key], r["dof"]))


def table(recs, reps, idle):
    out = {}
    for eps in EPS:
        row = {}
        for arm in ARMS:
            c = choose(recs, arm, eps)
            if c is None:
                row[arm] = {"word": "この梯子では届かない"}
                continue
            k = "%s_n%d_s%d" % (arm, c["n"], c["s"])
            runs = [c] + [reps[x] for x in sorted(reps) if x.endswith("_" + k)]
            ccpu = choose(recs, arm, eps, "cpu_s")
            row[arm] = {"n": c["n"], "s": c["s"], "dof": c["dof"], "error": c["error"], "runs": len(runs),
                        "wall_med": statistics.median(r["wall_s"] for r in runs),
                        "cpu_med": statistics.median(r["cpu_s"] for r in runs),
                        "maxrss_kb": max(r["maxrss_kb"] for r in runs), "idle_maxrss_kb": idle["maxrss_kb"],
                        "maxrss_over_idle_kb": max(r["maxrss_kb"] for r in runs) - idle["maxrss_kb"],
                        "lu_nnz": c["lu_nnz"], "solves": c["solves"], "its": c["its"], "factors": c["factors"],
                        "same_by_cpu": (ccpu["n"], ccpu["s"]) == (c["n"], c["s"])}
        if all("wall_med" in row[a] for a in ARMS):
            a, b = row["cd"], row["ccdd"]
            row["cd_over_ccdd"] = {"wall": a["wall_med"] / b["wall_med"], "cpu": a["cpu_med"] / b["cpu_med"],
                                   "mem_over_idle": a["maxrss_over_idle_kb"] / max(b["maxrss_over_idle_kb"], 1),
                                   "dof": a["dof"] / b["dof"]}
        out["%g" % eps] = row
    return out


def slopes(recs, arm):
    """The time-converged error per N (the last s of each N's ladder) and the slopes between neighbours (recorded only)."""
    per = {}
    for r in recs.values():
        if r["arm"] == arm and r["ok"]:
            if r["n"] not in per or r["s"] > per[r["n"]]["s"]:
                per[r["n"]] = {"s": r["s"], "error": r["error"]}
    ns = sorted(per)
    sl = {"%d-%d" % (a, b): float(np.log(per[a]["error"] / per[b]["error"]) / np.log(b / a)) for a, b in zip(ns, ns[1:])}
    return {"errors": {str(k): v for k, v in per.items()}, "slopes": sl}


# ---------------------------------------------------------------- tool rows
def tools():
    ok, info = {}, {}
    rec = {}
    for arm in ARMS:
        with OC.trace() as tr:
            (AN.AS.ops if arm == "ccdd" else ops_cd)(16)
        rec[arm] = OC.space_record(tr)
    AN.AS._OPS.pop(16, None)
    _CD.pop(16, None)
    info["class"] = {a: rec[a]["space_operator_class"] for a in ARMS}
    info["ops"] = {a: [(o["op"], o["match"], o["table"]) for o in rec[a]["space_ops"]] for a in ARMS}
    ok["gate_cd"] = rec["cd"]["space_operator_class"] == "CD"
    ok["gate_ccdd"] = (all(o["table"] == "OK" for o in rec["ccdd"]["space_ops"])
                       and {o["symbol"] for o in rec["ccdd"]["space_ops"]} == {"CCD から導いた作用素", "CCD"})
    n, h = 16, 1.0 / 16
    a = np.arange(n)
    E = lambda k: np.eye(n)[:, (a + k) % n].T        # noqa: E731
    I = np.eye(n)
    res = [np.abs((E(-1) + 22 * I + E(1)) / 24 @ CDS.delta_vc(n) - (E(1) - I) / h).max() * h,
           np.abs((E(-1) + 6 * I + E(1)) / 6 @ CDS.iota_c(n) - (2 / 3) * (I + E(1))).max(),
           np.abs((E(-1) + 10 * I + E(1)) / 10 @ CDS.d2(n) - 1.2 * (E(1) - 2 * I + E(-1)) / h ** 2).max() * h * h]
    info["cd_rows"] = res
    ok["cd_rows"] = max(res) <= 1e-12
    r = one("ccdd", REC_605["n"], REC_605["s"])
    info["rec605"] = {"error": r["error"], "record": REC_605["error"]}
    ok["rec605"] = r["ok"] and r["error"] == REC_605["error"]
    return ok, info


# ---------------------------------------------------------------- main
def settings(nmax):
    return {"EPS": EPS, "NS": [m for m in NS if m <= nmax], "SS": SS, "TIME_TOL": TIME_TOL, "REPEATS": REPEATS,
            "FORM": FORM, "TR": TR}


def main(argv=None):
    from prototypes.runkit import CaseStore, code_sha
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--one"]:
        _child_main(*argv[1:4])
        return 0
    if argv[:1] == ["--tools"]:
        ok, info = tools()
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info, ensure_ascii=False, default=str), flush=True)
        return 0 if all(ok.values()) else 1
    outdir, out = argv[0], argv[1]
    nmax = 64 if "--allow-64" in argv else NMAX_PLAIN
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    here = os.path.dirname(os.path.abspath(__file__))
    code = code_sha([os.path.abspath(__file__), os.path.abspath(AN.__file__), os.path.abspath(AN.AS.__file__),
                     os.path.join(here, "cd_stagger.py"), os.path.join(here, "ccd_stagger.py")])
    store = CaseStore(outdir, code, resume=True, settings=settings(nmax))
    runner = child if os.environ.get("COST_INLINE") != "1" else _inline
    t0 = time.time()
    ok, info = tools()
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    rec = {"tools": ok, "tools_info": info, "arms": ARM_NAME, "settings": settings(nmax),
           "spec": "#145 A 7527606203・7527611747・7527653764・7527684956（D 7527647957、E 7527661721）",
           "note": "比べの記録（合否の線ではない）。CPU 上の試作の費用（scipy の疎行列、密な行の巡回行列を kron）で、最もよい実装・GPU の費用ではない。"
                   "1 つの製造解・1 つの波数（K = 2π）"}
    if not all(ok.values()):
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1)
        print("stage=stopped (tools)", flush=True)
        return 1
    if not store.has("idle"):
        store.put("idle", child("idle", 0, 0) if runner is child else {"arm": "idle", "maxrss_kb": 0})
    idle = store.get("idle")
    recs = ladder(runner, store, nmax, log=lambda m: print(m + " %.0fs" % (time.time() - t0), flush=True))
    print("stage=ladder %.0fs" % (time.time() - t0), flush=True)
    reps, chosen = {}, []
    for eps in EPS:
        for arm in ARMS:
            c = choose(recs, arm, eps)
            if c is not None and (arm, c["n"], c["s"]) not in chosen:
                chosen.append((arm, c["n"], c["s"]))
    for i in range(1, REPEATS + 1):
        for arm, n, s in chosen:                      # the arms alternate (the list is eps-major, arms inside)
            key = "rep%d_%s_n%d_s%d" % (i, arm, n, s)
            if not store.has(key):
                store.put(key, runner(arm, n, s))
            reps[key] = store.get(key)
            print("rep=%s wall=%.1f %.0fs" % (key, reps[key]["wall_s"], time.time() - t0), flush=True)
    stopped_48 = {a: not any(reached(recs, a, m, EPS[-1]) for m in NS if m <= nmax) for a in ARMS}
    rec.update(table=table(recs, reps, idle), slopes={a: slopes(recs, a) for a in ARMS}, runs=recs, repeats=reps,
               idle=idle, not_reached_smallest=stopped_48, read_back=store.read_back, seconds=time.time() - t0)
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("TABLE " + json.dumps(rec["table"], ensure_ascii=False, default=float)[:900], flush=True)
    if any(stopped_48.values()) and nmax < 64:
        print("NOTE 1e-6 に N = %d までで届かない腕：%s（F に知らせて N = 64 の続きの許可を）" % (nmax, [a for a, v in stopped_48.items() if v]), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
