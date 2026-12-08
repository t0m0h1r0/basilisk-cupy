"""#482 B 7529394245 sec. 3 item 3 / 7529529290 ("A の実測"), G2: in the constrained band-translation model (D's
sections 89-99; the trial MAC / VOF grid, mass and divergence -- NOT CCD, NOT an operator derived from CCD), how
f_inf, K2 and the time error depend on the density ratio and on the number of sub-intervals q. No new scheme: D's
quantities (#482 D 7529429152, 7529743154). The spec: A 7529811620, its corrections 7529817115 and 7529895810 (the
latter REPLACES the rows it names), checked by D 7529837883 and E 7529878087 / 7529955911.

D's scripts are read at the design branch's commit DCOMMIT (not on main): the directory given by --dcode must hold the
seven files of DFILES with exactly these SHA-256 (tool row T4); D's code is not changed.

x(rho, C, q)   march(rho, C, "P") for q = 1, march(rho, C, "Ppi", q) otherwise (D's 482_129 `march`: the vector of
               sqrt(mass) coordinates / the initial norm after the band moved one cell; N = 32, m = 4, a = 0,
               the donor side, no viscosity, disturbance L)
D_pi(C)        |x(C, 1) - x(C, QREF)|            f_inf = D_pi / C on the 1st-order side (C rho >= 10 and the halving
                                                 ratio in [1.8, 2.3]); min and max over C in CF
E2(C)          |x(C, QREF) - x(C/2, QREF)|       K2 = E2 / (3/4 C^2) where E2(C)/E2(C/2) in [3.6, 4.4] (and T3)
x_ref          x(CREF, QREF)
E^q(C)         |x(C, q) - x_ref|                 (C in CE only: the reference's own error is near at C <= 2^-9)
S^q(C)         |x(C, q) - x(C/2, q)|
D^q(C)         |x(C, q) - x(C, QREF)|
Lines fixed before the run: see LINES and the readers below (each names the spec row).
Usage: python -m prototypes.g2.model_ratio --tools --dcode <dir>          (T1 .. T5, one process per density ratio)
       python -m prototypes.g2.model_ratio <runs dir> <out.json> --dcode <dir>
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

DCOMMIT = "afc378d74341adbc4065b0568e7201b0b8740272"
DFILES = {
    "_template.py": "e885796e0f9e0beb001e69e663b11dd271ae6b98cee206650e0cdeb44a386bce",
    "482_125_source.py": "56d29313c443191251fab8d822a2417ce8c5d58e9d0a2f39dbfa738d43d0e13e",
    "482_126_fast_variable.py": "a4d1143e1dd61e036595d4d0e45492954fbd0d5f8a5c3636ce506c7791fa678a",
    "482_127_closed_form_constrained.py": "ca6cc4ec0a4208d9fee91297c83d2f772eb9dd5d96c033377ac678ab16e7ac51",
    "482_128_pressure_in_step.py": "84958cf9dab39670d7e9c8f1de774aea433b554b6bfd6efab27d9687f0953012",
    "482_129_cost_and_local.py": "24927f4589df90d05e2cd443576b0ae794cb59ae7450c14e67d3328081a2426d",
    "482_133_band_pressure_theory.py": "41ae05bbeeee1eb61f10d84560fe0d2b44c233433c587df031be6aeb3e8de629",
}
RHOS = (1e2, 1e3, 1e4, 1e5, 1e6)
QS = (1, 4, 16, 64, 256)
QREF, QCHK = 256, 1024
CS = tuple(2.0 ** -k for k in range(2, 11))          # 2^-2 .. 2^-10 (S, E2 use C/2 down to 2^-11)
CE = (0.25, 0.125, 0.0625, 0.03125)                   # the columns using x_ref (2, 3a, 4) and T1 for them
CF = tuple(2.0 ** -k for k in range(2, 9))            # f_inf / K2 readings and T1 for them: 2^-2 .. 2^-8
CREF = 2.0 ** -10
LINES = {"f_side": 10.0, "f_ratio": (1.8, 2.3), "k_ratio": (3.6, 4.4), "theta": 0.8, "eps_a": 0.1, "eps_b": 0.40,
         "g2": 3.3, "opposite": 4.4, "s_b": 0.1, "t1": 0.1, "t2": 0.005, "t3": 0.1, "t5": 1e-12, "estar": 1.1,
         "c_cost": 0.125, "cp_min": 2.0 ** -8}
T2_TABLE = {1e3: (4.37e-03, 4.21e-03, 4.57e-03, 5.12e-03), 1e5: (1.11e-03, 1.01e-03, 9.13e-04, 8.42e-04)}  # 99.2, C in CE
WORDS = {"b_ok": "模型（この配置）の中で、√密度比の型と合う", "b_no": "合わない（傾き %.3f）", "b_undecided": "決められない（幅が線をまたぐ）",
         "unread": "読めない", "unread_ref": "読めない（参照）", "unread_fine": "読めない（細かい側に届かない）"}


# ---------------------------------------------------------------- D's code
def check_dcode(d):
    """T4 (first half): the SHA-256 of the seven files. Returns {file: (ok, sha)}."""
    out = {}
    for f, want in DFILES.items():
        p = os.path.join(d, f)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
        out[f] = (got == want, got)
    return out


def load_d(d):
    """D's 482_133 (which loads 482_129 -> 128 -> 127 -> 125, 126) from the checked directory; returns (P133, P129)."""
    bad = [f for f, (ok, _) in check_dcode(d).items() if not ok]
    if bad:
        raise RuntimeError("D の台本のファイルが commit %s の物と違う：%s" % (DCOMMIT[:7], bad))
    saved = list(sys.path)                        # D's scripts put the design checkout first on sys.path: restored
    try:                                           # after loading (else this package's own `prototypes` is shadowed,
        for p in (d, os.path.dirname(os.path.dirname(d))):          # e.g. in spawned workers)
            if p not in sys.path:
                sys.path.insert(0, p)
        spec = importlib.util.spec_from_file_location("d482_133", os.path.join(d, "482_133_band_pressure_theory.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod, mod.P129


class Model:
    """The quantities of one density ratio over D's march (cached by D's own _SOL)."""

    def __init__(self, march, rho):
        self.march, self.rho = march, rho

    def x(self, C, q):
        return self.march(self.rho, C, "P") if q == 1 else self.march(self.rho, C, "Ppi", q)

    def n(self, a, b):
        return float(np.linalg.norm(a - b))

    def rows(self):
        """Every quantity the readings use (the ladder of one density ratio)."""
        r = {"rho": self.rho, "D_pi": {}, "E2": {}, "E": {}, "S": {}, "Dq": {}, "dQ": {}}
        xr = self.x(CREF, QREF)
        for C in CS:
            r["D_pi"][C] = self.n(self.x(C, 1), self.x(C, QREF))
            r["E2"][C] = self.n(self.x(C, QREF), self.x(C / 2, QREF))
            for q in QS:
                r["S"][(q, C)] = self.n(self.x(C, q), self.x(C / 2, q))
                r["Dq"][(q, C)] = self.n(self.x(C, q), self.x(C, QREF))
        for C in CE:
            for q in QS + (QREF,):
                r["E"][(q, C)] = self.n(self.x(C, q), xr)
        for C in CF + (CF[-1] / 2,):                    # T1 for D_pi (C in CF) and E2 (C and C/2 in CF + 2^-9)
            r["dQ"][C] = self.n(self.x(C, QREF), self.x(C, QCHK))
        r["ref_dQ"] = self.n(xr, self.x(CREF, QCHK))
        r["ref_dC"] = self.n(xr, self.x(CREF / 2, QREF))
        r["t5"] = {C: self.n(self.x(C, 1), self.march(self.rho, C, "Ppi", 1)) / float(np.linalg.norm(self.x(C, 1)))
                   for C in (0.25, 0.03125)}
        return r


# ---------------------------------------------------------------- tool rows
def t1(r):
    """T1 (7529895810 1): the reference's change (Q x 4, C_ref / 2) <= 0.1 x the least value of each column's range."""
    L = LINES["t1"]
    e_min = min(r["E"][(q, C)] for q in QS for C in CE)
    d_min = min(r["D_pi"][C] for C in CF)
    k_min = min(r["E2"][C] for C in CF)
    dq_f = max(r["dQ"][C] for C in CF)
    dq_k = max(max(r["dQ"][C], r["dQ"][C / 2]) for C in CF)
    return {"E": max(r["ref_dQ"], r["ref_dC"]) <= L * e_min, "f_inf": dq_f <= L * d_min, "K2": dq_k <= L * k_min,
            "values": {"ref_dQ": r["ref_dQ"], "ref_dC": r["ref_dC"], "E_min": e_min, "dQ_f": dq_f, "D_pi_min": d_min,
                       "dQ_k": dq_k, "E2_min": k_min}}


def t2(r):
    """T2: D's 99.2 table (D_pi / C at CE, relative <= 0.5 %); D's script reproducing itself, not a validity row."""
    tab = T2_TABLE.get(r["rho"])
    if tab is None:
        return None
    rel = [abs(r["D_pi"][C] / C / v - 1.0) for C, v in zip(CE, tab)]
    return {"ok": max(rel) <= LINES["t2"], "rel": rel}


def t5(r):
    return {"ok": max(r["t5"].values()) <= LINES["t5"], "values": r["t5"]}


# ---------------------------------------------------------------- readings (the spec's rows)
def read_finf(r):
    """f_inf: D_pi / C at C in CF with C rho >= 10 and D_pi(C) / D_pi(C/2) in [1.8, 2.3]: (min, max, [C]) or None."""
    lo, hi = LINES["f_ratio"]
    cs = [C for C in CF if C * r["rho"] >= LINES["f_side"] and lo <= r["D_pi"][C] / r["D_pi"][C / 2] <= hi]
    if not cs:
        return None
    v = [r["D_pi"][C] / C for C in cs]
    return {"min": min(v), "max": max(v), "C": cs}


def read_k2(r, finf_max):
    """K2: E2 / (3/4 C^2) at C in CF with E2(C) / E2(C/2) in [3.6, 4.4] and T3 (f_inf C / Q <= 0.1 E2)."""
    lo, hi = LINES["k_ratio"]
    cs, drop = [], []
    for C in CF:
        if not lo <= r["E2"][C] / r["E2"][C / 2] <= hi:
            continue
        if finf_max is not None and finf_max * C / QREF > LINES["t3"] * r["E2"][C]:
            drop.append(C)
            continue
        cs.append(C)
    if not cs:
        return None
    v = [r["E2"][C] / (0.75 * C * C) for C in cs]
    return {"min": min(v), "max": max(v), "C": cs, "t3_dropped": drop}


def slope_b(per):
    """per: {rho: (f_inf (min, max), K2 (min, max))} of the readable ratios. s_b (least squares of log(f/K) on log rho,
    geometric means), the neighbours' slopes, the range from the ends, and the word."""
    rs = sorted(per)
    if len(rs) < 3:
        return {"word": WORDS["unread"], "n": len(rs)}
    lx = np.log10(rs)

    def fit(vals):
        return float(np.polyfit(lx, np.log10(vals), 1)[0])
    mid = [math.sqrt(per[r][0][0] * per[r][0][1]) / math.sqrt(per[r][1][0] * per[r][1][1]) for r in rs]
    s = fit(mid)
    ends = [fit([per[r][0][i] / per[r][1][j] for r in rs]) for i in (0, 1) for j in (0, 1)]
    lo, hi = min(ends + [s]), max(ends + [s])
    L = LINES["s_b"]
    if hi <= L and lo >= -L:
        w = WORDS["b_ok"]
    elif lo > L or hi < -L:
        w = WORDS["b_no"] % s
    else:
        w = WORDS["b_undecided"]
    nb = [float((math.log10(mid[i + 1]) - math.log10(mid[i])) / (lx[i + 1] - lx[i])) for i in range(len(rs) - 1)]
    return {"s_b": s, "range": [lo, hi], "neighbours": nb, "word": w, "n": len(rs)}


def read_order(r, q):
    """Column 1: S(C)/S(C/2) on the fine side (C rho / q <= theta), C and C/2 both there; >= 2 such C or 'unread'."""
    rho = r["rho"]
    cs = [C for C in CS if C * rho / q <= LINES["theta"] and (q, C / 2) in r["S"]]
    ratios = {C: r["S"][(q, C)] / r["S"][(q, C / 2)] for C in cs}
    if len(ratios) < 2:
        return {"word": WORDS["unread_fine"], "ratios": ratios}
    return {"ratios": ratios, "order": {C: math.log2(v) for C, v in ratios.items()}}


def side(C, rho, q):
    v = C * rho / q
    return "i" if v >= LINES["f_side"] else ("iii" if v <= LINES["theta"] else "ii")


def read_3b(r):
    """3b: per q, the C in CE whose S ratio < 3.3 (marked 'opposite' over 4.4: not used), by side (i) / (ii) / (iii);
    the needed q = the least q with no (i) or (iii) failure."""
    rows, need = {}, None
    for q in QS:
        fails, marks = [], []
        for C in CE:
            v = r["S"][(q, C)] / r["S"][(q, C / 2)]
            if v > LINES["opposite"]:
                marks.append(C)
            elif v < LINES["g2"]:
                fails.append((C, side(C, r["rho"], q), v))
        rows[q] = {"fails": fails, "opposite": marks}
        if need is None and not any(s in ("i", "iii") for _, s, _ in fails):
            need = q
    return {"rows": rows, "need": need if need is not None else "> %d" % QS[-1], "width": 4}


def read_3a(r):
    out = {}
    for C in CE:
        lim = (1.0 + LINES["eps_a"]) * r["E"][(QREF, C)]
        q = next((q for q in QS if r["E"][(q, C)] <= lim), None)
        out[C] = q if q is not None else "> %d" % QS[-1]
    return out


def qstar(rho, finf, k2):
    """q* = sqrt(rho f_inf / (theta eps_b K2)) and the rho-free floor 32 f_inf / (eps_b K2) (C = 1/32)."""
    th, eb = LINES["theta"], LINES["eps_b"]
    return {"q_star": math.sqrt(rho * finf / (th * eb * k2)), "floor": 32.0 * finf / (eb * k2)}


def cost_cp(e1, estar):
    """e1: {C: E^1(C)} for C in the range (coarse -> fine). The coarsest C with e1 <= E* at it and every finer C."""
    cs = sorted(e1, reverse=True)
    for i, C in enumerate(cs):
        if all(e1[c] <= estar for c in cs[i:]):
            return C
    return None


# ---------------------------------------------------------------- jobs
def ratio_job(args):
    """One density ratio in its own process (1 thread): the ladder's quantities and the per-ratio tool rows."""
    dcode, rho = args
    _, P129 = load_d(dcode)
    t0, c0 = time.perf_counter(), time.process_time()
    r = Model(P129.march, rho).rows()
    xr = P129.march(rho, CREF, "Ppi", QREF)
    e1 = {C: float(np.linalg.norm(P129.march(rho, C, "P") - xr)) for C in CS if C >= LINES["cp_min"]}
    r["E1_cost"] = e1
    r["wall_s"], r["cpu_s"] = time.perf_counter() - t0, time.process_time() - c0
    return r


def _jsonable(r):
    def k(x):
        return "%s_%g" % x if isinstance(x, tuple) else "%g" % x if isinstance(x, float) else str(x)

    def conv(v):
        if isinstance(v, dict):
            return {k(a): conv(b) for a, b in v.items()}
        return v
    return conv(r)


def tools(dcode, workers=5):
    """T1 .. T5 (one process per density ratio for T1 / T2 / T5; T4 in this process)."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    ok, info = {}, {}
    sh = check_dcode(dcode)
    P133, P129 = load_d(dcode)
    d_ok = {}
    for name, mod in (("482_129", P129), ("482_133", P133)):
        res = mod.tools()
        d_ok[name] = {k_: bool(v) for k_, v in res.items()}
    ok["T4"] = all(v for v, _ in sh.values()) and all(all(v.values()) for v in d_ok.values())
    info["T4"] = {"sha": {f: s for f, (_, s) in sh.items()}, "d_tools": d_ok, "commit": DCOMMIT}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rs = list(ex.map(ratio_job, [(dcode, rho) for rho in RHOS]))
    info["T1"] = {"%g" % r["rho"]: t1(r) for r in rs}
    info["T2"] = {"%g" % r["rho"]: t2(r) for r in rs if t2(r) is not None}
    info["T5"] = {"%g" % r["rho"]: t5(r) for r in rs}
    ok["T1"] = all(v["E"] and v["f_inf"] and v["K2"] for v in info["T1"].values())
    ok["T2"] = all(v["ok"] for v in info["T2"].values())
    ok["T5"] = all(v["ok"] for v in info["T5"].values())
    ok["T3"] = True                                   # T3 is applied per C inside read_k2 (dropped C recorded)
    return ok, info, rs


def read_all(rs):
    per, out = {}, {}
    for r in rs:
        t = t1(r)
        f = read_finf(r) if t["f_inf"] else None
        k = read_k2(r, f["max"] if f else None) if t["K2"] else None
        row = {"T1": t, "f_inf": f if f else WORDS["unread_ref"] if not t["f_inf"] else WORDS["unread"],
               "K2": k if k else WORDS["unread_ref"] if not t["K2"] else WORDS["unread"],
               "order": {q: read_order(r, q) for q in QS}, "3b": read_3b(r)}
        if t["E"]:
            row["E"] = {"%d_%g" % qc: v for qc, v in r["E"].items()}
            row["3a"] = read_3a(r)
            estar = LINES["estar"] * r["E"][(QREF, LINES["c_cost"])]
            row["cost_choice"] = {"E_star": estar, "C_P": cost_cp(r["E1_cost"], estar),
                                  "q_eps_1_8": row["3a"][LINES["c_cost"]]}
        else:
            row["E"] = row["3a"] = row["cost_choice"] = WORDS["unread_ref"]
        if f and k:
            per[r["rho"]] = ((f["min"], f["max"]), (k["min"], k["max"]))
            row["q_star"] = qstar(r["rho"], f["max"], k["min"])
        out["%g" % r["rho"]] = row
    out["b"] = slope_b(per)
    return out


def cost_rows(P129, choices):
    """Column 4's times (7529895810 6): after the ladder, one process, (i) and (ro) alternating, 3 times each; D's
    cache cleared before every run so each run is computed; perf_counter / process_time; loadavg before / after."""
    out = {}
    for rho, ch in choices.items():
        if not isinstance(ch, dict) or ch["C_P"] is None or not isinstance(ch["q_eps_1_8"], int):
            out[rho] = {"word": "届かない（比を作らない）", "choice": ch}
            continue
        runs = {"i": [], "ro": []}
        for _ in range(3):
            for arm, (C, form, q) in (("i", (ch["C_P"], "P", 1)), ("ro", (LINES["c_cost"], "Ppi", ch["q_eps_1_8"]))):
                P129._SOL.clear()
                l0 = open("/proc/loadavg").read().split()[:3]
                t0, c0 = time.perf_counter(), time.process_time()
                if form == "Ppi":
                    P129.march(float(rho), C, "Ppi", q)
                else:
                    P129.march(float(rho), C, "P")
                runs[arm].append({"wall": time.perf_counter() - t0, "cpu": time.process_time() - c0, "load": [l0, open("/proc/loadavg").read().split()[:3]]})
        steps = {"i": round(1 / ch["C_P"]), "ro": round(1 / LINES["c_cost"])}
        out[rho] = {"choice": ch, "runs": runs, "steps": steps, "sub_solves": {"i": steps["i"], "ro": steps["ro"] * ch["q_eps_1_8"]},
                    "wall_min": {a: min(x["wall"] for x in v) for a, v in runs.items()},
                    "cpu_min": {a: min(x["cpu"] for x in v) for a, v in runs.items()}}
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dcode = argv[argv.index("--dcode") + 1]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if argv[:1] == ["--tools"]:
        ok, info, _ = tools(dcode)
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(_jsonable(info), ensure_ascii=False, default=str), flush=True)
        return 0 if all(ok.values()) else 1
    outdir, out = argv[0], argv[1]
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    ok, info, rs = tools(dcode)
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    for r in rs:
        json.dump(_jsonable(r), open(os.path.join(outdir, "rho_%g.json" % r["rho"]), "w"), default=float)
    rec = {"tools": ok, "tools_info": _jsonable(info), "lines": LINES, "dcommit": DCOMMIT, "parallel": len(RHOS),
           "spec": "#482 A 7529811620・7529817115・7529895810（D 7529429152・7529743154・7529837883、E 7529878087・7529955911）",
           "note": "G2 の模型（D の 89〜99 節の時間の形 P・Pπ(q)。CCD ではなく、CCD から導いた作用素でもない）。1 つの配置"
                   "（平らで格子にそろう帯・波数 4・a = 0・N = 32）。模型の結果は、実際の二相流の性質ではない。T2 は D の台本の自己再現"}
    reads = read_all(rs)
    rec["reads"] = _jsonable(reads)
    print("stage=ladder %.0fs B=%s" % (time.time() - t0, reads["b"].get("word")), flush=True)
    _, P129 = load_d(dcode)
    rec["cost"] = _jsonable(cost_rows(P129, {k_: v.get("cost_choice") for k_, v in reads.items() if k_ != "b"}))
    rec["ladder"] = {"%g" % r["rho"]: {"wall_s": r["wall_s"], "cpu_s": r["cpu_s"]} for r in rs}
    rec["seconds"] = time.time() - t0
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("stage=done %.0fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
