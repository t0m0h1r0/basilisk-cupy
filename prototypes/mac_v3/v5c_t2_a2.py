"""#180 G2a (a-2), note 169 (PR #532, C / E OK): does the first-order term in tau remain in KA1 (the prototype's
transport), KAf (#525: the transport as a product of small steps h_fix = T/(148*64)) and MA (#531: the merged carried
value), at density ratios 10, 100, 1000; its coefficient and width. NOT "second order or 1.7-1.8" (#518 29.3).
The runs and the reading are fixed in this commit before the run; run after C / E OK and F's go.

Runs: the plan table of note 169 section 8 (read by machine; the tiers chosen by F: A, and T4 the m_w tool row; stage C
  is not run and e_k against it not read: F's decision on #533, comment 7366091265).
  Each run: T2 (Y5 moving, uniform viscosity, P1c, K-A), y5_run(n, translate, uniform_mu, ratio, n_steps = steps,
  tol, band_shift_cells, keep_fields, keep_steps = (read2_step,)); the form by context (KA1: none; KAf:
  substep_transport(h_fix); MA: merged_transport(m_w)); the driver writes m_w / h_fix / read2_step from the instance and
  the plan into the dossier's settings, as note 169 8 says.
Gate (note 169 3): the time / dossier / plan gate per run (expect = the plan's "expect" only); per group (form, ratio, N,
  position): free [dt, steps], dt * steps = T, the complete column of steps; the floor run with its k = 4 run (tol only).
  (T3) KA1, ratio 1000, N = 64, position 0, k = 0..3 equal to #511's records (if given); (T4) MA m_w 8 / 64 vs 16:
  d_k within 5 %; (T5) d_3 >= 30 x the floor.
Reading (note 169 4, per form, ratio, N, position, read time, region, norm): d_k (k = 0..3), p_k, the fit of
  d_k = A (3/4) tau_k^2 + B (1/2) tau_k with each row divided by tau_k^2 (condition number recorded), B's width over
  the read times (and positions if run), the share of the first-order term (4 - R)/R and the bound 2/R (C's minor on
  #532), and (L-i)..(L-iv): (L-ii) B's width excludes 0 and 1/2 |B| tau_0 >= 0.1 d_0 over all of it -> 1 次の項が残る;
  (L-iii) the width includes 0 or 1/2 |B| tau_0 < 0.1 d_0 over all of it -> 見えない; otherwise (L-iv) 読めない;
  any tool row false or under the floor -> (L-i) 読めない. The words of #493 5.4 are recorded beside (unchanged).
Usage: python -m prototypes.mac_v3.v5c_t2_a2 <outdir> <out.json> <tiers, e.g. A,T4> [<#511 runs dir for T3>]
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time

import numpy as np

T2 = 0.5747126436781609
TAU0 = T2 / 148
NOTE = os.path.join("docs", "notes", "169_g2a_a2_plan.md")
REGIONS = ("重い相の内部", "軽い相の内部", "帯")
J_SHIFT = {32: 2, 64: 1}


def load_plan(path=NOTE):
    s = open(path, encoding="utf-8").read()
    i = s.index("<!-- plan:g2a-a2 -->")
    a = s.index("```json", i) + len("```json")
    b = s.index("```", a)
    return json.loads(s[a:b])["runs"]


def parse(key):
    """'MA_r1000_n32_p13_k4_floor_mw8' -> dict(form, ratio, n, pos, k, floor, ref, mw)."""
    parts = key.split("_")
    out = {"form": parts[0], "ratio": float(parts[1][1:]), "n": int(parts[2][1:]), "pos": parts[3][1:],
           "floor": "floor" in parts, "ref": "ref" in parts, "k": None, "mw": None}
    for p in parts[4:]:
        if p.startswith("k"):
            out["k"] = int(p[1:])
        if p.startswith("mw"):
            out["mw"] = int(p[2:])
    return out


def _ctx(form, ex):
    if form == "KAf":
        from prototypes.mac_v3.substep_transport import substep_transport
        return substep_transport(ex["h_fix"])
    if form == "MA":
        from prototypes.mac_v3.ma import merged_transport
        return merged_transport(m_w=ex["m_w"])
    return contextlib.nullcontext()


def _do(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.stage1 import y5_run
    outdir, key, ex = a
    p = os.path.join(outdir, key + ".npz")
    if os.path.exists(p):
        return p
    k = parse(key)
    built = []
    t0 = time.time()
    with default_ka(), default_form("P1c"), _ctx(k["form"], ex):
        inner = S1V3.__init__                                    # the instances built (the transport's m_w / h_fix)

        def spy(obj, *x, **y):
            inner(obj, *x, **y)
            built.append(obj)
        S1V3.__init__ = spy
        try:
            rec = y5_run(n=ex["N"], translate=ex["translate"], uniform_mu=ex["uniform_mu"], ratio=ex["rho_ratio"],
                         n_steps=ex["steps"], tol=ex["tol"], band_shift_cells=ex["band_shift_cells"], keep_fields=True,
                         keep_steps=(ex["read2_step"],))
        finally:
            S1V3.__init__ = inner
    d = rec["dossier"]
    T = built[-1].T if built else None
    if k["form"] == "MA":
        d["settings"]["m_w"] = getattr(T, "m_w", None)                 # from the instance
    if k["form"] == "KAf":
        d["settings"]["h_fix"] = getattr(T, "h_fix", None)
    d["settings"]["read2_step"] = ex["read2_step"] if ex["read2_step"] in rec.get("fields_at", {}) else None
    f, u, v = rec["fields"]
    f2, u2, v2 = rec.get("fields_at", {}).get(ex["read2_step"], (np.zeros_like(f),) * 3)
    np.savez(p + ".tmp.npz", f=f, u=u, v=v, f2=f2, u2=u2, v2=v2, status=rec["status"],
             time_record=json.dumps(rec["time_record"]), dossier=json.dumps(d, default=float))
    os.replace(p + ".tmp.npz", p)
    print("run=%s %s %.0fs" % (key, rec["status"], time.time() - t0), flush=True)
    return p


def _load(outdir, key):
    p = os.path.join(outdir, key + ".npz")
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {"f": z["f"], "q": np.concatenate([z["u"].ravel(), z["v"].ravel()]),
            "q2": np.concatenate([z["u2"].ravel(), z["v2"].ravel()]), "status": str(z["status"]),
            "time_record": json.loads(str(z["time_record"])), "dossier": json.loads(str(z["dossier"]))}


# ---- the reading ------------------------------------------------------------------------------------------------------
def fit(d, taus):
    """d_k = A (3/4) tau_k^2 + B (1/2) tau_k, rows divided by tau_k^2 (relative weights). Returns A, B, cond."""
    t = np.asarray(taus, float)
    X = np.array([0.75 * t ** 2, 0.5 * t]).T / (t[:, None] ** 2)
    y = np.asarray(d, float) / t ** 2
    Xn = X / np.linalg.norm(X, axis=0)
    s = np.linalg.svd(Xn, compute_uv=False)
    (A, B), *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(A), float(B), float(s[0] / s[-1])


def l_word(Bs, d0s, tools_ok):
    """(L-i)..(L-iv) of note 169 4.5 over the width (lists over read times / positions)."""
    if not tools_ok or not Bs:
        return "L-i", "読めない"
    shares = [0.5 * abs(B) * TAU0 / d0 for B, d0 in zip(Bs, d0s)]
    excl0 = min(Bs) > 0 or max(Bs) < 0
    if excl0 and all(x >= 0.1 for x in shares):
        return "L-ii", "1 次の項が残る"
    if (not excl0) or all(x < 0.1 for x in shares):
        return "L-iii", "1 次の項は、この列と幅では見えない"
    return "L-iv", "読めない（幅を併記）"


def group_keys(plan, tiers):
    groups = {}
    for key, e in plan.items():
        if e["tier"] not in tiers:
            continue
        k = parse(key)
        if k["ref"]:
            continue
        gid = (k["form"], k["ratio"], k["n"], k["pos"], k["mw"])
        groups.setdefault(gid, {})["floor" if k["floor"] else k["k"]] = key
    return groups


def read(outdir, tiers=("A", "T4")):
    from prototypes import dossier as DS
    from prototypes.mac_v3 import v5b_run as R
    dc = R._dc()
    plan = load_plan()
    groups = group_keys(plan, tiers)
    res = {"groups": {}, "missing": []}
    for gid, keys in groups.items():
        name = "%s_r%g_n%d_p%s%s" % (gid[0], gid[1], gid[2], gid[3], "" if gid[4] is None else "_mw%d" % gid[4])
        if any(x not in keys for x in list(range(5)) + ["floor"]):
            res["groups"][name] = {"word": ("L-i", "読めない（本が欠けている）")}
            continue
        L = {x: _load(outdir, keys[x]) for x in list(range(5)) + ["floor"]}
        miss = [keys[x] for x, v in L.items() if v is None]
        if miss:
            res["missing"] += miss
            res["groups"][name] = {"word": ("L-i", "読めない（本が欠けている）")}
            continue
        T = L[0]["time_record"]["t_end_target"]
        T_ok = abs(T - T2) <= 1e-12 * T2                             # E's minor on #532: T against the moving period
        gates = {}
        for x, v in L.items():
            gates[x] = DS.check_dossier([v["dossier"]], {"t_end": T, "t_measure": v["time_record"].get("t_measure_target", [])},
                                        {"free": [], "expect": plan[keys[x]]["expect"]})["status"]
        steps_col = DS.table(["steps"], [[148 * 2 ** k] for k in range(5)], complete=True)
        grp = DS.check_dossier([L[k]["dossier"] for k in range(5)],
                               {"t_end": T, "t_measure": L[0]["time_record"].get("t_measure_target", [])},
                               {"free": ["dt", "steps", "read2_step"], "relations": [DS.product("dt", "steps", T), steps_col]})
        flo = DS.check_dossier([L[4]["dossier"], L["floor"]["dossier"]], {"t_end": T, "t_measure": L[4]["time_record"].get("t_measure_target", [])},
                               {"free": ["tol"]})
        tools_ok = T_ok and all(g == "OK" for g in gates.values()) and grp["status"] == "OK" and flo["status"] == "OK" and all(
            v["status"] == "DONE" for v in L.values())
        n = gid[2]
        Rg = R._regions(n, L[4]["f"])
        regs = {}
        for reg in REGIONS:
            m = Rg[reg]
            if int(m.sum()) < 10:
                regs[reg] = {"word": ("L-i", "読めない（領域が小さい）"), "faces": int(m.sum())}
                continue
            out = {"faces": int(m.sum())}
            for kind in ("max", "L2"):
                Bs, d0s, per_time = [], [], {}
                for tname, qk in (("T", "q"), ("T-j tau0", "q2")):
                    q = [L[k][qk][m] for k in range(5)]
                    d = [float(dc.norm(q[k] - q[k + 1], None, kind)) for k in range(4)]
                    fl = float(dc.noise_floor(q[4], L["floor"][qk][m], None, kind))
                    taus = [TAU0 / 2 ** k for k in range(4)]
                    A, B, cond = fit(d, taus)
                    Rr = d[2] / d[3] if d[3] > 0 else None
                    per_time[tname] = {"d": d, "p": [math.log2(d[k] / d[k + 1]) if d[k] > 0 and d[k + 1] > 0 else None for k in range(3)],
                                       "A": A, "B": B, "cond": cond, "floor": fl, "under_floor": d[3] < 30 * fl,
                                       "share_if_rest_2nd": (4 - Rr) / Rr if Rr else None, "share_bound": 2 / Rr if Rr else None}
                    Bs.append(B)
                    d0s.append(d[0])
                under = any(v["under_floor"] for v in per_time.values())
                out[kind] = {"times": per_time, "B_range": [min(Bs), max(Bs)],
                             "word": l_word(Bs, d0s, tools_ok and not under)}
            regs[reg] = out
        res["groups"][name] = {"tools": {"T": T, "T_ok": T_ok, "gates": gates, "group": grp["status"],
                                         "floor": flo["status"], "ok": tools_ok}, "regions": regs}
    res["T4"] = t4(res)
    if res["T4"]["ok"] is False:                                  # note 169 3 (T4): MA is not read
        for name, g in res["groups"].items():
            if name.startswith("MA_") and "regions" in g:
                for r in g["regions"].values():
                    for kind in ("max", "L2"):
                        if kind in r:
                            r[kind]["word"] = ("L-i", "読めない（T4：m_w に依る）")
    return res


def t4(res):
    """(T4) MA, ratio 1000, N = 32, position 0: d_k with m_w = 8 and 64 within 5 % of m_w = 16 (every region, both
    norms, both read times). None if the runs are not read."""
    base = res["groups"].get("MA_r1000_n32_p0", {}).get("regions")
    devs = []
    for mw in (8, 64):
        other = res["groups"].get("MA_r1000_n32_p0_mw%d" % mw, {}).get("regions")
        if base is None or other is None:
            return {"ok": None, "max_rel_dev": None}
        for reg, r in base.items():
            for kind in ("max", "L2"):
                if kind not in r or kind not in other.get(reg, {}):
                    continue
                for tn, tv in r[kind]["times"].items():
                    o = other[reg][kind]["times"][tn]["d"]
                    devs += [abs(a - b) / abs(a) for a, b in zip(tv["d"], o) if a != 0]
    m = max(devs) if devs else None
    return {"ok": None if m is None else m <= 0.05, "max_rel_dev": m}    # nothing compared: not read


def t3(outdir, old):
    """(T3) KA1, ratio 1000, N = 64, position 0, k = 0..3 against #511's records: max |q - q_511|."""
    import numpy as np
    out = {}
    for k in range(4):
        a = _load(outdir, "KA1_r1000_n64_p0_k%d" % k)
        p = os.path.join(old, "T2_P1c_-_n64_k%d_tol1e-10.npz" % k)
        if a is None or not os.path.exists(p):
            out[k] = None
            continue
        z = np.load(p)
        out[k] = float(np.abs(a["q"] - np.concatenate([z["u"].ravel(), z["v"].ravel()])).max())
    return {"diffs": out, "ok": all(v == 0.0 for v in out.values()) if all(v is not None for v in out.values()) else None}


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out, tiers = argv[0], argv[1], tuple(argv[2].split(","))
    os.makedirs(outdir, exist_ok=True)
    plan = load_plan()
    jobs = [(outdir, key, e["expect"]) for key, e in plan.items() if e["tier"] in tiers]
    jobs.sort(key=lambda a: -a[2]["N"] ** 2 * a[2]["steps"])
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "20"))) as ex:
        list(ex.map(_do, jobs))
    res = read(outdir, tiers)
    if len(argv) > 3:
        res["T3"] = t3(outdir, argv[3])
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", len(res["groups"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
