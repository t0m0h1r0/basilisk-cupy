"""#319 / #449 (F, while the user's decision is pending): the run / record / read tools for V-5, along the skeleton of
design/180_r2_second_order_transport.md section 6 (Z1-Z4, E1-E8). NO lines, predictions or reading words here: the
runs' list, lines and readings are fixed later by D (when D's budget returns), before any run. These tools only make
the runs possible and lay the quantities side by side; nothing is run by this commit.

Forms compared: carry = "donor" (the current prototype) and "KA" (PR #451); every run is made for both through the
existing drivers (K-A by prototypes.mac_v3.ka.default_ka, so the drivers stay as they are).

Items -> runs (a run = (item, key, carry, kwargs); one JSON per run, resumable)
  Z1  degeneration: y0.y07_compare (V-2's W3, Couette, centre; N = 32, 64)
  Z2  the rate = T's limit: y010f.y010f(carry) (includes the density ratio 1000 oblique bands)
  Z3  one step against a formula written apart: stage0ka.k011; the density ratio 1 two-phase drop: the interior share
  Z4  time order (single phase, Y0-11): y0.y011 (both paths)
  E1  space order (single phase, Y0-11's flow): the fields at N in E1_NS and dt = T / 2^k, k in E1_KS (kept as npz)
  E2  conservation: E5's moving runs read for mass, momentum, divergence (not run again: C's minor 1 on #453)
  E3  free stream: free_stream(n, ratio, shape): two-phase uniform translation (the drop, the bands), max|q - U|
  E4  (i) stage1.y7_run (the 4 runs);  (ii) stage1.y5_run(n = 32, ratio, dtn): finished or not, the max-speed ratio
  E5  the oblique moving interface: stage1.y5_run(translate=True, n): the tangential / normal errors, kinetic energy
  E6  Galilean boost: stage1.y5_run with translate False / True (the error ratio, per form)
  E7  the improvement: the KA / donor ratios of E1, E5, E6 (in ``read``)
  E8  E4 (ii)'s runs read with each form; V-2's W4 seeded runs (prototypes.mac_v2.seeded.run_seeded) with each form
      are NOT in jobs() yet (to be wired when D fixes E8's configurations: run_seeded inside default_ka builds K-A)
The lists (N, ratios, dtn) below are placeholders of the skeleton's ranges, to be fixed by D's V-5 design.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

E1_NS, E1_KS = (32, 64, 128, 256), (6, 7, 8, 9)
E4_RATIOS, E4_DTNS = (1e3, 1e4, 1e5, 1e6), (0.125, 0.25)
FORMS = ("donor", "KA")


def free_stream(n=32, ratio=1e3, shape="drop", t_end=1.0, tol=1e-10, U=(1.0, 0.37)):
    """E3: the two-phase uniform translation (Y0-6's form with the density ratio as a parameter)."""
    from prototypes.mac_v2.tp import TwoPhaseGrid
    from prototypes.mac_v2.runs2 import _nsteps
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.y0 import initial_fraction
    h = 1.0 / n
    g = TwoPhaseGrid(n, "periodic", rho=(1.0, 1.0 / ratio), mu=(0.0, 0.0))
    f = initial_fraction(n, shape)
    u, v = g.zeros()
    u, v = u + U[0], v + U[1]
    I = S1V3(g, tol=tol, uref=1.0)
    dt = 0.25 * h
    dev, status = 0.0, "DONE"
    t0 = time.time()
    try:
        for s in range(_nsteps(t_end, dt)):
            f, u, v = I.step(f, u, v, s * dt, dt)
            dev = max(dev, float(max(np.abs(u - U[0]).max(), np.abs(v - U[1]).max())))
            if not np.isfinite(dev):
                status = "NONFINITE"
                break
    except RuntimeError as exc:
        status = "UNCONVERGED: " + repr(exc)[:120]
    return {"n": n, "ratio": ratio, "shape": shape if isinstance(shape, str) else list(shape), "status": status,
            "dev_max": dev, "seconds": time.time() - t0}


def _e1_field(n, k, path):
    from prototypes.mac_v3.y0 import y011_run
    u, v = y011_run(0.25 / 2 ** k, n=n, nu=0.01 if path == "i" else 0.0, T=0.25, U=(0.5, 0.3), path=path)
    return {"u": u.tolist(), "v": v.tolist()}


def jobs():
    out = []
    for c in FORMS:
        out += [("Z1", "w3_n%d" % n, c, {"n": n}) for n in (32, 64)]
        out += [("Z2", "y010f", c, {}), ("Z3", "drop_ratio1_share", c, {}), ("Z4", "y011", c, {})]
        out += [("E1", "%s_n%d_k%d" % (p, n, k), c, {"n": n, "k": k, "path": p})
                for p in ("i", "ii") for n in E1_NS for k in E1_KS]
        # E2 reads E5's moving runs (C's minor 1 on #453: the same y5_run, not run twice)
        out += [("E3", "%s_r%g_n%d" % (sh if isinstance(sh, str) else "band%d%d" % sh, r, 32), c,
                 {"n": 32, "ratio": r, "shape": sh}) for sh in ("drop", (1, 2)) for r in (1e3, 1e6)]
        out += [("E4i", "r%g_%s" % (r, ic), c, {"ratio": r, "ic": ic}) for r in (1e3, 1e6) for ic in ("L", "S")]
        out += [("E4ii", "r%g_dtn%g" % (r, d), c, {"n": 32, "ratio": r, "dtn": d}) for r in E4_RATIOS for d in E4_DTNS]
        out += [("E5", "%s_n%d" % ("moving" if t else "still", n), c, {"n": n, "translate": t})
                for t in (True, False) for n in (32, 64, 128)]
    return out


def run_one(item, key, carry, kw):
    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.ka import default_ka
    import contextlib
    ctx = default_ka() if carry == "KA" else contextlib.nullcontext()
    with ctx:
        if item == "Z1":
            import gzip
            from prototypes.mac_v3.y0 import y07_compare
            recs = {}
            for p in range(1, 5):
                with gzip.open("docs/figures/mac_v2_main.part%d.json.gz" % p) as fh:
                    recs.update(json.load(fh)["runs"])
            r = {k: v for k, v in y07_compare(recs, kw["n"]).items() if k not in ("v3_errors", "v2_errors")}
        elif item == "Z2":
            from prototypes.mac_v3.y010f import y010f
            r = y010f(carry=carry)
        elif item == "Z3":
            from prototypes.mac_v3.stage0ka import k011
            from prototypes.mac_v3.ka import cv_masks, uniform_cells
            from prototypes.mac_v3.y0 import initial_fraction
            f = initial_fraction(32, "drop")
            mu, mv = cv_masks(uniform_cells(f, 1.0, 1.0, True, True), True, True)
            r = {"k011": k011(), "ratio1_interior_share": float((mu.sum() + mv.sum()) / (mu.size + mv.size))}
        elif item == "Z4":
            from prototypes.mac_v3.y0 import y011
            r = {p: y011(path=p) for p in ("i", "ii")}
        elif item == "E1":
            r = _e1_field(kw["n"], kw["k"], kw["path"])
        elif item in ("E2", "E5"):
            r = S.y5_run(n=kw["n"], translate=kw["translate"])
        elif item == "E3":
            r = free_stream(n=kw["n"], ratio=kw["ratio"], shape=kw["shape"])
        elif item == "E4i":
            r = S.y7_run(ratio=kw["ratio"], ic=kw["ic"])
        elif item == "E4ii":
            r = S.y5_run(n=kw["n"], ratio=kw["ratio"], dtn=kw["dtn"])
        else:
            raise ValueError(item)
    return r


def _commit():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def _job(a):
    outdir, item, key, carry, kw = a
    p = os.path.join(outdir, "%s_%s_%s.json" % (item, key, carry))
    if os.path.exists(p):                                     # resumed: read keeps its commit (C's minor 2)
        return p
    t0 = time.time()
    try:
        r = run_one(item, key, carry, kw)
    except Exception as exc:                                  # noqa: BLE001 -- recorded as CRASHED
        r = {"status": "CRASHED", "blew": repr(exc)[:300]}
    r = dict(r if isinstance(r, dict) else {"result": r}, item=item, key=key, carry=carry, kwargs=kw,
             wall_seconds=time.time() - t0, commit=_commit())
    with open(p + ".tmp", "w") as fh:
        json.dump(r, fh, default=float)
    os.replace(p + ".tmp", p)
    print("run=%s %s %s %.0fs" % (item, key, carry, time.time() - t0), flush=True)
    return p


def _load(outdir, item, key, carry):
    p = os.path.join(outdir, "%s_%s_%s.json" % (item, key, carry))
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def _ratio(a, b):
    """E's minor on #453: a zero or absent denominator gives None, not an error."""
    return None if (a is None or b is None or b == 0) else a / b


def read(outdir):
    """The quantities side by side, per item and form (no lines, no words)."""
    from prototypes.mac_v3.y0 import _tg
    T = {"E2": {}, "E3": {}, "E4i": {}, "E4ii": {}, "E5": {}, "E1": {}, "E6": {}, "E7": {}}
    commits = set()
    for name in os.listdir(outdir) if os.path.isdir(outdir) else []:
        if name.endswith(("_donor.json", "_KA.json")):         # the run records only
            with open(os.path.join(outdir, name)) as fh:
                commits.add(json.load(fh).get("commit"))
    T["commits"] = sorted(c for c in commits if c) + (["(missing)"] if None in commits else [])
    T["warning_mixed_versions"] = len(commits) > 1           # C's minor 2: records of different code versions
    for c in FORMS:
        for n in (32, 64):
            r = _load(outdir, "E5", "moving_n%d" % n, c)
            T["E2"]["%s|n%d" % (c, n)] = None if r is None else {k: r.get(k) for k in ("status", "mass", "momentum", "div")}
        for item, k, cc, _kw in jobs():                         # E's major 1 on #453: no reuse of a name
            if item == "E3" and cc == c:
                r = _load(outdir, "E3", k, c)
                T["E3"]["%s|%s" % (c, k)] = None if r is None else {x: r.get(x) for x in ("status", "dev_max")}
        for _, k, cc, _ in [j for j in jobs() if j[0] == "E4i" and j[2] == c]:
            r = _load(outdir, "E4i", k, c)
            T["E4i"]["%s|%s" % (c, k)] = None if r is None else {x: r.get(x) for x in
                                                                 ("status", "r_max", "r_step1", "P", "margin_min", "W_min")}
        for _, k, cc, _ in [j for j in jobs() if j[0] == "E4ii" and j[2] == c]:
            r = _load(outdir, "E4ii", k, c)
            T["E4ii"]["%s|%s" % (c, k)] = None if r is None else {x: r.get(x) for x in ("status", "blew", "cfl_max")}
        for t in ("moving", "still"):
            for n in (32, 64, 128):
                r = _load(outdir, "E5", "%s_n%d" % (t, n), c)
                T["E5"]["%s|%s|n%d" % (c, t, n)] = None if r is None else {
                    "status": r.get("status"), "ke_increase_max": r.get("ke_increase_max"),
                    "tangential_L2_all": {s: v["tangential_L2_all"] for s, v in r.get("samples", {}).items()},
                    "normal_max_all": {s: v["normal_max_all"] for s, v in r.get("samples", {}).items()}}
        # E1: the errors of the plain fields and of the time extrapolations (first and second order), per N
        for p in ("i", "ii"):
            for n in E1_NS:
                F = {k: _load(outdir, "E1", "%s_n%d_k%d" % (p, n, k), c) for k in E1_KS}
                if any(v is None or "u" not in v for v in F.values()):   # absent or CRASHED: its statuses only
                    T["E1"]["%s|%s|n%d" % (c, p, n)] = {"missing_or_crashed": {
                        kk: (None if v is None else v.get("status")) for kk, v in F.items() if v is None or "u" not in v}}
                    continue
                F = {k: (np.array(v["u"]), np.array(v["v"])) for k, v in F.items()}
                ue, ve = _tg(n, 0.25, 0.01 if p == "i" else 0.0, (0.5, 0.3))
                err = lambda a: float(max(np.abs(a[0] - ue).max(), np.abs(a[1] - ve).max()))  # noqa: E731
                k = E1_KS
                R1 = [2 * F[k[-1]][q] - F[k[-2]][q] for q in (0, 1)]
                R2 = [(8 * F[k[-1]][q] - 6 * F[k[-2]][q] + F[k[-3]][q]) / 3 for q in (0, 1)]
                R2c = [(8 * F[k[-2]][q] - 6 * F[k[-3]][q] + F[k[-4]][q]) / 3 for q in (0, 1)]   # one coarser
                R1c = [2 * F[k[-2]][q] - F[k[-3]][q] for q in (0, 1)]
                dif = lambda a, b: float(max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()))  # noqa: E731
                T["E1"]["%s|%s|n%d" % (c, p, n)] = {          # C's minor 3: the premise quantities beside the errors
                    "plain": {kk: err(F[kk]) for kk in k}, "R1": err(R1), "R2": err(R2),
                    "R1_shift": dif(R1, R1c), "R2_shift": dif(R2, R2c), "R2_third_order_est": dif(R2, R2c) / 7.0}
    # E6, E7: the ratios
    for c in FORMS:
        for n in (32, 64, 128):
            a, b = T["E5"].get("%s|moving|n%d" % (c, n)), T["E5"].get("%s|still|n%d" % (c, n))
            if a and b and a["tangential_L2_all"] and b["tangential_L2_all"]:
                T["E6"]["%s|n%d" % (c, n)] = {s: _ratio(a["tangential_L2_all"][s], b["tangential_L2_all"][s])
                                              for s in a["tangential_L2_all"] if s in b["tangential_L2_all"]}
    for key, v in T["E5"].items():
        if key.startswith("KA|") and v and v["tangential_L2_all"]:
            d = T["E5"].get("donor|" + key[3:])
            if d and d["tangential_L2_all"]:
                T["E7"]["E5|" + key[3:]] = {s: _ratio(v["tangential_L2_all"][s], d["tangential_L2_all"][s])
                                             for s in v["tangential_L2_all"] if s in d["tangential_L2_all"]}
    for key, v in T["E1"].items():
        if key.startswith("KA|") and v and "R1" in v:
            d = T["E1"].get("donor|" + key[3:])
            if d and "R1" in d:
                T["E7"]["E1|" + key[3:]] = {q: _ratio(v[q], d[q]) for q in ("R1", "R2")}
    return T


def main(argv):
    """python -m prototypes.mac_v3.v5 run OUTDIR [ITEM,ITEM..] [WORKERS] | read OUTDIR OUT.json | list"""
    if argv[0] == "list":
        for j in jobs():
            print(j[0], j[1], j[2])
        print(len(jobs()), "runs")
        return 0
    if argv[0] == "run":
        from concurrent.futures import ProcessPoolExecutor
        outdir = argv[1]
        items = set(argv[2].split(",")) if len(argv) > 2 and argv[2] else None
        os.makedirs(outdir, exist_ok=True)
        todo = [(outdir,) + j for j in jobs() if items is None or j[0] in items]
        print("stage=start runs=%d" % len(todo), flush=True)
        with ProcessPoolExecutor(int(argv[3]) if len(argv) > 3 else 8) as ex:
            list(ex.map(_job, todo))
        print("stage=done", flush=True)
        return 0
    if argv[0] == "read":
        with open(argv[2], "w") as fh:
            json.dump(read(argv[1]), fh, default=float)
        return 0
    raise SystemExit(main.__doc__)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
