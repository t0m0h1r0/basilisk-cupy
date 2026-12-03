"""#319 V-5a, the rows that do not depend on G2 (Z1-Z3, E3-E5), in the prototype's current form P1c with K-A -- the
formal runs of docs/notes/167_v5a_p1c_formal_table.md (PR #526, C / E OK; F 2026-12-02: 流してよい). The runs and the
reading are fixed in this commit before the run.

Runs (28; every run inside default_ka() and default_form("P1c"); the integrators built are captured to read the scheme
from the instance):
  Z1     y0.y07_compare (Couette, centre) N = 32, 64                                         2
  Z2     y010f.y010f(carry="KA")                                                              1
  Z3     stage0ka.k011 + the density ratio 1 drop's interior face share                       1
  E3     free_stream: drop and band (1, 2) x ratio 1e3, 1e6, N = 32, t = 1                    4
  C+/C-  free_stream: the drop, ratio 1 (C+); ratio 1e3 with u' = 1e-6 sin(2 pi y) (C-)      2
  E4i    stage1.y7_run: ratio 1e3, 1e6 x disturbance L, S (N = 64, 1024 steps)               4
  E4ii   stage1.y5_run: N = 32, ratio 1e3, 1e4, 1e5, 1e6 x dt N = 0.125, 0.25, time-aligned
         (n_steps = 4 ceil(T N / (4 dtN)))                                                    8
  E5     stage1.y5_run(translate = True / False): N = 32, 64, 128, n_steps = 148 N / 32 (dt N fixed), the extra
         sample at step m/4 + 2 (note 167 5: T/4, T/2, T put the band at its initial position relative to the grid)   6
Gate (note 167 3): E3, C+/C-, E4i, E4ii: each run's dossier (time: steps x dt to the run's end; scheme from the captured
  instance: required form P1c, carry KA) through prototypes.dossier.check_dossier (a group of one run, free = []).
  E5: per translate, the group N = 32, 64, 128 with free N, dt, steps, relations dt N fixed and dt steps = T.
  Z1-Z3: Z2 and Z3 are the transport's operator identities (no integrator is built: the form P1c does not act;
  recorded as such); Z1 builds one integrator per N (its scheme is checked: P1c, KA); the time gate does not apply to
  Z1-Z3 (no time comparison).
Words: note 167 6 (no new word). A row is "確かめられない（本が <status>）" if a run is not DONE, and gives no word if
  its gate is not OK. The controls: C+ dev_max <= 10 eps and C- dev_max >= 1e-7 (and C-'s E3 word "保たない"); if either
  fails, E3 is not read ("読めない：対照").
Usage: python -m prototypes.mac_v3.v5a_p1c <outdir> <out.json>     (run from the repository root)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings

import numpy as np

EPS = 2.220446049250313e-16
T_Y5 = 0.5747126436781609
REQ = {"scheme.form": "P1c", "scheme.carry": "KA"}


class capture:
    """Within: every S1V3 / S1Box built is appended to self.built."""

    def __enter__(self):
        from prototypes.mac_v3 import grid3 as G3
        from prototypes.mac_v3 import s1v3 as S3
        self.built = []
        self.saved = [(S3.S1V3, S3.S1V3.__init__), (G3.S1Box, G3.S1Box.__init__)]
        built = self.built

        def wrap(init):
            def new(self, *a, **k):
                init(self, *a, **k)
                built.append(self)
            return new
        for cls, init in self.saved:
            cls.__init__ = wrap(init)
        return self

    def __exit__(self, *exc):
        for cls, init in self.saved:
            cls.__init__ = init
        return False


def jobs():
    out = [("Z1", "n%d" % n, {"n": n}) for n in (32, 64)]
    out += [("Z2", "y010f", {}), ("Z3", "k011_share", {})]
    out += [("E3", "%s_r%g" % (sh if isinstance(sh, str) else "band12", r), {"ratio": r, "shape": sh, "eps": 0.0})
            for sh in ("drop", (1, 2)) for r in (1e3, 1e6)]
    out += [("C+", "drop_r1", {"ratio": 1.0, "shape": "drop", "eps": 0.0}),
            ("C-", "drop_r1000_eps", {"ratio": 1e3, "shape": "drop", "eps": 1e-6})]
    out += [("E4i", "r%g_%s" % (r, ic), {"ratio": r, "ic": ic}) for r in (1e3, 1e6) for ic in ("L", "S")]
    out += [("E4ii", "r%g_dtn%g" % (r, d), {"ratio": r, "dtn": d}) for r in (1e3, 1e4, 1e5, 1e6) for d in (0.125, 0.25)]
    out += [("E5", "%s_n%d" % ("moving" if t else "still", n), {"n": n, "translate": t})
            for t in (True, False) for n in (32, 64, 128)]
    return out


@__import__("functools").lru_cache(maxsize=None)
def y5_period(ratio=None, translate=False):
    """The period of stage1.y5_run's configuration (the same construction: Shear, nvec (1, 2), RHO / ratio, MU).
    #528: E4 (ii) and the still E5 are NOT T2's period (the viscosity ratio 55 and U = 0)."""
    from cases.r0_shear import MU, RHO, Shear
    rho = RHO if ratio is None else (1.0, 1.0 / ratio)
    return Shear(n=(1, 2), U=(1.0, 0.37) if translate else (0.0, 0.0), rho=rho, mu=MU).period()


def e4ii_steps(n, dtn, T):
    """The table's rule (note 167 2): n_steps = 4 ceil(T N / (4 dtN)) with the run's OWN period T (#528)."""
    return 4 * math.ceil(T * n / (4 * dtn))


def free_stream_p(n=32, ratio=1e3, shape="drop", eps=0.0, t_end=1.0, tol=1e-10, U=(1.0, 0.37)):
    """v5.free_stream with the initial u' = eps sin(2 pi y) (note 167 3, C-) and its time record."""
    from prototypes.mac_v2.runs2 import _nsteps
    from prototypes.mac_v2.tp import TwoPhaseGrid
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.y0 import initial_fraction
    h = 1.0 / n
    g = TwoPhaseGrid(n, "periodic", rho=(1.0, 1.0 / ratio), mu=(0.0, 0.0))
    f = initial_fraction(n, shape)
    u, v = g.zeros()
    y = (np.arange(n) + 0.5) * h
    u, v = u + U[0] + eps * np.sin(2 * np.pi * y)[None, :], v + U[1]
    I = S1V3(g, tol=tol, uref=1.0)
    dt = 0.25 * h
    steps = _nsteps(t_end, dt)
    dev, status, taken = 0.0, "DONE", 0
    try:
        for s in range(steps):
            f, u, v = I.step(f, u, v, s * dt, dt)
            taken = s + 1
            dev = max(dev, float(max(np.abs(u - U[0]).max(), np.abs(v - U[1]).max())))
            if not np.isfinite(dev):
                status = "NONFINITE"
                break
    except RuntimeError as exc:
        status = "UNCONVERGED: " + repr(exc)[:120]
    return {"status": status, "dev_max": dev, "steps": taken, "dt": dt, "t_end": t_end, "fields_finite":
            bool(np.isfinite(u).all() and np.isfinite(v).all())}


def _dossier(inst, steps, dt, settings, status, finite, unconv):
    from prototypes import dossier as DS
    from prototypes.time_alignment import time_dict
    return DS.make(time_dict(steps, dt, 0.0, []), settings, DS.scheme_of(inst) if inst is not None else {},
                   {"unconverged": unconv, "status": status, "finite": finite, "warnings": 0})


def run_one(item, key, kw):
    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    with default_ka(), default_form("P1c"), capture() as cap, warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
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
            r = y010f(carry="KA")
        elif item == "Z3":
            from prototypes.mac_v3.ka import cv_masks, uniform_cells
            from prototypes.mac_v3.stage0ka import k011
            from prototypes.mac_v3.y0 import initial_fraction
            f = initial_fraction(32, "drop")
            mu, mv = cv_masks(uniform_cells(f, 1.0, 1.0, True, True), True, True)
            r = {"k011": k011(), "ratio1_interior_share": float((mu.sum() + mv.sum()) / (mu.size + mv.size))}
        elif item in ("E3", "C+", "C-"):
            r = free_stream_p(32, kw["ratio"], kw["shape"], kw["eps"])
        elif item == "E4i":
            r = S.y7_run(ratio=kw["ratio"], ic=kw["ic"])
        elif item == "E4ii":
            m = e4ii_steps(32, kw["dtn"], y5_period(kw["ratio"]))
            r = S.y5_run(n=32, ratio=kw["ratio"], n_steps=m)
        elif item == "E5":
            m = 148 * kw["n"] // 32
            r = S.y5_run(n=kw["n"], translate=kw["translate"], n_steps=m, extra_steps=(m // 4 + 2,))
        else:
            raise ValueError(item)
    unconv = sum(1 for w in ws if "convergence" in str(w.message) and "not reached" in str(w.message))
    inst = cap.built[-1] if cap.built else None
    r = dict(r, built=[type(b).__name__ for b in cap.built])
    if item in ("E3", "C+", "C-"):
        r["dossier"] = _dossier(inst, r["steps"], r["dt"], {"case": item, "N": 32, "ratio": kw["ratio"],
                                "shape": str(kw["shape"]), "eps": kw["eps"]}, r["status"], r["fields_finite"], unconv)
        r["t_target"] = r["t_end"]
    elif item == "E4i":
        st = str(r.get("status"))
        r["dossier"] = _dossier(inst, r.get("steps"), r.get("dt"), {"case": "Y7", "N": 64, "ratio": kw["ratio"],
                                "ic": kw["ic"]}, st, st == "DONE", int(r.get("unconverged") or 0) + unconv)
        r["t_target"] = r.get("steps_planned", 0) * (r.get("dt") or 0.0)
    elif item == "Z1":
        r["scheme"] = None if inst is None else __import__("prototypes.dossier", fromlist=["x"]).scheme_of(inst)
    return r


def _job(a):
    outdir, item, key, kw = a
    p = os.path.join(outdir, "%s_%s.json" % (item, key))
    if os.path.exists(p):
        return p
    t0 = time.time()
    try:
        r = run_one(item, key, kw)
    except Exception as exc:                                  # noqa: BLE001 -- recorded
        r = {"status": "CRASHED", "blew": repr(exc)[:300]}
    r = dict(r, item=item, key=key, kwargs={k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
             wall_seconds=time.time() - t0)
    with open(p + ".tmp", "w") as fh:
        json.dump(r, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(p + ".tmp", p)
    print("run=%s_%s %s %.0fs" % (item, key, r.get("status"), time.time() - t0), flush=True)
    return p


def _load(outdir, item, key):
    p = os.path.join(outdir, "%s_%s.json" % (item, key))
    return json.load(open(p)) if os.path.exists(p) else None


# ---- the reading (note 167 6) ------------------------------------------------------------------------------------------
def stage0_z2_rows(path=os.path.join("docs", "figures", "mac_v3_stage0.json")):
    """The row count of stage 0's Y0-10f record (the same function y010f): 52."""
    return len(json.load(open(path))["rows"]["Y0-10abf"]["f"]["rows"])


def e5_shift_key(n):
    """The key of E5's phase-shifted sample (note 167 5): step m/4 + 2 with m = 148 N / 32 -> step39, step76, step150."""
    return "step%d" % (148 * n // 32 // 4 + 2)


PLAN_NOTE = os.path.join("docs", "notes", "167_v5a_p1c_formal_table.md")


def load_plan(path=PLAN_NOTE):
    """The pre-run plan's values per run (note 167 8, the JSON block after <!-- plan:v5a-p1c -->), read by machine."""
    s = open(path, encoding="utf-8").read()
    i = s.index("<!-- plan:v5a-p1c -->")
    a = s.index("```json", i) + len("```json")
    b = s.index("```", a)
    return json.loads(s[a:b])["runs"]


def expect_of(name, plan):
    return None if plan is None or name not in plan else plan[name]


def gate_one(r, name=None, plan=None, t_end=None, t_measure=()):
    """One run through the dossier gate with its plan's values (expect). No plan entry -> 確かめられない."""
    from prototypes import dossier as DS
    d = r.get("dossier")
    ex = expect_of(name, plan) if name is not None else {}
    if ex is None:
        return {"status": "確かめられない", "reasons": ["計画の表にこの本が無い：%s" % name]}
    return DS.check_dossier([d], {"t_end": r.get("t_target") if t_end is None else t_end, "t_measure": list(t_measure)},
                            {"free": [], "required": REQ, "expect": ex})


def done(r):
    return r is not None and r.get("status") == "DONE"


def read(outdir):
    from prototypes import dossier as DS
    R = {(i, k): _load(outdir, i, k) for i, k, _ in jobs()}
    try:
        PL = load_plan()
    except (OSError, ValueError, KeyError):
        PL = None                                                # no plan: every planned row reads 確かめられない
    out = {"missing": ["%s_%s" % k for k, v in R.items() if v is None]}
    W = {}
    # Z1
    z1 = [R[("Z1", "n%d" % n)] for n in (32, 64)]
    sch_ok = all(r and r.get("scheme") and r["scheme"].get("form") == "P1c" and r["scheme"].get("carry") == "KA"
                 for r in z1)
    if any(r is None for r in z1) or not sch_ok:
        W["Z1"] = "確かめられない（行の欠け・方式の印）"
    else:
        W["Z1"] = "退化する" if all(r["max_relative_difference"] <= 1e-6 for r in z1) else "退化しない"
    # Z2
    z2 = R[("Z2", "y010f")]
    if z2 is None or "rows" not in z2:
        W["Z2"] = "確かめられない（行の欠け）"
    elif len(z2["rows"]) != stage0_z2_rows():                   # note 167 6 (E's minor 1 on #527)
        W["Z2"] = "確かめられない（行数 %d、段 0 の記録 %d）" % (len(z2["rows"]), stage0_z2_rows())
    else:
        bad = [i for i, row in enumerate(z2["rows"]) if not row.get("ok")]
        W["Z2"] = "予測の段の率は、輸送の作用素と同じ" if not bad else "同じでない（行 %s）" % bad
    # Z3
    z3 = R[("Z3", "k011_share")]
    if z3 is None:
        W["Z3"] = "確かめられない（本が欠けている）"
    else:
        wr = z3["k011"].get("worst_rel") if isinstance(z3.get("k011"), dict) else None
        sh = z3.get("ratio1_interior_share")
        W["Z3"] = ("1 ステップが別の式と一致" if (wr is not None and wr <= 1e-12 and sh == 1.0)
                   else "一致しない（worst_rel %r、割合 %r）" % (wr, sh))
    # the controls and E3
    cp, cm = R[("C+", "drop_r1")], R[("C-", "drop_r1000_eps")]
    ctl = {"C+": done(cp) and gate_one(cp, "C+_drop_r1", PL)["status"] == "OK" and cp["dev_max"] <= 10 * EPS,
           "C-": done(cm) and gate_one(cm, "C-_drop_r1000_eps", PL)["status"] == "OK" and cm["dev_max"] >= 1e-7
           and cm["dev_max"] > 10 * 1e3 * EPS}
    out["controls"] = {"C+": {"dev_max": cp and cp.get("dev_max"), "ok": ctl["C+"]},
                       "C-": {"dev_max": cm and cm.get("dev_max"), "ok": ctl["C-"]}}
    E3 = {}
    for _, k, kw in [j for j in jobs() if j[0] == "E3"]:
        r = R[("E3", k)]
        if not done(r):
            E3[k] = "確かめられない（本が %s）" % (r or {}).get("status")
            continue
        g = gate_one(r, "E3_" + k, PL)
        if g["status"] != "OK":
            E3[k] = "%s（門）" % g["status"]
            continue
        if not all(ctl.values()):
            E3[k] = "読めない：対照"
            continue
        E3[k] = "自由流を保つ" if r["dev_max"] <= 10 * kw["ratio"] * EPS else "保たない"
    W["E3"] = E3
    # E4 (i)
    E4 = {}
    for _, k, kw in [j for j in jobs() if j[0] == "E4i"]:
        r = R[("E4i", k)]
        if not done(r):
            E4[k] = "確かめられない（本が %s）" % (r or {}).get("status")
            continue
        g = gate_one(r, "E4i_" + k, PL)
        if g["status"] != "OK":
            E4[k] = "%s（門）" % g["status"]
            continue
        pre = (r.get("margin_min") is not None and r["margin_min"] >= 0) and (r.get("W_min") is not None and r["W_min"] >= 0)
        if not pre:
            E4[k] = "確かめられない（前提）"
        else:
            E4[k] = "過渡の増幅は無い" if r["r_max"] <= 1 + 1e-6 else "増幅がある（D に戻す）"
    W["E4i"] = E4
    # E4 (ii)
    m = 0
    det = {}
    for _, k, kw in [j for j in jobs() if j[0] == "E4ii"]:
        r = R[("E4ii", k)]
        d = (r or {}).get("dossier")
        trr = (r or {}).get("time_record") or {}                 # the run's own declared target (its period)
        Tt = y5_period(kw["ratio"])                              # #422 F: the period and dtN as the fixed table says
        # the period here; dtN (hence the steps) is the plan's expect (note 167 8) in the gate below
        table_ok = trr.get("t_end_target") is not None and abs(trr["t_end_target"] - Tt) <= 1e-12 * Tt
        g = (gate_one(r, "E4ii_" + k, PL, trr.get("t_end_target"), trr.get("t_measure_target", []))
             if d else {"status": "確かめられない"})
        det[k] = {"status": (r or {}).get("status"), "gate": g["status"], "table": table_ok,
                  "dtN": (trr.get("dt") or 0) * 32}
        m += int(done(r) and g["status"] == "OK" and table_ok)
    W["E4ii"] = "8 組中 %d 組が終わりまで流れる" % m
    out["E4ii_detail"] = det
    # E5
    E5 = {}
    plan = {"free": ["N", "dt", "steps"], "relations": [DS.product("dt", "N"), DS.product("dt", "steps", T_Y5)],
            "required": dict(REQ, **{"scheme.integrator": "S1V3"})}
    for t in (True, False):
        name = "moving" if t else "still"
        rs = [R[("E5", "%s_n%d" % (name, n))] for n in (32, 64, 128)]
        if not all(done(r) for r in rs):
            E5[name] = {"word": "確かめられない（本が %s）" % [(r or {}).get("status") for r in rs]}
            continue
        tr = rs[0]["time_record"]
        Tg = tr.get("t_end_target")                              # the group's own period (still / moving differ)
        Tt = y5_period(None, t)                                  # #422 F: the table's period and m = 148 N / 32
        if Tg is None or abs(Tg - Tt) > 1e-12 * Tt:              # the steps 148 N / 32: the plan's expect below
            E5[name] = {"word": "INVALID（表の値と合わない）"}
            continue
        if any(r["time_record"].get("t_end_target") != Tg for r in rs):
            E5[name] = {"word": "確かめられない（目標の時刻が本で違う）"}
            continue
        per = [gate_one(r, "E5_%s_n%d" % (name, n), PL, Tg, tr.get("t_measure_target", [])) for r, n in zip(rs, (32, 64, 128))]
        if any(x["status"] != "OK" for x in per):                 # the pre-run plan, run by run (その 47 の 3)
            E5[name] = {"word": "%s（計画）" % ("INVALID" if any(x["status"] == "INVALID" for x in per) else "確かめられない"),
                        "per_run": [x["reasons"] for x in per]}
            continue
        plan_g = dict(plan, relations=[DS.product("dt", "N"), DS.product("dt", "steps", Tg)])
        g = DS.check_dossier([r["dossier"] for r in rs], {"t_end": Tg, "t_measure": tr.get("t_measure_target", [])}, plan_g)
        if g["status"] != "OK":
            E5[name] = {"word": "%s（門）" % g["status"], "gate": g}
            continue
        times = ["t0.25", "t0.5", "t1"]
        vals = {}
        for tk in times:
            vals[tk] = [r["samples"][tk]["tangential_L2_all"] for r in rs]
        shifted = [r["samples"].get(e5_shift_key(n), {}).get("tangential_L2_all") for r, n in zip(rs, (32, 64, 128))]
        vals["shifted"] = shifted
        bad = [tk for tk, v in vals.items() if None in v or not (v[0] > v[1] > v[2])]
        E5[name] = {"word": "格子で減る" if not bad else "減らない（%s）" % "・".join(bad), "values": vals}
    W["E5"] = E5
    W["Z4・E1"] = "G2 待ち"
    out["words"] = W
    return out


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    order = {"E5": 0, "E4i": 1, "E4ii": 2, "Z2": 3}
    js = sorted([(outdir, i, k, kw) for i, k, kw in jobs()], key=lambda a: (order.get(a[1], 9), -a[3].get("n", 0)))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
        list(ex.map(_job, js))
    res = read(outdir)
    json.dump(res, open(out, "w"), ensure_ascii=False, default=str)
    print("stage=done", json.dumps(res["words"], ensure_ascii=False, default=str)[:1500], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
