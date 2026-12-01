"""#319 / #420, design/319 section 19: what is the main source of the time error at density ratio 1000?

Runs (19.1-19.3; one run = one set, one grid N, one dt_k = dt0 / 2^k, k = 0..3, or the floor run = k = 3 with the
solver tolerance / 10):
  R1  the Y0-11 flow (Taylor-Green carried by U = (0.5, 0.3), density 1, nu = 0.01), the current prototype, path (i)
      (prototypes.mac_v3.y0.y011_run)
  R2  the same flow on the V-1 single-phase prototype (prototypes.mac_v1.mac.Integrator, S1 = "sdirk2")
  S0  the Y5 shape (cases.r0_shear.Shear, n = (1, 2), no translation, viscosity ratio 55), density ratio 1000, path (i)
      with A_T (prototypes.mac_v3.s1v3.S1V3); the start: the exact face averages of Shear at t = 0
  S1  S0 with advect=False (the predictor's rate 0, no transport)
  S2  S0 with density ratio 1. The start is Shear's exact solution OF THAT configuration (rho = (1, 1): the same
      shape, its own modes), so that each set starts from a smooth solution of its own problem (A's choice, written
      before the runs; 19.1's limit: changing a set changes the solution itself)
  S3  density ratio 10 (later, by F's instruction); S4  translation U = (1, 0.37) (later)
T = 0.125, dt0 = 0.125 / 64 (64, 128, 256, 512 steps), N = 32 and 64, tolerance 1e-12 (floor 1e-13).

Reading: design/checks/319_dt_coefficient.py (the reference implementation) is CALLED, not re-written, so the words
are the reference's on the same inputs (R-0: its self-test). The fields of a region: the u and v faces of the region
in one array (19.1); the weights are uniform (a uniform grid: the same as the area weights, D11).
Regions of the two-phase sets, on the face positions, from the analytic interface at T (it does not move without
translation): band |sd| <= 2.5/32 (physical), interior_heavy / interior_light outside it by the phase; all faces;
and as a record the faces touching a t = 0 mixed cell (0 < f < 1) and the others.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

T19 = 0.125
DT0 = T19 / 64
GRIDS = (32, 64)
TOL, TOL_FLOOR = 1e-12, 1e-13
BAND = 2.5 / 32
BIN = 2.0 / 32
NVEC = (1, 2)
RATIOS = {"S0": 1000.0, "S1": 1000.0, "S2": 1.0, "S3": 10.0, "S4": 1000.0}
SETS = ("R1", "R2", "S0", "S1", "S2", "S3", "S4")


def reference():
    """The reference implementation (design/checks/319_dt_coefficient.py) as a module."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "..", "design", "checks", "319_dt_coefficient.py")
    spec = importlib.util.spec_from_file_location("dt_coefficient_319", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shear(name):
    from cases.r0_shear import MU, Shear
    U = (1.0, 0.37) if name == "S4" else (0.0, 0.0)
    return Shear(n=NVEC, U=U, rho=(1.0, 1.0 / RATIOS[name]), mu=MU)


def run_one(name, n, k, floor=False):
    """One run; returns (record, u, v). k: the dt index; floor: the tolerance / 10 (k must be 3)."""
    dt = DT0 / 2 ** k
    steps = int(round(T19 / dt))
    tol = TOL_FLOOR if floor else TOL
    status, blew = "DONE", None
    t0 = time.time()
    if name == "R1":
        from prototypes.mac_v3.y0 import y011_run
        u, v = y011_run(dt, n=n, nu=0.01, T=T19, U=(0.5, 0.3), path="i", tol=tol)
    elif name == "R2":
        from prototypes.mac_v1.mac import Grid, Integrator
        from prototypes.mac_v3.y0 import _tg
        g = Grid(n, True)
        zero = np.zeros((n, n))
        I = Integrator(g, 0.01, lambda t: (zero, zero), scheme="sdirk2", tol=tol)
        u, v = _tg(n, 0.0, 0.01, (0.5, 0.3))
        for s_ in range(steps):
            u, v = I.step(u, v, s_ * dt, dt)
    else:
        from cases.r0_shear import MU
        from prototypes.mac_v3.s1v3 import S1V3
        from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
        from prototypes.mac_v3.y5 import exact
        ex = shear(name)
        g = TwoPhaseGridV3(n, "periodic", rho=ex.rho, mu=MU, shear="area")
        I = S1V3(g, tol=tol, uref=1.0, advect=(name != "S1"))
        f = np.asarray(ex.fraction_cells(n, 0.0), float)
        u, v = exact(ex, n, 0.0)
        try:
            for s_ in range(steps):
                f, u, v = I.step(f, u, v, s_ * dt, dt)
                if not (np.isfinite(u).all() and np.isfinite(v).all()):
                    status, blew = "NONFINITE", "non-finite at step %d" % (s_ + 1)
                    break
        except RuntimeError as exc:
            status, blew = "UNCONVERGED", repr(exc)[:150]
    rec = {"set": name, "n": n, "k": k, "floor": floor, "dt": dt, "steps": steps, "tol": tol, "status": status,
           "blew": blew, "seconds": time.time() - t0}
    return rec, np.asarray(u, float), np.asarray(v, float)


def file_name(outdir, name, n, k, floor=False):
    return os.path.join(outdir, "%s_n%d_k%d%s.npz" % (name, n, k, "_floor" if floor else ""))


def job(args):
    """One run written to its file (the unit of the pool and of a resumed sweep)."""
    outdir, name, n, k, floor = args
    path = file_name(outdir, name, n, k, floor)
    if os.path.exists(path):
        return path
    rec, u, v = run_one(name, n, k, floor)
    tmp = path + ".tmp.npz"
    np.savez(tmp, u=u, v=v, rec=json.dumps(rec))
    os.replace(tmp, path)
    print("run=%s n=%d k=%d floor=%s status=%s %.0fs" % (name, n, k, floor, rec["status"], rec["seconds"]), flush=True)
    return path


def jobs(names, outdir):
    out = []
    for name in names:
        for n in GRIDS:
            out += [(outdir, name, n, k, False) for k in range(4)] + [(outdir, name, n, 3, True)]
    # the long ones first
    return sorted(out, key=lambda a: -(a[2] ** 2) * 2 ** a[3] * (1.3 if a[4] else 1.0))


# --- regions ---------------------------------------------------------------------------------------------------------
def face_positions(n):
    h = 1.0 / n
    Xu, Yu = np.meshgrid(np.arange(n) * h, (np.arange(n) + 0.5) * h, indexing="ij")
    Xv, Yv = np.meshgrid((np.arange(n) + 0.5) * h, np.arange(n) * h, indexing="ij")
    return (Xu, Yu), (Xv, Yv)


def interface_distance(ex, n, t):
    """(distance, heavy) on the u and v faces, combined (u faces first): the physical distance to the analytic
    interfaces at t (z - alpha in {0, L_H} mod 1, moved by U t) and whether the face is in the heavy layer."""
    a, b = ex.n
    r = math.sqrt(ex.k2)
    out_d, out_h = [], []
    for X, Y in face_positions(n):
        s = np.mod(a * (X - ex.U[0] * t) + b * (Y - ex.U[1] * t) - ex.alpha, 1.0)
        d = np.minimum.reduce([np.abs(s), np.abs(1 - s), np.abs(s - ex.LH)]) / r
        out_d.append(d.ravel())
        out_h.append((s < ex.LH).ravel())
    return np.concatenate(out_d), np.concatenate(out_h)


def mixed_faces(ex, n):
    """The faces touching a cell mixed at t = 0 (0 < f < 1), u then v faces."""
    f = np.asarray(ex.fraction_cells(n, 0.0), float)
    m = (f > 1e-12) & (f < 1 - 1e-12)
    mu_ = m | np.roll(m, 1, 0)            # u face i sits between cells i - 1 and i
    mv = m | np.roll(m, 1, 1)
    return np.concatenate([mu_.ravel(), mv.ravel()])


def regions(name, n):
    size = 2 * n * n
    out = {"all": np.ones(size, bool)}
    if name.startswith("R"):
        return out, None
    ex = shear(name)
    d, heavy = interface_distance(ex, n, T19)
    band = d <= BAND + 1e-12
    out.update({"band": band, "interior_heavy": ~band & heavy, "interior_light": ~band & ~heavy})
    mix = mixed_faces(ex, n)
    out.update({"mixed_t0": mix, "not_mixed_t0": ~mix})
    return out, (d, heavy)


REGIONS_READ = ("band", "interior_heavy", "interior_light")


# --- reading ---------------------------------------------------------------------------------------------------------
def load(outdir, name):
    """{n: {"fields": [u_0..u_3] (combined), "tight": u_3 at tol/10, "recs": [...]}} or None for a missing run."""
    out = {}
    for n in GRIDS:
        fields, recs = [], []
        for k in range(4):
            p = file_name(outdir, name, n, k)
            if not os.path.exists(p):
                return None
            z = np.load(p)
            recs.append(json.loads(str(z["rec"])))
            fields.append(np.concatenate([z["u"].ravel(), z["v"].ravel()]))
        p = file_name(outdir, name, n, 3, True)
        if not os.path.exists(p):
            return None
        z = np.load(p)
        recs.append(json.loads(str(z["rec"])))
        out[n] = {"fields": fields, "tight": np.concatenate([z["u"].ravel(), z["v"].ravel()]), "recs": recs}
    return out


def spatial_error(name, data):
    """R1 / R2: the finest run against the exact solution (the Taylor-Green carried by U, decayed), per grid."""
    from prototypes.mac_v3.y0 import _tg
    out = {}
    for n in GRIDS:
        ue, ve = _tg(n, T19, 0.01, (0.5, 0.3))
        e = data[n]["fields"][3] - np.concatenate([ue.ravel(), ve.ravel()])
        out[n] = {"max": float(np.abs(e).max()), "L2": float(np.sqrt((e * e).mean()))}
    return out


def read_set(name, outdir, ref=None):
    """The words of one set: per region x norm, the type (classify), the grid words and their numbers, the floor and
    E_t (N = 64)."""
    ref = ref or reference()
    data = load(outdir, name)
    if data is None:
        return {"set": name, "status": "MISSING"}
    bad = [r for n in GRIDS for r in data[n]["recs"] if r["status"] != "DONE"]
    out = {"set": name, "status": "DONE" if not bad else "NOT DONE", "bad_runs": bad, "rows": {}}
    regs = {n: regions(name, n)[0] for n in GRIDS}
    for reg in regs[GRIDS[0]]:
        for kind in ("max", "L2"):
            cut = {n: [x[regs[n][reg]] for x in data[n]["fields"]] for n in GRIDS}
            tight = {n: data[n]["tight"][regs[n][reg]] for n in GRIDS}
            floors = tuple(ref.noise_floor(cut[n][3], tight[n], None, kind) for n in GRIDS)
            if bad:
                word = {"word": "定まらない（本が終わっていない）", "coarse": None, "fine": None, "info": (None, None)}
            else:
                word = ref.classify(cut[GRIDS[0]], cut[GRIDS[1]], DT0, floors=floors, kind=kind)
            et = ref.time_error(cut[GRIDS[1]], None, kind)
            out["rows"]["%s/%s" % (reg, kind)] = {
                "word": word["word"], "coarse": word["coarse"], "fine": word["fine"], "s": word.get("s"),
                "info": [_clean(i) for i in word["info"]], "floors": list(floors), "E_t": et,
                "E_t_coarse": ref.time_error(cut[GRIDS[0]], None, kind), "faces": [int(regs[n][reg].sum()) for n in GRIDS]}
    if name in ("R1", "R2"):
        out["spatial_error"] = spatial_error(name, data)
    else:
        out["band_spread"] = band_spread(name, data, out)
    return out


def _clean(info):
    if info is None:
        return None
    return {k: (float(v) if not isinstance(v, list) else [float(x) for x in v]) for k, v in info.items()}


def band_spread(name, data, out):
    """19.1: |a| (a = a^(1)) maxed over distance bins of width 2/32 outside the band, per phase, on the grids whose
    max-norm word of that phase's interior is LINEAR. Records the number of bins: with fewer than 3 the table is not
    applied."""
    res = {}
    for n in GRIDS:
        _, (d, heavy) = regions(name, n)
        f = data[n]["fields"]
        dd = [f[i] - f[i + 1] for i in range(3)]
        a1 = np.abs(4.0 * (4.0 * dd[2] - dd[1]) / DT0)
        for phase, sel in (("heavy", heavy), ("light", ~heavy)):
            word = out["rows"]["interior_%s/max" % phase]
            grid_word = word["coarse"] if n == GRIDS[0] else word["fine"]
            A = []
            j = 1
            while True:
                lo, hi = BAND + (j - 1) * BIN, BAND + j * BIN
                m = sel & (d > lo + 1e-12) & (d <= hi + 1e-12)
                if not m.any():
                    break
                A.append(float(a1[m].max()))
                j += 1
            if len(A) < 3:                    # D's decision on #420: the row is not applied, the width kept
                shape = "どちらとも言えない（この配置では、内部が薄く、列が作れない。区間が %d つ）" % len(A)
            elif grid_word != "LINEAR":
                shape = "当てない（その格子の内部の語が LINEAR でない：%s）" % grid_word
            else:
                mono = all(A[i] >= A[i + 1] for i in range(len(A) - 1))
                if A[0] >= 2 * A[2] and mono:
                    shape = "界面から離れるほど小さい（帯から広がった形と矛盾しない）"
                elif A[2] >= A[0] / 1.2 or int(np.argmax(A)) >= 1:
                    shape = "界面からの距離で減らない（内部に源がある形）"
                else:
                    shape = "どちらとも言えない"
            res["%s/n%d" % (phase, n)] = {"A": A, "grid_word": grid_word, "shape": shape}
    return res


def read_region(r0, rows_key="all/max"):
    return r0["rows"][rows_key]


def main_region(s0):
    """19.1: the region (band / heavy / light) with the largest E_t of S-0 (N = 64, max, all faces)."""
    return max(REGIONS_READ, key=lambda reg: s0["rows"]["%s/max" % reg]["E_t"])


def sizes(sets, ref=None):
    """Table B: the size words of S-1 and S-2 against S-0 in S-0's main region (max), and the records for every
    region and norm."""
    ref = ref or reference()
    s0 = sets.get("S0")
    if not s0 or s0.get("status") != "DONE":
        return {"reading": "絞れない", "why": "S-0 が欠けた・終わっていない"}
    reg = main_region(s0)
    out = {"main_region": reg, "records": {}}
    words = {}
    for key in ("%s/%s" % (r, k) for r in REGIONS_READ + ("all",) for k in ("max", "L2")):
        b = s0["rows"][key]
        rec = {}
        for name in ("S1", "S2", "S3", "S4"):
            x = sets.get(name)
            if not x or x.get("status") != "DONE":
                rec[name] = None
                continue
            r = x["rows"][key]
            w = ref.size_word(r["E_t"], r["floors"][1], b["E_t"], b["floors"][1])
            rec[name] = {"word": w, "E_t": r["E_t"], "E_t_base": b["E_t"],
                         "note": ref.size_note(r["E_t"], b["E_t"]) if b["E_t"] > 0 else None}
        out["records"][key] = rec
        if key == "%s/max" % reg:
            words = {k: (v["word"] if v else None) for k, v in rec.items()}
    out["words"] = words
    out["reading"] = ref.source_reading(words.get("S1"), words.get("S2"))
    if sets.get("S3"):
        out["scan"] = ref.scan_reading(words.get("S2"), words.get("S3"))
    if sets.get("S4") and sets["S4"].get("status") == "DONE":
        b, x = s0["rows"]["band/max"], sets["S4"]["rows"]["band/max"]
        out["move"] = ref.move_reading(x["E_t"], x["floors"][1], b["E_t"], b["floors"][1])
    return out


def controls(sets):
    """19.2: R-1 must be (b) (max and L2, all faces), R-2 (0)."""
    r1, r2 = sets.get("R1"), sets.get("R2")

    def word(x, kind):
        return x["rows"]["all/%s" % kind]["word"] if x and x.get("status") == "DONE" else None
    w = {"R1": [word(r1, "max"), word(r1, "L2")], "R2": [word(r2, "max"), word(r2, "L2")]}
    ok1 = all(isinstance(x, str) and x.startswith("(b)") for x in w["R1"])
    ok2 = all(isinstance(x, str) and x.startswith("(0)") for x in w["R2"])
    return {"words": w, "R1_ok": ok1, "R2_ok": ok2, "pass": ok1 and ok2}


# --- the tables of the report (written from the record, not by hand) ------------------------------------------------
def _g(x, fmt="%.3g"):
    return "—" if x is None else fmt % x


def report(res):
    """Markdown tables from the record of ``read``: the controls (19.2), table A (19.5; every region x norm), the
    numbers of each grid, table B with E_t and the ratio, the band spread and the t = 0 mixed-cell split."""
    sets, L = res["sets"], []
    rows_order = [r for r in ("all",) + REGIONS_READ + ("mixed_t0", "not_mixed_t0")]
    L.append("| 組 | 領域 / ノルム | 型 | 粗（N=32）の語 | 細（N=64）の語 | s | φ（粗・細） | a の 2 つの見積もりの差（粗・細） "
             "| ‖d₀‖・‖d₁‖・‖d₂‖（細） | 床（粗・細） | E_t（粗・細） | 面の数（粗・細） |")
    L.append("| --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- |")
    for name, x in sets.items():
        if x.get("status") == "MISSING":
            L.append("| %s | — | 欠け | | | | | | | | | |" % name)
            continue
        for reg in rows_order:
            for kind in ("max", "L2"):
                key = "%s/%s" % (reg, kind)
                if key not in x["rows"]:
                    continue
                r = x["rows"][key]
                ic, i_f = r["info"]
                ic, i_f = ic or {}, i_f or {}
                L.append("| %s | %s | %s | %s | %s | %s | %s・%s | %s・%s | %s | %s・%s | %s・%s | %d・%d |" % (
                    name, key, r["word"], r["coarse"], r["fine"], _g(r["s"]), _g(ic.get("phi")), _g(i_f.get("phi")),
                    _g(ic.get("a_mismatch")), _g(i_f.get("a_mismatch")),
                    "・".join(_g(v) for v in i_f.get("d", [])), _g(r["floors"][0]), _g(r["floors"][1]),
                    _g(r["E_t_coarse"]), _g(r["E_t"]), r["faces"][0], r["faces"][1]))
    out = {"table_A": "\n".join(L)}
    if "sizes" in res and "records" in res["sizes"]:
        sz = res["sizes"]
        B = ["| 領域 / ノルム | 組 | 大きさの語 | E_t（N=64） | 基準 S-0 の E_t | 比 |", "| --- | --- | --- | --- | --- | --- |"]
        for key, rec in sz["records"].items():
            for name, v in rec.items():
                if v is None:
                    continue
                mark = "（読み）" if key == "%s/max" % sz["main_region"] else ""
                B.append("| %s%s | %s | %s | %s | %s | %s |" % (key, mark, name, v["word"], _g(v["E_t"]),
                                                              _g(v["E_t_base"]), v["note"]))
        out["table_B"] = "\n".join(B)
    S = ["| 組 | 相 / 格子 | A_j | その格子の内部の語（最大） | 形の語 |", "| --- | --- | --- | --- | --- |"]
    for name, x in sets.items():
        for key, v in (x.get("band_spread") or {}).items():
            S.append("| %s | %s | %s | %s | %s |" % (name, key, "・".join(_g(a) for a in v["A"]), v["grid_word"], v["shape"]))
    out["band_spread"] = "\n".join(S)
    return out


def main(argv):
    """python -m prototypes.mac_v3.dt19 run OUTDIR SET[,SET..] [WORKERS] | read OUTDIR OUT.json SET[,SET..] | selftest"""
    if argv[0] == "selftest":
        return 0 if reference().self_test() else 1
    if argv[0] == "run":
        from concurrent.futures import ProcessPoolExecutor
        outdir, names = argv[1], argv[2].split(",")
        workers = int(argv[3]) if len(argv) > 3 else 4
        os.makedirs(outdir, exist_ok=True)
        todo = jobs(names, outdir)
        print("stage=start runs=%d workers=%d" % (len(todo), workers), flush=True)
        with ProcessPoolExecutor(workers) as ex:
            for _ in ex.map(job, todo):
                pass
        print("stage=done", flush=True)
        return 0
    if argv[0] == "read":
        outdir, out, names = argv[1], argv[2], argv[3].split(",")
        ref = reference()
        sets = {name: read_set(name, outdir, ref) for name in names}
        res = {"sets": sets, "controls": controls(sets)}
        if "S0" in sets:
            res["sizes"] = sizes(sets, ref)
        with open(out, "w") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        print(json.dumps(res["controls"], ensure_ascii=False))
        if "sizes" in res:
            print(json.dumps({k: v for k, v in res["sizes"].items() if k != "records"}, ensure_ascii=False))
        return 0
    if argv[0] == "report":
        with open(argv[1]) as fh:
            tabs = report(json.load(fh))
        for k, v in tabs.items():
            print("### %s\n\n%s\n" % (k, v))
        return 0
    raise SystemExit(main.__doc__)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
