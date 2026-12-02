"""#180 V-5b (G2; F fixed note 164 on #472): the FIXED runner for the viscosity-uniform configurations. The form P1b
(prototypes/mac_v3/p1b.py, design/180_r2_transport_time_form.md) against K-A. THIS COMMIT is the fixing commit, pushed
before the run. Scope (F: "粘度一様の配置だけ"): Z5-1..3, T1, T2 and their floor runs; T3 (viscosity ratio 55) and T4 (Y5's
shape, which has the viscosity ratio 55) wait for D's identification of the mechanism (#180).

Runs: T1 Y0-11 (prototypes.mac_v3.y0.y011_run), paths (i) nu = 0.01, (ii) nu = 0, N = 64, 128, dt = T/64 / 2^k (k = 0..3),
      forms P1b, KA: 32; floors: k = 3 with tol 1e-13: 8.
      T2 Y5 (stage1.y5_run, moving, density ratio 1e3, uniform_mu), N = 32, 64, dt = (0.125/32) / 2^k: 16; floors: k = 3
      with tol 1e-11: 4.  Z5-1: one Y0-11 step (N = 32, dt = T/64) P1b vs V1, paths (i), (ii); Z5-2: v5.free_stream
      (drop, N = 32) with P1b, ratios 1e3, 1e6; Z5-3: Y5 moving N = 32, uniform_mu, P1b: the momentum.
      Time-tap: timetap.run_all()["pass"] (TT-1..3 and P1b's TT-2 / TT-3).
Words (note 164 section 3, third draft; the type words of design/checks/319_dt_coefficient.classify, max norm):
  per region: (0), (a) -> "無い"; (b), (c) -> "残る"; NOISE on both grids -> "床より小さい"; otherwise "定まらない".
  T1 (per path, form; all faces): 無い -> "Δt 型が無い（単相）"; 残る -> "Δt 型が残る"; 床より小さい -> "時間の誤差が床より小さい
      （型は言わない）"; 定まらない -> the classify word.
  T2 (per form; regions band = faces within 1/16 of a mixed cell's centre of the finest run's final f; heavy / light
      interior = the rest by the mean fraction of the two cells > 0.5 / <= 0.5; a region with < 10 faces on the coarse grid
      -> "確かめられない（領域が小さい）"): all 3 無い -> "粘度一様の二相で、Δt 型が無い"; any 残る -> "Δt 型が残る（<regions>）";
      otherwise, with 床より小さい and no 定まらない -> "判定できた領域は (0)・(a)、残りは時間の誤差が床より小さい（<regions>）";
      any 定まらない -> "確かめられない（領域）".
  Z5-1 max |P1b - V1| <= 1e-11 -> "単相で V1 と一致"; Z5-2 dev_max <= 10 r eps -> "自由流を保つ"; Z5-3 momentum <= 1e-9
      -> "保存する". A run not DONE -> "確かめられない（本が <status>）".
Predictions (D's 7.3, copied): T1 P1b (0) or (a) (medium-strong), KA (b); T2 P1b all 3 regions (a) (weak-medium).
  A's note before the run (stage 0, recorded on #472): in path (ii) (no viscosity, no force, single phase) u~_b is the
  projection of the divergence-free u^n, so P1b equals KA bitwise; T1 (ii) cannot separate the forms.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np

T = 0.25
DC = None


def _dc():
    global DC
    if DC is None:
        spec = importlib.util.spec_from_file_location("dc", os.path.join("design", "checks", "319_dt_coefficient.py"))
        DC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(DC)
    return DC


def runs():
    out = [("T1", form, path, n, k, 1e-12) for form in ("P1b", "KA") for path in ("i", "ii") for n in (64, 128)
           for k in range(4)]
    out += [("T1", form, path, n, 3, 1e-13) for form in ("P1b", "KA") for path in ("i", "ii") for n in (64, 128)]
    out += [("T2", form, "-", n, k, 1e-10) for form in ("P1b", "KA") for n in (32, 64) for k in range(4)]
    out += [("T2", form, "-", n, 3, 1e-11) for form in ("P1b", "KA") for n in (32, 64)]
    return out


def _name(r):
    return "%s_%s_%s_n%d_k%d_tol%g" % r


def _do(a):
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    outdir, r = a
    p = os.path.join(outdir, _name(r))
    if os.path.exists(p + ".npz"):
        return p
    row, form, path, n, k, tol = r
    import time
    t0 = time.time()
    with default_ka(), default_form("P1b" if form == "P1b" else "plain"):
        if row == "T1":
            from prototypes.mac_v3.y0 import y011_run
            u, v = y011_run(T / 64 / 2 ** k, n=n, nu=0.01 if path == "i" else 0.0, T=T, path=path, tol=tol)
            f, status = np.ones((n, n)), "DONE"
        else:
            from prototypes.mac_v3.stage1 import y5_run
            rec = y5_run(n=n, translate=True, dtn=0.125 / 32 / 2 ** k * n, tol=tol, uniform_mu=True, keep_fields=True)
            status = rec["status"]
            f, u, v = rec["fields"] if "fields" in rec else (np.zeros((n, n)),) * 3
    np.savez(p + ".tmp.npz", f=f, u=u, v=v, status=status, seconds=time.time() - t0)
    os.replace(p + ".tmp.npz", p + ".npz")
    print("run=%s %s %.0fs" % (_name(r), status, time.time() - t0), flush=True)
    return p


def stage0():
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3 import timetap
    out = {}
    for path, nu in (("i", 0.01), ("ii", 0.0)):
        with default_ka():
            from prototypes.mac_v3.y0 import y011_run
            with default_form("P1b"):
                a = y011_run(T / 64, n=32, nu=nu, T=T / 64, path=path)
            with default_form("V1"):
                b = y011_run(T / 64, n=32, nu=nu, T=T / 64, path=path)
        d = float(max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()))
        out["Z5-1_" + path] = {"diff": d, "word": "単相で V1 と一致" if d <= 1e-11 else "一致しない"}
    from prototypes.mac_v3.v5 import free_stream
    for r in (1e3, 1e6):
        with default_ka(), default_form("P1b"):
            fs = free_stream(n=32, ratio=r, shape="drop")
        line = 10 * r * 2.220446049250313e-16
        out["Z5-2_r%g" % r] = {"dev_max": fs["dev_max"], "status": fs["status"], "line": line,
                               "word": ("確かめられない（本が %s）" % fs["status"]) if fs["status"] != "DONE" else
                               "自由流を保つ" if fs["dev_max"] <= line else "保たない"}
    from prototypes.mac_v3.stage1 import y5_run
    with default_ka(), default_form("P1b"):
        y = y5_run(n=32, translate=True, uniform_mu=True)
    out["Z5-3"] = {"momentum": y["momentum"], "status": y["status"],
                   "word": ("確かめられない（本が %s）" % y["status"]) if y["status"] != "DONE" else
                   "保存する" if y["momentum"] <= 1e-9 else "保存しない"}
    tt = timetap.run_all()
    out["timetap_pass"] = bool(tt["pass"])
    return out


def _regword(c):
    w = c["word"]
    if w.startswith("(0)") or w.startswith("(a)"):
        return "無い"
    if w.startswith("(b)") or w.startswith("(c)"):
        return "残る"
    if c.get("coarse") == "NOISE" and c.get("fine") == "NOISE":
        return "床より小さい"
    return "定まらない"


def _regions(n, f):
    h = 1.0 / n
    mixed = (f > 1e-9) & (f < 1 - 1e-9)
    ci, cj = np.nonzero(mixed)
    cx, cy = (ci + 0.5) * h, (cj + 0.5) * h

    def near(x, y):
        if ci.size == 0:
            return np.zeros(x.shape, bool)
        dx = np.abs(x[..., None] - cx)
        dy = np.abs(y[..., None] - cy)
        dx, dy = np.minimum(dx, 1 - dx), np.minimum(dy, 1 - dy)
        return (np.sqrt(dx ** 2 + dy ** 2) <= 1.0 / 16 + 1e-12).any(-1)
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ux, uy = I * h, (J + 0.5) * h                                   # u faces (x = i h)
    vx, vy = (I + 0.5) * h, J * h                                   # v faces (y = j h)
    fu = 0.5 * (f + np.roll(f, 1, 0))
    fv = 0.5 * (f + np.roll(f, 1, 1))
    bu, bv = near(ux, uy), near(vx, vy)
    band = np.concatenate([bu.ravel(), bv.ravel()])
    heavy = np.concatenate([(fu > 0.5).ravel(), (fv > 0.5).ravel()])
    return {"帯": band, "重い相の内部": ~band & heavy, "軽い相の内部": ~band & ~heavy}


def read(outdir):
    dc = _dc()
    L = {}
    for r in runs():
        p = os.path.join(outdir, _name(r) + ".npz")
        if os.path.exists(p):
            z = np.load(p)
            L[r] = {"f": z["f"], "q": np.concatenate([z["u"].ravel(), z["v"].ravel()]), "status": str(z["status"])}
    res = {"missing": [_name(r) for r in runs() if r not in L]}

    def series(row, form, path, n):
        return [L.get((row, form, path, n, k, 1e-12 if row == "T1" else 1e-10)) for k in range(4)]

    def floor_of(row, form, path, n):
        return L.get((row, form, path, n, 3, 1e-13 if row == "T1" else 1e-11))
    for form in ("P1b", "KA"):
        for path in ("i", "ii"):
            S = {n: series("T1", form, path, n) for n in (64, 128)}
            F = {n: floor_of("T1", form, path, n) for n in (64, 128)}
            if any(x is None for n in S for x in S[n]) or any(F[n] is None for n in F):
                res["T1_%s_%s" % (form, path)] = {"word": "確かめられない（本が欠けている）"}
                continue
            fl = [dc.noise_floor(S[n][3]["q"], F[n]["q"]) for n in (64, 128)]
            c = dc.classify([x["q"] for x in S[64]], [x["q"] for x in S[128]], T / 64, floors=fl, kind="max")
            rw = _regword(c)
            word = {"無い": "Δt 型が無い（単相）", "残る": "Δt 型が残る", "床より小さい": "時間の誤差が床より小さい（型は言わない）"}.get(rw, c["word"])
            res["T1_%s_%s" % (form, path)] = {"classify": c["word"], "s": c.get("s"), "a": c["info"][1].get("a"),
                                              "floors": fl, "word": word}
        S = {n: series("T2", form, "-", n) for n in (32, 64)}
        F = {n: floor_of("T2", form, "-", n) for n in (32, 64)}
        if any(x is None for n in S for x in S[n]) or any(F[n] is None for n in F):
            res["T2_%s" % form] = {"word": "確かめられない（本が欠けている）"}
            continue
        bad = [x["status"] for n in S for x in S[n] + [F[n]] if x["status"] != "DONE"]
        if bad:
            res["T2_%s" % form] = {"word": "確かめられない（本が %s）" % bad[0]}
            continue
        R = {n: _regions(n, S[n][3]["f"]) for n in (32, 64)}
        regs, small = {}, []
        for reg in ("重い相の内部", "軽い相の内部", "帯"):
            cnt = int(R[32][reg].sum())
            if cnt < 10:
                small.append(reg)
                continue
            cf = [[x["q"][R[n][reg]] for x in S[n]] for n in (32, 64)]
            fl = [dc.noise_floor(cf[i][3], F[n]["q"][R[n][reg]]) for i, n in enumerate((32, 64))]
            c = dc.classify(cf[0], cf[1], 0.125 / 32, floors=fl, kind="max")
            regs[reg] = {"classify": c["word"], "s": c.get("s"), "a": c["info"][1].get("a"), "faces_coarse": cnt,
                         "rw": _regword(c)}
        rws = {k: v["rw"] for k, v in regs.items()}
        if small:
            word = "確かめられない（領域が小さい：%s）" % "・".join(small)
        elif all(v == "無い" for v in rws.values()):
            word = "粘度一様の二相で、Δt 型が無い"
        elif any(v == "残る" for v in rws.values()):
            word = "Δt 型が残る（%s）" % "・".join(k for k, v in rws.items() if v == "残る")
        elif any(v == "定まらない" for v in rws.values()):
            word = "確かめられない（領域）"
        else:
            word = "判定できた領域は (0)・(a)、残りは時間の誤差が床より小さい（%s）" % "・".join(
                k for k, v in rws.items() if v == "床より小さい")
        res["T2_%s" % form] = {"regions": regs, "word": word}
    return res


def main(argv):
    from concurrent.futures import ProcessPoolExecutor
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    sp = os.path.join(outdir, "stage0.json")
    if not os.path.exists(sp):
        json.dump(stage0(), open(sp, "w"), ensure_ascii=False, default=float)
        print("stage=stage0", flush=True)
    jobs = sorted([(outdir, r) for r in runs()], key=lambda a: -(a[1][3] ** 2) * 2 ** a[1][4])
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "8"))) as ex:
        list(ex.map(_do, jobs))
    res = read(outdir)
    res["stage0"] = json.load(open(sp))
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float)
    print("stage=done", json.dumps({k: v.get("word") for k, v in res.items() if isinstance(v, dict) and "word" in v},
                                   ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
