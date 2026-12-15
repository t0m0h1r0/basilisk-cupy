"""#640 stage 2 runs (D's spec 3de720b; E's lines 7734206975 / 7734360084). The 2nd-order COMPARISON model (NOT CCD).
Usage (OMP_NUM_THREADS=1):
  python -m prototypes.transport1d.s2_run tools <out.json>    # the known-answer rows K-1, K-3, K-4, K-4b, K-5, K-7 (data)
  python -m prototypes.transport1d.s2_run body  <out.json>    # N = 32..1024 x r = 1, 10, 1000 x 3 phase pairs, t = 1
  python -m prototypes.transport1d.s2_run dtcheck <out.json>  # N = 128, 256 x r with c1, c2 / 1, 2, 4, 8 (time-error check)
  python -m prototypes.transport1d.s2_run k3ld <out.json>     # K-3 in longdouble and float64 (E 7735011720)
  a third argument "ld" runs body / dtcheck in longdouble (np.longdouble: x86 64-bit mantissa); a fourth, e.g. "1000",
  restricts body / dtcheck to those density ratios (to split the long longdouble body into jobs)
Measured only: the words are E's reading (#647)."""
import hashlib, json, math, os, sys, time

import numpy as np

from prototypes import time_alignment as TA
from prototypes.transport1d import s2

NS = (32, 64, 128, 256, 512, 1024)
RS = (1, 10, 1000)
PHASES = ((0.13, 0.41), (0.37, 0.62), (0.71, 0.28))
TIMES = (0.125, 0.5, 1.0)


def code_sha():
    here = os.path.dirname(os.path.abspath(__file__))
    return {f: hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest() for f in ("s2.py", "s2_run.py")}


def op_sizes(m, t):
    # (the dense eigenvalues / norms in float64 also for a longdouble model)
    """spectral radius of K^-1 R (in h/U units), ||K_l^-1/2 (Kdot + R) K_l^-1/2||_2, sigma_hat, the heavy cut widths."""
    Kd, A, R, Kl, *_ = (np.asarray(z, dtype=np.float64) if isinstance(z, np.ndarray) else z for z in m.dense_ops(t))
    ev = np.linalg.eigvals(np.linalg.solve(Kd, R))
    D = 1.0 / np.sqrt(Kl)
    nrm = np.linalg.norm(D[:, None] * A * D[None, :], 2)
    return {"t": t, "spec_radius_h": float(np.abs(ev).max() * m.h), "norm_lumped_h": float(nrm * m.h),
            "sigma_hat_h": float(m.sigma_hat(t) * m.h), "theta_heavy": m.theta_heavy(t) if m.iface else None}


def one_run(N, r, ph, variant="body", const=False, c1=0.05, c2=1.0, times=TIMES, ops=False, keep_w=False, dtype=np.float64):
    m = s2.Model(N, r, ph[0], ph[1], variant=variant, const=const, c1=c1, c2=c2, dtype=dtype)
    rec = {"N": N, "r": r, "phase": ph, "variant": variant, "const": const, "c1": c1, "c2": c2, "measure": [], "cross": None,
           "dtype": np.dtype(dtype).name}
    s0 = m.snapshot(0.0)
    inv0 = {k: s0[k] for k in ("mass", "momentum", "energy")}
    rec["t0"] = {"err_Linf": float(np.abs(s0["e"]).max()), **inv0}
    if m.iface:
        X1, W = s2.geometry(N, ph[0], ph[1], variant, dtype)
        f1 = float((X1 * N) % 1); f2 = float(((X1 + W) * N) % 1)
        rec["frac"] = [f1, f2]
    cross = {"n": 0, "mom_jump_max": 0.0, "en_jump_max": 0.0, "err_jump_max": 0.0, "err_max": 0.0, "first": None}

    def onm(mm, t):
        s = mm.snapshot(t)
        rec["measure"].append({"t": t, "norms": mm.norms(s), "max_w_minus_1": float(np.abs(s["w"] - 1).max()) if const else None,
                               "d_mass": (s["mass"] - inv0["mass"]) / abs(inv0["mass"]),
                               "d_mom": (s["momentum"] - inv0["momentum"]) / abs(inv0["momentum"]),
                               "d_en": (s["energy"] - inv0["energy"]) / abs(inv0["energy"])})

    def onc(mm, t, k, b, a):
        cross["n"] += 1
        eb, ea = float(np.abs(b["e"]).max()), float(np.abs(a["e"]).max())
        cross["mom_jump_max"] = max(cross["mom_jump_max"], abs(a["momentum"] - b["momentum"]) / abs(inv0["momentum"]))
        cross["en_jump_max"] = max(cross["en_jump_max"], abs(a["energy"] - b["energy"]) / abs(inv0["energy"]))
        cross["err_jump_max"] = max(cross["err_jump_max"], abs(ea - eb))
        cross["err_max"] = max(cross["err_max"], eb, ea)
        if cross["first"] is None:
            cross["first"] = {"t": t, "k": k, "err_before": eb, "err_after": ea}
            if ops:
                cross["first"]["ops_before"] = op_sizes(mm, t)          # the order before the swap is gone: sizes at t
    t_start = time.time()
    st = m.run(max(times), list(times), on_measure=onm, on_cross=onc)
    rec["stats"] = st
    rec["seconds"] = time.time() - t_start
    # the time gate (#647): the actual step list and the measure step numbers against the target times
    ta = TA.check_time_alignment([TA.time_dict(st["steps"], None, 0.0, m.msteps, dts=m.dts)],
                                 {"t_end": float(max(times)), "t_measure": [float(x) for x in times]})
    rec["time_alignment"] = ta["status"]
    rec["time_mismatch"] = ta["max_mismatch"]
    if keep_w:
        rec["w_end"] = m.snapshot(m.t)["w"].astype(np.float64)
    if m.iface:
        rec["cross"] = cross
    if ops and m.iface:
        # around the first crossing: just before / just after (a small offset), and at a generic time
        tc = cross["first"]["t"] if cross["first"] else None
        if tc is not None:
            m2 = s2.Model(N, r, ph[0], ph[1], variant=variant, const=const, c1=c1, c2=c2, dtype=dtype)
            rec["ops"] = {"before": op_sizes(m2, tc - 1e-9 * m2.h)}
            m2.run(tc, [tc])
            rec["ops"]["after"] = op_sizes(m2, tc + 1e-9 * m2.h)
            rec["ops"]["mid"] = op_sizes(m2, tc + 0.5 * m2.h)
    return rec


def tools(out):
    res = {"code_sha256": code_sha(), "rows": {}}
    # K-1: the uniform ring without interface points: order 4 and the phase-error coefficient 1/180
    k1 = []
    for N in (32, 64, 128, 256):
        r = one_run(N, 1, (0.0, 0.0), variant="K1", times=(1.0,))
        e = r["measure"][-1]["norms"]["all"]["Linf"]
        # the leading-term prediction: u_num = 1 + 1/2 sin(2 pi (x - t) + d1) + 1/4 cos(4 pi (x - t) + d2),
        # d = k t (kh)^4 / 180 (the lag of the mode k)
        h = 1.0 / N; x = np.arange(N) * h; t = 1.0
        d1 = 2 * np.pi * t * (2 * np.pi * h) ** 4 / 180; d2 = 4 * np.pi * t * (4 * np.pi * h) ** 4 / 180
        pred = np.abs(0.5 * (np.sin(2 * np.pi * (x - t) + d1) - np.sin(2 * np.pi * (x - t)))
                      + 0.25 * (np.cos(4 * np.pi * (x - t) + d2) - np.cos(4 * np.pi * (x - t)))).max()
        k1.append({"N": N, "Linf": e, "pred_1_180": float(pred), "ratio": e / pred, "d_en": r["measure"][-1]["d_en"]})
    res["rows"]["K1"] = k1
    # K-3 constant field, K-5 initial error: all r, two N, one phase pair
    res["rows"]["K3"] = [{"N": N, "r": rr, "max_w_minus_1": max(m["max_w_minus_1"] for m in one_run(N, rr, PHASES[1], const=True)["measure"])}
                         for N in (32, 128) for rr in RS]
    res["rows"]["K5"] = [{"N": N, "r": rr, "t0_err": one_run(N, rr, PHASES[1], times=(0.125,))["t0"]["err_Linf"]} for N in (32, 128) for rr in RS]
    # K-4 (no swap) and K-4b (one-sided errors; K4b2 dropped as equivalent, E 7734526484): r = 1000, phase 2,
    # N = 32, 64, 128, t = 1/8
    for v in ("body", "K4", "K4b1", "K4b2p", "K4b2pp", "K4b3"):
        res["rows"][v] = [one_run(N, 1000, PHASES[1], variant=v, times=(0.125,)) for N in (32, 64, 128)]
    # K-7: the old phase definition (phi / 32, W = 0.35 + sqrt 2 / 1000): r = 10, 3 phases, N = 32..256, t = 1/8
    res["rows"]["K7_old_phase"] = [one_run(N, 10, ph, variant="phase32", times=(0.125,)) for ph in PHASES for N in NS]
    res["rows"]["K7_new_phase"] = [one_run(N, 10, ph, times=(0.125,)) for ph in PHASES for N in NS]
    # K-3 growth record: the constant field over N (r = 1, 10, 1000), t = 1/8, 1/2, 1
    res["rows"]["K3_growth"] = [{"N": N, "r": rr, "max_w_minus_1": [m["max_w_minus_1"] for m in x["measure"]], "steps": x["stats"]["steps"]}
                                for rr in RS for N in (32, 128, 256, 512) for x in [one_run(N, rr, PHASES[0], const=True)]]
    # K-4c (a record): the steps not cut at the crossings: the time order from c1, c2 halved twice (N = 128, 256;
    # r = 10, phase 1), beside the cut steps
    k4c = []
    for v in ("body", "K4c"):
        for N in (128, 256):
            ws = [one_run(N, 10, PHASES[0], variant=v, c1=0.05 / f, c2=1.0 / f, times=(1.0,), keep_w=True) for f in (1, 2, 4)]
            d12 = float(np.abs(ws[0]["w_end"] - ws[1]["w_end"]).max()); d23 = float(np.abs(ws[1]["w_end"] - ws[2]["w_end"]).max())
            k4c.append({"variant": v, "N": N, "d12": d12, "d23": d23, "p_t": math.log2(d12 / d23) if d23 > 0 and d12 > 0 else None,
                        "err_Linf": [w["measure"][-1]["norms"]["all"]["Linf"] for w in ws]})
    res["rows"]["K4c"] = k4c
    json.dump(res, open(out, "w"), ensure_ascii=False, separators=(",", ":"), default=float)


def k3ld(out):
    """E 7735011720: K-3 in longdouble, N = 128, 512 x r = 1, 1000, t = 1 (beside the float64 values)."""
    res = {"code_sha256": code_sha(), "rows": []}
    for rr in (1, 1000):
        for N in (128, 512):
            for dt_ in (np.longdouble, np.float64):
                x = one_run(N, rr, PHASES[0], const=True, dtype=dt_)
                res["rows"].append({"N": N, "r": rr, "dtype": np.dtype(dt_).name, "max_w_minus_1": [m["max_w_minus_1"] for m in x["measure"]],
                                    "steps": x["stats"]["steps"], "seconds": x["seconds"]})
                json.dump(res, open(out, "w"), ensure_ascii=False, separators=(",", ":"), default=float)


DTYPE = np.float64


RSEL = RS


def body(out):
    res = {"code_sha256": code_sha(), "runs": [], "dtype": np.dtype(DTYPE).name, "rs": list(RSEL)}
    for rr in RSEL:
        for ph in PHASES:
            for N in NS:
                res["runs"].append(one_run(N, rr, ph, ops=(ph == PHASES[0]), dtype=DTYPE))
                json.dump(res, open(out, "w"), ensure_ascii=False, separators=(",", ":"), default=float)
        for N in (32, 128, 1024):
            res["runs"].append(one_run(N, rr, PHASES[0], const=True, dtype=DTYPE))
    json.dump(res, open(out, "w"), ensure_ascii=False, separators=(",", ":"), default=float)


def dtcheck(out):
    res = {"code_sha256": code_sha(), "runs": [], "dtype": np.dtype(DTYPE).name, "rs": list(RSEL)}
    for rr in RSEL:
        for N in (128, 256):
            for f in (1, 2, 4, 8):                                     # 4 levels: E #647 needs 4 for the extrapolation check
                c1, c2 = 0.05 / f, 1.0 / f
                res["runs"].append(one_run(N, rr, PHASES[0], c1=c1, c2=c2, dtype=DTYPE))
    json.dump(res, open(out, "w"), ensure_ascii=False, separators=(",", ":"), default=float)


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[3] == "ld":
        DTYPE = np.longdouble
    if len(sys.argv) > 4:
        RSEL = tuple(int(x) for x in sys.argv[4].split(","))      # a subset of the density ratios (split jobs)
    {"tools": tools, "body": body, "dtcheck": dtcheck, "k3ld": k3ld}[sys.argv[1]](sys.argv[2])
