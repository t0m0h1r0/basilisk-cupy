"""#640 stage 2b base (B 7737424975, the user's instruction 154; F): a model-independent runner for the 1-D periodic
moving-interface COMPARISON models (stage 2: linear, s2.py; stage 2b: the degree-2 reconstruction, not yet written:
it waits for B's "流してよい"). NOT CCD: these are comparison models; results are not CCD results.
The stage-2 runner (s2_run.py) and reader (s2_read.py) are left unchanged (their records name their SHA-256).

THE MOUTH (what a model must provide; checked by `check_model`):
  geometry(N, phi, psi, variant, dtype) -> (X1, W)             the interface placement (cell fractions phi, psi)
  Model(N, r, phi, psi, variant=, const=, c1=, c2=, dtype=)    one configuration
    .h, .iface (bool), .dt_ (the number type)
    .run(t_end, measure, on_measure=, on_cross=) -> stats      stats: steps, min_dt_h, fine_fraction; the model keeps
                                                                .dts (every step) and .msteps (the measure steps)
    .snapshot(t) -> dict with "w", "x", "e" (the error at the POINTS = the N nodes and the 2 interface points, the
                    same places as stage 2, so the two stages compare; a model with more unknowns, e.g. stage 2b's
                    degree-2 values inside the elements, reports their error apart, e.g. "e_extra"),
                    "mass", "momentum", "energy" (floats) and
                    "raw": {"mass", "momentum", "energy"} in the model's number type (differences are taken in it)
    .norms(snap) -> {region: {"Linf", "L2loc"}, ...}           regions near_M2, near4, far, all (E's lines)
    .dense_ops(t) -> (K, Kdot + R, R, K_l, ...)                for the operator sizes (optional: ops=False skips)
    .sigma_hat(t), .theta_heavy(t)                             (optional, the operator-size record)
RECORDS (one file per model, job, number type and density ratio):
  docs/figures/<model>_<job>_<dtype>_r<r>.json  with  {"model", "job", "dtype", "r", "files_sha256": {file: sha},
  "runs": [...]}; every run carries its time gate (prototypes.time_alignment) and the invariant drifts taken in the
  model's number type BEFORE the conversion to float (B 7737424975 2b-3: "保存量の差は長倍精度のまま取る").
Usage: OMP_NUM_THREADS=1 python -m prototypes.transport1d.mtrun <model> <job> <out.json> [ld] [r,...]
  jobs: body (N = 32..1024 x 3 phase pairs, t = 1/8, 1/2, 1), dtcheck (N = 128, 256 x c1, c2 / 1, 2, 4, 8), const.
"""
import hashlib, json, os, sys, time

import numpy as np

from prototypes import time_alignment as TA
from prototypes.transport1d import s2

NS = (32, 64, 128, 256, 512, 1024)
RS = (1, 10, 1000)
PHASES = ((0.13, 0.41), (0.37, 0.62), (0.71, 0.28))
TIMES = (0.125, 0.5, 1.0)
HERE = os.path.dirname(os.path.abspath(__file__))


class S2Raw(s2.Model):
    """stage 2's model (s2.py, unchanged) with the raw invariants added to the snapshot (the mouth's "raw")."""

    def snapshot(self, t):
        snap = super().snapshot(t)
        K = snap["K"]
        one = np.ones(len(snap["w"]), dtype=self.dt_)
        snap["raw"] = {"mass": one @ self.matvec(K, one), "momentum": one @ self.q, "energy": self.q @ snap["w"] / 2}
        return snap


# the registry: name -> (Model class, geometry function, the files whose SHA-256 the records carry)
MODELS = {"s2": (S2Raw, s2.geometry, ("s2.py", "mtrun.py"))}


def check_model(name):
    """the mouth: the attributes a model must provide (a missing one fails here, before any run)."""
    cls, geom, files = MODELS[name]
    need = ("run", "snapshot", "norms")
    missing = [a for a in need if not callable(getattr(cls, a, None))]
    m = cls(32, 10, 0.37, 0.62)
    for a in ("h", "iface", "dt_"):
        if not hasattr(m, a):
            missing.append(a)
    snap = m.snapshot(m.dt_(0))
    for k in ("w", "x", "e", "mass", "momentum", "energy", "raw"):
        if k not in snap:
            missing.append("snapshot[%s]" % k)
    if "raw" in snap:
        for k in ("mass", "momentum", "energy"):
            if k not in snap["raw"]:
                missing.append("snapshot[raw][%s]" % k)
    return missing


def files_sha(name):
    return {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest() for f in MODELS[name][2]}


def _rel(a, b):
    """(a - b) / |b| in the model's number type, then float."""
    return float((a - b) / abs(b))


def op_sizes(m, t):
    Kd, A, R, Kl, *_ = (np.asarray(z, dtype=np.float64) if isinstance(z, np.ndarray) else z for z in m.dense_ops(t))
    ev = np.linalg.eigvals(np.linalg.solve(Kd, R))
    D = 1.0 / np.sqrt(Kl)
    return {"t": float(t), "spec_radius_h": float(np.abs(ev).max() * m.h), "norm_lumped_h": float(np.linalg.norm(D[:, None] * A * D[None, :], 2) * m.h),
            "sigma_hat_h": float(m.sigma_hat(t) * m.h), "theta_heavy": [float(v) for v in m.theta_heavy(t)] if m.iface else None}


def one_run(name, N, r, ph, variant="body", const=False, c1=0.05, c2=1.0, times=TIMES, ops=False, dtype=np.float64):
    cls, geom, _ = MODELS[name]
    m = cls(N, r, ph[0], ph[1], variant=variant, const=const, c1=c1, c2=c2, dtype=dtype)
    rec = {"model": name, "N": N, "r": r, "phase": ph, "variant": variant, "const": const, "c1": c1, "c2": c2,
           "dtype": np.dtype(dtype).name, "measure": [], "cross": None}
    s0 = m.snapshot(m.dt_(0))
    raw0 = s0["raw"]
    rec["t0"] = {"err_Linf": float(np.abs(s0["e"]).max()), **{k: float(v) for k, v in raw0.items()}}
    if m.iface:
        X1, W = geom(N, ph[0], ph[1], variant, dtype)
        rec["frac"] = [float((X1 * N) % 1), float(((X1 + W) * N) % 1)]
    cross = {"n": 0, "mom_jump_max": 0.0, "en_jump_max": 0.0, "err_jump_max": 0.0, "first": None}

    def onm(mm, t):
        s = mm.snapshot(t)
        rec["measure"].append({"t": float(t), "norms": mm.norms(s),
                               "max_w_minus_1": float(np.abs(s["w"] - 1).max()) if const else None,
                               **{"d_" + k: _rel(s["raw"][k], raw0[k]) for k in ("mass", "momentum", "energy")}})

    def onc(mm, t, k, b, a):
        cross["n"] += 1
        eb, ea = float(np.abs(b["e"]).max()), float(np.abs(a["e"]).max())
        cross["mom_jump_max"] = max(cross["mom_jump_max"], abs(_rel(a["raw"]["momentum"], b["raw"]["momentum"])))
        cross["en_jump_max"] = max(cross["en_jump_max"], abs(_rel(a["raw"]["energy"], b["raw"]["energy"])))
        cross["err_jump_max"] = max(cross["err_jump_max"], abs(ea - eb))
        if cross["first"] is None:
            cross["first"] = {"t": float(t), "k": k, "err_before": eb, "err_after": ea}
    t0 = time.time()
    st = m.run(max(times), list(times), on_measure=onm, on_cross=onc)
    rec["stats"] = st
    rec["seconds"] = time.time() - t0
    ta = TA.check_time_alignment([TA.time_dict(st["steps"], None, 0.0, m.msteps, dts=m.dts)],
                                 {"t_end": float(max(times)), "t_measure": [float(x) for x in times]})
    rec["time_alignment"], rec["time_mismatch"] = ta["status"], ta["max_mismatch"]
    if m.iface:
        rec["cross"] = cross
        if ops and cross["first"]:
            tc = m.dt_(cross["first"]["t"])
            m2 = cls(N, r, ph[0], ph[1], variant=variant, const=const, c1=c1, c2=c2, dtype=dtype)
            rec["ops"] = {"before": op_sizes(m2, tc - m2.h / 10 ** 9)}
            m2.run(tc, [tc])
            rec["ops"]["after"] = op_sizes(m2, tc + m2.h / 10 ** 9)
    return rec


def job(name, kind, out, dtype=np.float64, rs=RS):
    missing = check_model(name)
    if missing:
        raise SystemExit("the model %s lacks %s" % (name, missing))
    res = {"model": name, "job": kind, "dtype": np.dtype(dtype).name, "rs": list(rs), "files_sha256": files_sha(name), "runs": []}

    def dump():
        json.dump(res, open(out, "w"), ensure_ascii=False, separators=(",", ":"), default=float)
    for rr in rs:
        if kind == "body":
            for ph in PHASES:
                for N in NS:
                    res["runs"].append(one_run(name, N, rr, ph, ops=(ph == PHASES[0]), dtype=dtype)); dump()
        elif kind == "dtcheck":
            for N in (128, 256):
                for f in (1, 2, 4, 8):
                    res["runs"].append(one_run(name, N, rr, PHASES[0], c1=0.05 / f, c2=1.0 / f, dtype=dtype)); dump()
        elif kind == "const":
            for N in (32, 128, 1024):
                res["runs"].append(one_run(name, N, rr, PHASES[0], const=True, dtype=dtype)); dump()
    dump()


if __name__ == "__main__":
    dt_ = np.longdouble if len(sys.argv) > 4 and sys.argv[4] == "ld" else np.float64
    rs_ = tuple(int(x) for x in sys.argv[5].split(",")) if len(sys.argv) > 5 else RS
    job(sys.argv[1], sys.argv[2], sys.argv[3], dt_, rs_)
