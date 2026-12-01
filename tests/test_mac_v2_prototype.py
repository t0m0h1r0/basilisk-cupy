"""#319 V-2: the two-phase fixed-MAC prototype (prototypes/mac_v2) and its reading (12.5, 12.6 Q4 / Q6)."""

import numpy as np
import pytest

from prototypes.mac_v2 import v2main as M
from prototypes.mac_v2.s1 import S1TwoPhase
from prototypes.mac_v2.tp import StageSolver, TwoPhaseGrid


def _layer(n, lo, hi):
    from prototypes.mac_v2.runs2 import _band
    return _band(n, lo, hi)


@pytest.mark.parametrize("ybc", ["periodic", "walls"])
def test_projection_and_stage(ybc):
    rng = np.random.default_rng(0)
    n = 16
    g = TwoPhaseGrid(n, ybc, rho=(1.0, 1e-3), mu=(1.0, 1 / 55))
    f = np.zeros((n, n))
    f[:, :8] = 1.0
    f[:, 8] = 0.3
    u, v = g.zeros()
    u[...] = rng.standard_normal(u.shape)
    v[...] = rng.standard_normal(v.shape)
    g.zero_walls(u, v)
    pu, pv, _ = g.project(u, v, f, 1e-10)
    assert g.h * np.abs(g.div(pu, pv)).max() < 1e-11
    S = StageSolver(g, 1e-12)
    U, V, P = S.solve(u, v, f, 0.01, uref=1.0)
    assert g.h * np.abs(g.div(U, V)).max() <= 1e-12
    mu_, mv = g.face_mass(f)
    mc, mn = g.viscosities(f)
    ku, kv = g.visc(U, V, mc, mn)
    gu, gv = g.grad(P)
    r = mu_ * (U - u) / 0.01 - ku + g.V * gu
    assert np.abs(r).max() / np.abs(mu_ * u / 0.01).max() < 1e-10


@pytest.mark.parametrize("U", [(1.0, 0.0), (0.0, 1.0), (1.0, 0.37)])
def test_free_stream_and_mass(U):
    n = 16
    g = TwoPhaseGrid(n, "periodic", rho=(1.0, 1e-3), mu=(1e-2, 1e-2 / 55))
    f = _layer(n, 0.3 + 0.3 / n, 0.7 + 0.3 / n)
    u, v = g.zeros()
    u += U[0]
    v += U[1]
    I = S1TwoPhase(g, tol=1e-12)
    m0 = g.cell_mass(f).sum()
    for s in range(20):
        f, u, v = I.step(f, u, v, s * 0.25 / n, 0.25 / n)
    assert max(np.abs(u - U[0]).max(), np.abs(v - U[1]).max()) < 1e-12
    assert abs(g.cell_mass(f).sum() - m0) / m0 < 1e-14
    assert f.min() >= -1e-12 and f.max() <= 1 + 1e-12


def test_couette_layers_converge():
    from prototypes.mac_v2.runs2 import w3
    e = [w3("couette", n, (1000.0, 55.0), "face", fractions=(0.25,))["errors"][0]["max"] for n in (8, 16, 32)]
    assert e[0] > e[1] > e[2]


def test_abs_compare_q4():
    z = np.zeros((4, 4))
    r = M.abs_compare(z, z)
    assert r["prototype"]["max"] == 0 and r["current"]["max"] == 0
    d = np.full((4, 4), 1e-3)
    assert M.abs_compare(2 * d, d)["ratio"]["max"] == pytest.approx(2.0)


# --- Q6: the reading on injected records -------------------------------------------------------------------------------
def _ok_runs():
    runs = {}
    for k, fn, kw in M.jobs():
        if fn == "w1":
            T = 1 / 0.37
            runs[k] = {"dev_max": 1e-14, "blew": None, "div_max": 1e-14, "mass_max": 0.0, "momentum_max": 0.0,
                       "T": T, "steps": 100, "steps_planned": 100,
                       "series": [(T * (i + 1) / 100, 1e-14) for i in range(100)]}
        elif fn == "w2":
            t_end = kw.get("t_end", 10.0)
            runs[k] = {"dev_max": 1e-14, "mass_max": 0.0, "momentum_max": 0.0, "div_max": 1e-14, "blew": None,
                       "t_end": t_end, "series": [(t_end * (i + 1) / 80, 1e-14) for i in range(80)],
                       "steps": 80, "steps_planned": 80}
        elif fn == "w3":
            runs[k] = {"blew": None, "div_max": 1e-14, "steps": 10, "steps_planned": 10,
                       "errors": [{"max": 1e-2 / kw["n"] ** 2, "L2": 1e-2 / kw["n"] ** 2} for _ in range(3)]}
        elif fn == "seeded":
            part = {"div_max_t8": 1e-14, "blew": None}
            reading = "不成立（発散）" if k.startswith("Q3b") else "伸びない"
            runs[k] = {"reading": reading, "n0": 1e-14, "records_complete": True, "S0": dict(part),
                       "attempts": [{"S1": dict(part), "S2": dict(part)}]}
        else:
            runs[k] = {"blew": None}
    return runs


def _read(runs, tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("MAC_V2_Q6_OK", "1")
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"meta": {}, "runs": runs}))
    monkeypatch.setattr(M, "RECORDS", str(p))
    monkeypatch.setattr(M, "READ_OUT", str(tmp_path / "o.json"))
    return M.read()


def test_q6_injections(tmp_path, monkeypatch):
    runs = _ok_runs()
    assert _read(runs, tmp_path, monkeypatch)["V-2"]["verdict"] == "成立"
    k1 = M.jobs(("W1",))[0][0]
    r = dict(runs)
    del r[k1]
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "確かめられない"           # a missing run
    r = dict(runs, **{k1: dict(runs[k1], blew="stopped")})
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "不成立"                  # W1 blew: the gate is not
    assert _read(r, tmp_path, monkeypatch)["W1"]["reading"].startswith("不成立")           # read; the W1 row fails
    k2 = M.jobs(("W2",))[0][0]
    r = dict(runs, **{k2: dict(runs[k2], dev_max=2e-8)})
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "不成立"                  # over the requirement
    k4 = M.jobs(("W4",))[0][0]
    for v, want in (("食い違い", "確かめられない"), ("INVALID", "確かめられない"), ("伸びる", "不成立"),
                    ("絶対の条件を超える", "不成立"), ("不成立（発散）", "不成立")):
        r = dict(runs, **{k4: dict(runs[k4], reading=v)})
        assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == want, v
    r = dict(runs, **{k4: dict(runs[k4], records_complete=False)})                        # a gap in the records
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "確かめられない"
    kr = M.jobs(("W4r",))[0][0]
    r = dict(runs, **{kr: {"reading": "記録（発散）"}})                                    # a record row breaks
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "成立"
    k3 = [k for k, fn, kw in M.jobs(("W3",)) if kw["n"] == 128 and kw["shear"] == "harmonic_line"][0]  # not monotone
    e = runs[k3]["errors"]
    r = dict(runs, **{k3: dict(runs[k3], errors=[{"max": 1.0, "L2": 1.0}] * 3)})
    _ = e
    out = _read(r, tmp_path, monkeypatch)
    assert out["W3"]["reading"].startswith("悪い側") or out["V-2"]["verdict"] == "不成立"
    # PR #364 E's important 1: the W1 gate (#247's behaviour) stops V-2 before W2
    T = 1 / 0.37
    late = [(T * (i + 1) / 100, 5e-9 if (i + 1) / 100 > 0.72 else 1e-14) for i in range(100)]
    r = dict(runs)
    for tol in (1e-10, 1e-12):
        kk = M._k("W1", 32, tol)
        r[kk] = dict(runs[kk], series=late, dev_max=5e-9)
    out = _read(r, tmp_path, monkeypatch)
    assert out["W1_gate"]["triggered"] and out["V-2"]["verdict"].startswith("確かめられない（W1 の関門")
    # PR #364 C's important 1: a requirement failure is not overridden by the gate
    r5 = dict(r)
    for tol in (1e-10, 1e-12):
        kk = M._k("W1", 32, tol)
        r5[kk] = dict(r[kk], series=[(t, 5e-5 if x > 1e-10 else x) for t, x in late], dev_max=5e-5)
    assert _read(r5, tmp_path, monkeypatch)["V-2"]["verdict"].startswith("不成立（W1 の関門も出た")
    k2b = M.jobs(("W2",))[0][0]
    r6 = dict(r, **{k2b: dict(runs[k2b], dev_max=2e-8)})
    assert _read(r6, tmp_path, monkeypatch)["V-2"]["verdict"].startswith("不成立（W1 の関門も出た")
    # E's minor 1 / 3: a record without the planned steps, and a tool error, are not confirmed (not "fails")
    r = dict(runs, **{k2: {kk: vv for kk, vv in runs[k2].items() if kk != "steps_planned"}})
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "確かめられない"
    r = dict(runs, **{k2: {"error": "OSError"}})
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "確かめられない"
    kq = M.jobs(("Q2b",))[0][0]                                                           # the method not approved
    r = dict(runs, **{kq: dict(runs[kq], reading="確かめられない（INVALID）")})
    out = _read(r, tmp_path, monkeypatch)
    assert out["V-2"]["verdict"] == "確かめられない" and out["V-2"]["approval"]["met"] is False
    kg = M.jobs(("W2",))[0][0]                                                            # a gap in W2's records
    r = dict(runs, **{kg: dict(runs[kg], steps=10, steps_planned=20)})
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "確かめられない"
    r = dict(runs, **{k4: dict(runs[k4], S0={"div_max_t8": 1.0, "blew": None})})            # W4's divergence over 1e-8
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "不成立"
    r = dict(runs, **{k4: dict(runs[k4], S0={"blew": None})})                              # W4's divergence absent
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "確かめられない"
    ka = M.jobs(("W2a",))[0][0]                                                           # W2a grows
    t_end = runs[ka]["t_end"]
    grow = [(t_end * (i + 1) / 80, 1e-8 * np.exp(0.5 * t_end * (i + 1) / 80)) for i in range(80)]
    r = dict(runs, **{ka: dict(runs[ka], series=grow, dev_max=grow[-1][1])})
    assert _read(r, tmp_path, monkeypatch)["V-2"]["verdict"] == "不成立"


def _w4_record(sigma, n0=1e-15, m0=1e-12, dt=0.01, t_end=8.0, blew_at=None, dtn=0.098):
    """A synthetic seeded W4 record: x-uniformity m0 exp(sigma t) above a noise level n0."""
    t = np.arange(1, int(round(t_end / dt)) + 1) * dt
    x = np.maximum(m0 * np.exp(sigma * t), n0)
    amp = m0 * np.exp(sigma * t)
    series = [(float(a), float(b), 0.0, float(c), float(np.exp(sigma * dt))) for a, b, c in zip(t, x, amp)]
    blew = None
    if blew_at is not None:
        series = [s for s in series if s[0] <= blew_at]
        blew = "stopped at t = %.4f, x-uniformity 2" % blew_at
    S1 = {"series": series, "dt": dt, "t_end": t_end, "blew": blew}
    return {"cfg": {"n": 32, "ratio": 1000.0, "visc": 55.0, "offset": 0.0, "dtn": dtn}, "n0": n0,
            "attempts": [{"S1": S1}], "reading": "x"}


def test_sigma_tool_12_14():
    """design/319 12.14: sigma_fit from the intervals >= 30 n0, gamma, sigma_step, noise, a broken run, classes."""
    from prototypes.mac_v2 import sigma as G

    r = G.one_w4(_w4_record(0.7))
    assert r["status"] == "ok" and abs(r["sigma_fit"] - 0.7) < 1e-6 and abs(r["sigma_step"] - 0.7) < 1e-9
    assert abs(r["gamma_minus_1"] - np.expm1(0.7 * 0.01)) < 1e-12 and not r["differ"]
    assert G.one_w4(_w4_record(-0.3, m0=1e-17))["status"] == "noise"
    d = G.one_w4(_w4_record(-1.5, m0=1e-12))                          # decays into the noise within 2 intervals
    assert d["status"] == "decayed" and d["sigma_later"] is not None and d["sigma_later"] <= 0.05   # PR #371
    rec = _w4_record(-1.5, m0=1e-12)                                  # rising inside the noise: not "decayed"
    for i, x in enumerate(rec["attempts"][0]["S1"]["series"]):
        if x[0] > 3.0:
            rec["attempts"][0]["S1"]["series"][i] = (x[0], 1e-15 * 2 * np.exp(0.4 * (x[0] - 3.0)), 0.0, x[3], x[4])
    r2 = G.one_w4(rec)
    assert r2["status"] == "unreadable" and r2["decayed_rejected"] == "slope over 0.05"
    rec = _w4_record(-3.0, m0=1e-12)                                  # back above 30 n0 later: not "decayed"
    rec["attempts"][0]["S1"]["series"] = [(x[0], 1e-12 if 6.0 < x[0] < 6.5 else x[1]) + tuple(x[2:])
                                          for x in rec["attempts"][0]["S1"]["series"]]
    r3 = G.one_w4(rec)
    assert r3["status"] == "unreadable" and r3["contiguous"] is False
    b = G.one_w4(_w4_record(3.0, blew_at=3.3))                       # broken: only the intervals before it
    assert b["used"] == [2, 3] and b["status"] == "unreadable" and b["blew_t"] == 3.3
    b = G.one_w4(_w4_record(3.0, blew_at=4.3))
    assert b["used"] == [2, 3, 4] and abs(b["sigma_fit"] - 3.0) < 1e-6
    mk = lambda s, dtn, dt, **k: (dtn, G.one_w4(_w4_record(s, dt=dt, dtn=dtn, **k)))   # noqa: E731
    assert G.classify([mk(-0.1, 1.0, 0.03), mk(0.02, 0.098, 0.003)])[0] == "A"
    assert G.classify([mk(0.8, 1.0, 0.03), mk(0.3, 0.5, 0.015), mk(0.03, 0.098, 0.003),
                       mk(-0.2, 0.057, 0.0018)])[0] == "B"
    assert G.classify([mk(0.8, 1.0, 0.03), mk(0.7, 0.5, 0.015), mk(0.6, 0.098, 0.003)])[0] == "C"
    assert G.classify([mk(0.8, 1.0, 0.03), mk(0.2, 0.5, 0.015), mk(0.3, 0.098, 0.003)])[0] == "D"
    assert G.classify([mk(-1.5, 1.0, 0.03), mk(0.0, 0.098, 0.003, m0=1e-17)])[0] == "A"     # decayed + noise
    w = G.w4m_row({"W4m|0.1|32|0.0": {"series": [(t, 1e-16) for t in np.linspace(0.01, 20, 2000)]},
                   "W4m|0.1|32|1e-09": {"series": [(t, 1e-9 * np.exp(0.5 * t)) for t in np.linspace(0.01, 20, 2000)],
                                        "steps": 2000}}, 32, 0.1)
    assert abs(w["crossings"]["sigma_fit"] - 0.5) < 1e-6 and w["crossings"]["window"] == [0.0, 4.0]
    assert w["time"]["status"] == "ok" and abs(w["crossings"]["crossings"] - 12.8) < 1e-12
def test_cost_split_sums_to_the_step():
    """#319 (directive 14): the parts of a step add up to the step (both methods), the counts are recorded."""
    from prototypes.mac_v2 import cost as C

    for fn, parts in ((C.prototype, C.PARTS_PROTO), (C.current, C.PARTS_CURRENT)):
        r = fn("W3", "couette", 8, 3, 1)
        assert r["steps"] == 3
        if r["method"] == "current":                       # PR #369 C's important 1: the measured dt is the given dt
            assert r["dt_full"] and r["dt_min_ratio"] >= 0.999 and r["ramp_steps"] > 0
        for row in r["per_step"]:
            assert abs(sum(row[p] for p in parts) - row["step"]) <= 1e-9 + 1e-6 * row["step"]
            assert all(row[p] >= -1e-6 for p in parts)    # rest too (PR #369 C's note: no double count)


def test_cost_reading_and_pressure_calls():
    """PR #369 (D, E): the pressure calls' record (used only with an outer iteration), the reading leaves out the
    load_high rows and reads only the parts D named."""
    from prototypes.mac_v2 import cost as C

    p = C.prototype("W1", "shear_tol1e-12", 16, 3, 0)
    pc = p["pressure_calls"]
    assert pc["calls"] == pc["calls_used"] + pc["calls_unused"] > 0
    assert pc["iterations_used"] <= pc["iterations_total"]
    c = C.current("W1", "shear_tol1e-12", 16, 3, 0)
    rows = []
    for r, high in ((p, False), (c, False), (dict(c, split={k: (dict(v, mean=1e9) if isinstance(v, dict) and "mean"
                                                             in v else v) for k, v in c["split"].items()}), True)):
        rows.append(dict(r, n=64, load_high=high))
    rd = [e for e in C.read(rows) if e["kind"] == "shear_tol1e-12"][0]
    assert rd["current"]["used"] == 1 and rd["current"]["step"] < 1e9 and set(rd["ratios"]) == {"pressure", "outer"}


def test_cost_reading_no_ratio_without_work():
    """PR #369 E's re-check: no pressure ratio without a used pressure solve, no ratio of different solvers'
    iterations."""
    from prototypes.mac_v2 import cost as C

    rows = []
    for fn in (C.prototype, C.current):
        rows.append(dict(fn("W1", "shear", 16, 3, 0), n=32, load_high=False))
        rows.append(dict(fn("W3", "couette", 16, 3, 0), n=64, load_high=False))
    rd = {(e["row"], e["kind"]): e for e in C.read(rows)}
    assert rd[("W1", "shear")]["ratios"]["pressure"]["ratio"] is None
    v = rd[("W3", "couette")]["ratios"]["viscous_iterations"]
    assert v["ratio"] is None and v["prototype"] is not None and v["current"] is not None


def test_cost_reading_leaves_out_broken_runs():
    """PR #369 C's minor 1: a broken or short run is left out of the reading (and counted)."""
    from prototypes.mac_v2 import cost as C

    p = dict(C.prototype("W3", "couette", 16, 3, 0), n=64, load_high=False)
    c = dict(C.current("W3", "couette", 16, 3, 0), n=64, load_high=False)
    rd = C.read([p, dict(p, blew="stopped"), dict(p, steps=1), c])[0]
    assert rd["prototype"]["used"] == 1 and rd["prototype"]["left_out_broken_or_short"] == 2


def test_sigma_sub_sampled_completed_run_keeps_the_last_interval():
    """PR #381 E's important 1: a completed W4m run whose sub-sampled record ends before t_end uses every interval."""
    from prototypes.mac_v2 import sigma as G

    t = np.arange(1, 6001) * (20.0 / 6000)
    keep = t[::3]                                                     # the last point 19.99.. < 20
    w = G.w4m_row({"W4m|0.02|32|0.0": {"series": [(x, 1e-16) for x in keep], "t_end": 20.0},
                   "W4m|0.02|32|1e-09": {"series": [(x, 1e-9 * np.exp(-0.05 * x)) for x in keep], "t_end": 20.0,
                                         "steps": 6000}}, 32, 0.02)
    assert w["time"]["used"] == [2, 3, 4, 5, 6, 7, 8] and abs(w["time"]["sigma_fit"] + 0.05) < 2e-3


def test_r10_dt_list_and_kink():
    """design/319 16.6: 96 runs (6 groups x 4 grids x 4 dt factors); the exact solution's kink is finite and nonzero
    at an interface inside a cell."""
    from prototypes.mac_v2 import r10_dt as R

    J = R.jobs()
    assert len(J) == 96 and len({k for k, _ in J}) == 96
    assert abs(R._kink("poiseuille", "centre", 64, 0.1)) > 0
    assert R.THETA["centre"] ** 2 / 2 == 0.125 and abs(R.THETA["0.3h"] ** 2 / 2 - 0.045) < 1e-12


def test_r10_dt_premises_border():
    """PR #401 C: ||d0|| / ||d1|| = 2.4 with ||d1|| / ||d2|| = 2.2 passes A-0 and A-1 (the d0 ratio acts only
    through A-0)."""
    from prototypes.mac_v2 import r10_dt as R

    a0, a1, b = R.premises([2.4 * 2.2, 2.2, 1.0], 0.0, 1.0)
    assert a0 and a1 and b
    assert not R.premises([4.0, 2.0, 1.0 / 1.6], 0.0, 1.0)[1]


def test_r10_dt_read_runs(tmp_path, monkeypatch):
    """PR #401 E's minor 1 / 3: read on synthetic records and fields (time first order) runs to the end, the centre
    group reads "予測の内"-or-other without errors, and a factor-1 mismatch with R10 makes it not confirmed."""
    import json as _json

    from cases.r0_layers_exact import Layers
    from prototypes.mac_v2 import r10_dt as R

    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs" / "figures").mkdir(parents=True)
    monkeypatch.setattr(R, "FIELDS", str(tmp_path / "f"))
    import os as _os
    _os.makedirs(R.FIELDS)
    runs = {}
    for kind, drive in R.KINDS:
        for pos in R.POS:
            for n in R.GRIDS:
                yi = 0.5 + {"face": 0.0, "centre": 0.5, "0.3h": 0.3}[pos] / n
                ex = Layers(kind, yi, rho=(1.0, 1.0), mu=(1.0, 1.0 / 55.0), drive=drive)
                for f in R.FACTORS:
                    k = R.key(kind, pos, n, f)
                    rows, fl = [], {}
                    for fr in R.FRACTIONS:
                        t = fr * ex.slowest_time()
                        ue = np.tile(ex.cell_averages(n, t), (n, 1))
                        u = ue + 1e-3 / n + 0.5 * f / n
                        fl["t%g" % fr] = u
                        rows.append({"fraction": fr, "t": t, "max": float(np.abs(u - ue).max())})
                    np.savez(_os.path.join(R.FIELDS, k.replace("|", "_") + ".npz"), **fl)
                    runs[k] = {"key": k, "rows": rows, "steps": 10}
    _json.dump({"runs": runs}, open(R.OUT, "w"))
    out = R.read()                                            # must not raise
    assert all("reading" in v for k, v in out.items() if not k.startswith("_"))
    assert out["_factor1_vs_R10"] == {"status": "no R10 records"}
    assert all(v["reading"].startswith("確かめられない（R10 の記録が無く") for k, v in out.items()
               if not k.startswith("_"))                       # PR #405 C / E: no check -> not confirmed
    f1 = {"%s|%s|%d" % (k, p, n): "same" for k, _ in R.KINDS for p in R.POS for n in R.GRIDS}
    f1["couette|centre|64"] = "differs"
    monkeypatch.setattr(R, "factor1_check", lambda runs: dict(f1))
    out = R.read()
    assert out["couette|centre"]["reading"].startswith("確かめられない（倍率 1 の本が R10")
    assert "reading_before_R10_check" in out["couette|centre"]
    assert not out["poiseuille|centre"]["reading"].startswith("確かめられない（倍率 1")
