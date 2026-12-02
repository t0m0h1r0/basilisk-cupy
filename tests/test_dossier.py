"""#180 stage 2 (E's dossier method, 7347515792): the tests of prototypes.dossier.check_dossier and the gated readings,
with the mutation self-tests, and the roster of readings that bypass the dossier."""

import copy

import numpy as np
import pytest

from prototypes import dossier as DS

T2 = 0.5747126436781609
EXP = {"integrator": "S1V3", "form": "P1c", "carry": "KA"}


def _d(k, **over):
    dt = T2 / (148 * 2 ** k)
    d = DS.make({"steps": 148 * 2 ** k, "dt": dt, "t0": 0.0, "measure_steps": [37 * 2 ** k, 74 * 2 ** k]},
                {"case": "Y5", "N": 32, "rho": [1.0, 0.001], "mu": [0.01, 0.01], "uniform_mu": True, "tol": 1e-10,
                 "initial": "Y5 exact"},
                {"integrator": "S1V3", "form": "P1c", "carry": "KA", "advect": True, "code": "abc"},
                {"unconverged": 0, "status": "DONE", "finite": True, "warnings": 0})
    for path, v in over.items():
        part, key = path.split("__")
        d[part][key] = v
    return d


TG = {"t_end": T2, "t_measure": [T2 / 4, T2 / 2]}


def battery(check):
    fails = []
    g = [_d(k) for k in range(4)]
    if check(g, TG, EXP)["status"] != "OK":
        fails.append("positive")
    cases = {
        "(i) density ratio of one run": ([_d(0), _d(1, settings__rho=[1.0, 1e-4]), _d(2), _d(3)], "INVALID"),
        "(ii) scheme differs from the spec": ([_d(k, scheme__form="P1b") for k in range(4)], "INVALID"),
        "(iii) tolerance differs": ([_d(0), _d(1), _d(2, settings__tol=1e-12), _d(3)], "INVALID"),
        "(iv) one run unconverged": ([_d(0), _d(1, convergence__unconverged=3), _d(2), _d(3)], "確かめられない"),
        "(v) one run NaN": ([_d(0), _d(1), _d(2, convergence__finite=False), _d(3)], "確かめられない"),
        "(viii) time misaligned": ([_d(0, time__dt=0.125 / 32), _d(1), _d(2), _d(3)], "INVALID"),
        "code hash differs": ([_d(0), _d(1, scheme__code="xyz"), _d(2), _d(3)], "INVALID"),
        "a run of another case": ([_d(0), _d(1, settings__case="Y0-11"), _d(2), _d(3)], "INVALID"),
    }
    for name, (grp, want) in cases.items():
        if check(grp, TG, EXP)["status"] != want:
            fails.append(name)
    miss = [_d(k) for k in range(4)]
    del miss[2]["settings"]["tol"]
    if check(miss, TG, EXP)["status"] != "確かめられない":
        fails.append("(vi) a missing item")
    if check([_d(0), None, _d(2), _d(3)], TG, EXP)["status"] != "確かめられない":
        fails.append("(vi) a missing dossier")
    return fails


def test_battery():
    assert DS.check_dossier is not None and battery(DS.check_dossier) == []


def _wrap(drop=None, rtol=None, missing_ok=False, no_conv=False):
    real = DS.check_dossier

    def m(group, targets, expected, varying=("dt", "steps")):
        g = copy.deepcopy(group)
        if drop in ("settings", "scheme"):
            for d in g:
                if d:
                    d[drop] = {}
        exp = {} if drop == "expected" else expected
        if drop == "time":
            g = [dict(d, time=dict(d["time"], dt=targets["t_end"] / d["time"]["steps"],
                                   measure_steps=[])) if d else d for d in g]
            targets = dict(targets, t_measure=[])
        if no_conv:
            for d in g:
                if d:
                    d["convergence"] = {"unconverged": 0, "status": "DONE", "finite": True}
        if rtol is not None:
            old = DS.RTOL
            DS.RTOL = rtol
            try:
                r = real(g, targets, exp, varying)
            finally:
                DS.RTOL = old
        else:
            r = real(g, targets, exp, varying)
        if missing_ok and r["status"] == "確かめられない":
            r = {"status": "OK", "reasons": []}
        return r
    return m


@pytest.mark.parametrize("kw", [dict(drop="settings"), dict(drop="scheme"), dict(drop="expected"), dict(drop="time"),
                                dict(no_conv=True), dict(missing_ok=True), dict(rtol=1.0)])
def test_mutants_fail(kw):
    assert battery(_wrap(**kw)) != []


def test_scheme_is_read_from_the_instance_not_the_declaration():
    """(vii): declared P1c, actually P1b -> INVALID; the mutant that reads the declaration passes it and is caught."""
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    with default_ka():
        I = S1V3(TwoPhaseGridV3(8, "periodic", rho=(1.0, 1e-3), mu=(0.01, 0.01), shear="area"), form="P1b")
    declared = "P1c"
    real = [_d(k, scheme__form=DS.scheme_of(I)["form"]) for k in range(4)]
    assert DS.check_dossier(real, TG, EXP)["status"] == "INVALID"
    mutant = [_d(k, scheme__form=declared) for k in range(4)]          # the scheme from the declaration
    assert DS.check_dossier(mutant, TG, EXP)["status"] == "OK"          # what the real (instance) reading catches


def test_gated_readings_return_no_word():
    q = [np.full(4, 1.0 + 0.01 * 2.0 ** -k) for k in range(4)]
    good = [_d(k) for k in range(4)]
    c = DS.classify_gated(q, q, T2 / 148, good, good, TG, EXP)
    assert c["time_check"]["status"] == "OK"
    bad = [_d(k, scheme__form="P1b") for k in range(4)]
    c = DS.classify_gated(q, q, T2 / 148, bad, good, TG, EXP)
    assert c["word"].startswith("INVALID") and "s" not in c
    w = DS.grid_word_gated(q, T2 / 148, 0.0, [_d(0), _d(1, convergence__finite=False), _d(2), _d(3)], TG, EXP)[0]
    assert w.startswith("確かめられない")


def test_real_y5_dossier_passes_and_a_ceil_one_fails():
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    with default_ka(), default_form("P1c"):
        r = [y5_run(n=8, translate=True, uniform_mu=True, n_steps=148 * 2 ** k, t_end_periods=1.0) for k in range(2)]
        c = [y5_run(n=8, translate=True, uniform_mu=True, dtn=0.125 / 32 / 2 ** k * 8) for k in range(2)]
    tg = {"t_end": r[0]["time_record"]["t_end_target"], "t_measure": r[0]["time_record"]["t_measure_target"]}
    assert DS.check_dossier([x["dossier"] for x in r], tg, EXP)["status"] == "OK"
    assert DS.check_dossier([x["dossier"] for x in c], tg, EXP)["status"] == "INVALID"
