"""#264 design/264 9.9.2: the additional verification's readings (synthetic records) and its runs (a fake run)."""

import copy

import numpy as np
import pytest

from cases import r0_264_verify as V
from cases import r0_eval as E
from cases import r0_eval_seeded as S
from tests.test_r0_eval_seeded import CONF, fake_seeded, fake_sub

pytestmark = pytest.mark.xdist_group("r0_264_verify")


def _rec():
    """A version h record of a limit (3) target: U exactly 0, S0 at 3e-10 (the noise), eps = 3e-8."""
    rec = fake_seeded(s0=True, mU=[0.0] * 8, n0=0.0, eps=3e-8, m1=[3e-8 / (k + 1) for k in range(8)])
    rec["S0"]["probe"]["intervals"]["speed"] = [3e-10] * 8
    rec["n0"] = {"speed": 3e-10}
    return rec


def _run(m, seed=0.0, ref="U@0.1", tol=1e-11, cycles=10):
    r = fake_sub({"speed": list(m)}, seed, seed if seed else None)
    r["probe"]["field_sha256"] = "f-%g-%g-%s" % (tol, seed, m[0])               # a distinct digest per run
    r["probe"]["eps1_ref"] = ref
    r["probe"]["eps1_q"] = {"speed": seed} if seed else {}
    r["tolerance"] = tol
    for k in ("pressure", "viscous"):
        r["solves"][k]["cycles_total"] = cycles
    return r


def _v(stages, A=None, eps=3e-8):
    v = {"T": [], "A": A or [], "eps_h": eps, "A_reference_U": _run([0.0] * 8, tol=1e-10, ref=None),
         "T0": {"tol_scale": 1.0, "U": _run([0.0] * 8, tol=1e-10, cycles=1),
                "S0": _run([3e-10] * 8, 1e-12, ref="U@1", tol=1e-10, cycles=1)}}
    for j, (ts, m) in enumerate(stages):
        v["T"].append({"tol_scale": ts, "U": _run([0.0] * 8, tol=1e-10 * ts, cycles=10 * (j + 1)),
                       "S0": _run(m, 1e-12, ref="U@%g" % ts, tol=1e-10 * ts, cycles=10 * (j + 1))})
    return v


def test_t_back_stays_midway():
    rec = _rec()
    v = _v([(0.1, [1.4e-12] * 8)])                                          # within 1.5 x entry (1e-12)
    assert V.read_T(v, rec, "speed")["result"] == "T-back"
    v = _v([(0.1, [2e-10] * 8)])                                            # 2e-10 > 3e-10 / 3: stays
    assert V.read_T(v, rec, "speed")["result"] == "T-stays"
    v = _v([(0.1, [3e-11] * 8), (0.01, [9e-12] * 8), (0.001, [2.9e-12] * 8)])  # falls 3x each stage, not back
    t = V.read_T(v, rec, "speed")
    assert t["result"] == "T-midway" and t["upper_bound"] == pytest.approx(2.9e-12)
    v = _v([(0.1, [3e-11] * 8), (0.01, [3e-12] * 8), (0.001, [2e-12] * 8)])  # 3e-12 -> 2e-12: not to 1/3: stays
    assert V.read_T(v, rec, "speed")["result"] == "T-stays"


def test_t_stage_unusable_or_not_acting():
    rec = _rec()
    v = _v([(0.1, [3e-11] * 8), (0.01, [3e-11] * 8)])                       # stage 2 = the baseline: did not act
    v["T"][1]["S0"]["probe"]["field_sha256"] = v["T0"]["S0"]["probe"]["field_sha256"]
    for r in ("U", "S0"):
        for k in ("pressure", "viscous"):
            v["T"][1][r]["solves"][k]["cycles_total"] = v["T0"][r]["solves"][k]["cycles_total"]
    t = V.read_T(v, rec, "speed")
    assert t["result"] == "T-midway" and t["stopped"].startswith("the tolerance did not act")
    v = _v([(0.1, [3e-11] * 8)])
    v["T"][0]["S0"]["probe"]["eps1"] = 0.0                                  # the seed did not go in
    assert V.read_T(v, rec, "speed")["result"] == "could not verify"       # never "T-back" from it
    v = _v([(0.1, [1e-13] * 8)])
    v["T"][0]["S0"]["completion"]["nan"] = True
    assert V.read_T(v, rec, "speed")["result"] == "could not verify"


def test_c_important_1_the_first_stage_did_not_act():
    """C's important 1 on PR #309: the 1/10 stage identical to stage 0 (the version h tolerance): could not verify,
    never "not found" (and never "suspected")."""
    rec = _rec()
    v = _v([(0.1, [3e-10] * 8)])                                            # S0 as at the version h tolerance
    v["T"][0]["S0"]["probe"]["field_sha256"] = v["T0"]["S0"]["probe"]["field_sha256"]
    for r in ("U", "S0"):
        for k in ("pressure", "viscous"):
            v["T"][0][r]["solves"][k]["cycles_total"] = v["T0"][r]["solves"][k]["cycles_total"]
    t = V.read_T(v, rec, "speed")
    assert t["result"] == "could not verify"
    w = _v([(0.1, [3e-11] * 8)])                                            # iterations differ, field bit-identical
    w["T"][0]["S0"]["probe"]["field_sha256"] = w["T0"]["S0"]["probe"]["field_sha256"]
    assert V.read_T(w, rec, "speed")["result"] != "could not verify"       # F's final rule: either differing = acted
    w = _v([(0.1, [3e-11] * 8)])                                            # iterations equal, field differs: acted
    for r in ("U", "S0"):
        for k in ("pressure", "viscous"):
            w["T"][0][r]["solves"][k]["cycles_total"] = w["T0"][r]["solves"][k]["cycles_total"]
    assert V.read_T(w, rec, "speed")["result"] != "could not verify"
    w = _v([(0.1, [3e-11] * 8), (0.01, [9e-12] * 8)])                       # stage 2 as the BASELINE (not stage 1)
    w["T"][1]["S0"]["probe"]["field_sha256"] = w["T0"]["S0"]["probe"]["field_sha256"]
    for r in ("U", "S0"):
        for k in ("pressure", "viscous"):
            w["T"][1][r]["solves"][k]["cycles_total"] = w["T0"][r]["solves"][k]["cycles_total"]
    t = V.read_T(w, rec, "speed")
    assert t["result"] == "T-midway" and t["upper_bound"] == pytest.approx(3e-11)   # read up to stage 1
    w = _v([(0.1, [3e-11] * 8)])
    w["T"][0]["S0"]["probe"]["field_sha256"] = None                         # no digest: not shown to have acted
    assert V.read_T(w, rec, "speed")["result"] == "could not verify"
    s1 = rec["attempts"][-1]["S1"]["probe"]["intervals"]["speed"]
    prop = [{"seed": 3e-9, "S": _run([x / 10 for x in s1], 3e-9, ref="U@1", tol=1e-10)}]
    v["A"] = prop
    assert V.read_placement(v, rec)["record"] == "could not verify"
    v2 = copy.deepcopy(v)
    del v2["T0"]
    assert V.read_T(v2, rec, "speed")["result"] == "could not verify"


def test_a_proportional_and_off():
    rec = _rec()
    s1 = rec["attempts"][-1]["S1"]["probe"]["intervals"]["speed"]
    a = [{"seed": 3e-9, "S": _run([x / 10 for x in s1], 3e-9, ref="U@1", tol=1e-10)}]
    assert V.read_A(_v([], a), rec, "speed")["result"] == "A-proportional"
    off = [x / 10 for x in s1]
    off[5] += 4 * 3e-10                                                     # beyond 3 m_k(S0)
    a = [{"seed": 3e-9, "S": _run(off, 3e-9, ref="U@1", tol=1e-10)}]
    r = V.read_A(_v([], a), rec, "speed")
    assert r["result"] == "A-off" and r["off"][0][1] == 6
    neg = [x / 10 for x in s1]
    neg[2] -= 4 * 3e-10                                                     # both sides (E's minor 1)
    a = [{"seed": 3e-9, "S": _run(neg, 3e-9, ref="U@1", tol=1e-10)}]
    assert V.read_A(_v([], a), rec, "speed")["result"] == "A-off"
    assert V.read_A(_v([], []), rec, "speed")["result"] == "could not verify"


def test_placement_records_in_order():
    rec = _rec()
    s1 = rec["attempts"][-1]["S1"]["probe"]["intervals"]["speed"]
    prop = [{"seed": 3e-9, "S": _run([x / 10 for x in s1], 3e-9, ref="U@1", tol=1e-10)}]
    assert V.read_placement(_v([(0.1, [1.4e-12] * 8)], prop), rec)["record"] == "not found by these two series"
    assert V.read_placement(_v([(0.1, [3e-11] * 8)], prop), rec)["record"] == "not found (bounded)"
    assert V.read_placement(_v([(0.1, [2e-10] * 8)], prop), rec)["record"] == "suspected"
    assert V.read_placement(_v([(0.1, [1.4e-12] * 8)], []), rec)["record"] == "could not verify"


def test_runs_and_targets(monkeypatch):
    calls = []

    def run_one(conf, fn, kw):
        p = E._PROBE["p"]
        calls.append((p.eps, kw.get("tolerance"), p.ref_name))
        p.nsid, p.first = 1, np.zeros(1)
        p.t = [k / 8.0 for k in range(1, 9)]
        p.q = {"speed": [p.eps] * 8, "component": [p.eps] * 8}
        p.eps1, p.eps1_q = p.eps, {"speed": p.eps}
        out = fake_sub(dict(p.q))
        out["tolerance"] = kw.get("tolerance") or 1e-10
        return out
    monkeypatch.setattr(E, "run_one", run_one)
    rec = _rec()
    rec.update(case="hydrostatic", case_args={}, window=[0.0, 1.0], abs_quantities=["component"])
    v = V.run_verification(CONF, "R5z|32|face", rec)
    assert v["T0"]["tol_scale"] == 1.0 and [st["tol_scale"] for st in v["T"]] == [0.1, 0.01, 0.001]
    assert [a["seed"] for a in v["A"]] == pytest.approx([3e-9])            # >= 10 n0 = 3e-9 and >= eps0
    assert (1e-12, pytest.approx(1e-12), "U@0.01") in calls                 # S0 against the same stage's U
    rec2 = copy.deepcopy(rec)
    rec2["Ut"], rec2["S0t"] = _run([0.0] * 8, tol=1e-11, ref=None), _run([1e-12] * 8, 1e-12, ref="Ut")
    calls.clear()
    v = V.run_verification(CONF, "R5z|32|face", rec2)
    assert v["T"][0]["from"] == "this verification"                       # rule E's runs are not reused (no counts)
    assert any(c[1] == pytest.approx(1e-11) for c in calls)
    doc = {"rows": {"R5": {"measures": {"placement|R5|32|face": {"status": "PASS (limit 3)"},
                                        "placement|R5|32|centre": {"status": "PASS"}}}},
           "runs": {"R5z|32|face": rec}}
    assert [k for k, _ in V.targets(doc)] == ["R5z|32|face"]
