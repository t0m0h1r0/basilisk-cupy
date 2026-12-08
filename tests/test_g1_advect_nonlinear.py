"""#482 7482393930 (D's order 134, #518 100, head e0f79be): prototypes/g1/advect_nonlinear.py -- the operators, the
stage solve, D's numbers copied, the roundoff lines through roundline, the words and the stops."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from prototypes import roundline as RL        # noqa: E402
from prototypes.g1 import advect_nonlinear as NL   # noqa: E402


def test_b_is_the_adjoint_of_the_field():
    O = NL.sops(8)
    rng = np.random.default_rng(1)
    F, q = rng.standard_normal(128), rng.standard_normal(128)
    for tr in ("s", "c", "a"):
        assert np.abs(NL.adv_sp(O, F, tr) @ q - NL.bmat_sp(O, q, tr) @ F).max() <= 1e-12


def test_sparse_equals_dense_adv():
    from prototypes.g1 import advect_steady as AS
    O, Od = NL.sops(8), AS.ops(8)
    F = np.random.default_rng(2).standard_normal(128)
    for tr in ("s", "c"):
        assert np.abs(NL.adv_sp(O, F, tr).toarray() - AS.adv(Od, F, tr)).max() <= 1e-12


def test_stage_keeps_constraint_and_solves():
    S = NL.NL(8, NL.NU, "s")
    u = NL.project(S.O, NL.exact(8, 0.0))
    U = S.solve(u, 0.01, 1.0, 1.0, u)
    res = U + 0.01 * (NL.adv_sp(S.O, U, "s") @ U - NL.NU * (S.O["L"] @ U)) - u
    assert np.abs(S.O["D"] @ U).max() <= 1e-11
    # the residual lies in the range of G (the pressure): its projection is ~0
    assert np.abs(NL.project(S.O, res)).max() <= 1e-10


def test_copy_of_d_numbers():
    d = {k: v["D"] for k, v in NL.PRED.items()}
    for (tr, form), v in NL.D_T.items():
        assert "・".join("%.4e" % x for x in v) in d["時間"], (tr, form)
    for tr in ("s", "c"):
        assert "・".join("%.6e" % NL.D_S[tr][n] for n in (12, 16, 24, 32)) in d["空間"], tr
    assert "[3.7, 4.3]" in d["時間"] and "0.9〜1.1" in d["時間"] and NL.LINES["T"] == {"ratio": (3.7, 4.3), "value": (0.9, 1.1)}
    assert "6 ± 0.3" in d["空間"] and NL.LINES["S"] == {"slope": (5.7, 6.3), "value": (0.9, 1.1)}
    assert "+2.2e-16" in d["堅い N-1"] and "1e-11" in d["堅い N-1"] and "4.5e-15、8.0e-14" in d["堅い N-3"]
    assert NL.SPACE == {12: 256, 16: 512, 24: 2048, 32: 4096} and NL.LINES["premise"] == 0.10
    assert NL.HARD_CFLS == (0.5, 2.0, 5.0) and NL.HARD_N == 12 and NL.HARD_STEPS == 16 and NL.D_HEAD == "e0f79be"
    assert NL.NEWTON_TOL == 1e-13 and NL.TOOL_LINES == {"B": 1e-12, "force": 1e-6, "chord": 1e-12, "K8": 1e-6}


def test_hard_line_is_roundline():
    L = NL.hard_line()
    assert isinstance(L, RL.Line) and L.form == "matrix" and L.value == 1e-9


def _hard(bad=None):
    h = {"N-1": {"A1m_nu0_cfl5": 2e-16, "S-b_nu0.05_cfl0.5": -1e-3}, "N-2": {"A1m_cfl5": 2e-16},
         "N-3": {"s_S-a_cfl2": {"momentum": 4e-15, "divergence": 8e-14}}}
    if bad == "N-1":
        h["N-1"]["A3_nu0_cfl2"] = 2e-9
    if bad == "N-2":
        h["N-2"]["A3_cfl2"] = 2e-9
    if bad == "N-3":
        h["N-3"]["c_A3_cfl2"] = {"momentum": 0.0, "divergence": 2e-9}
    return h


def test_hard_words():
    w = NL.hard_words(_hard())
    assert (w["N-1"], w["N-2"], w["N-3"]) == ("当たり", "当たり", "当たり")
    for k in ("N-1", "N-2", "N-3"):
        assert NL.hard_words(_hard(k))[k] == "外れ", k


def test_time_words():
    t = {k: {"d": list(v), "ratios": [v[0] / v[1], v[1] / v[2]]} for k, v in NL.D_T.items()}
    assert NL.time_words(t)["word"] == "当たり"
    t[("c", "A3")]["ratios"] = [4.4, 4.0]
    assert NL.time_words(t)["word"] == "外れ"
    t = {k: {"d": list(v), "ratios": [v[0] / v[1], v[1] / v[2]]} for k, v in NL.D_T.items()}
    t[("s", "S-b")]["d"][2] *= 1.11
    assert NL.time_words(t)["word"] == "外れ"


def _space(tr="s", scale=None, half=1.01):
    r = {}
    for n, s in NL.SPACE.items():
        e = NL.D_S[tr][n] * (scale or {}).get(n, 1.0)
        r[(tr, n, s)] = {"error": e}
        r[(tr, n, s // 2)] = {"error": e * half}
    return r


def test_space_words():
    w = NL.space_words(_space(), "s")
    assert w["word"] == "当たり" and w["slopes"][1:] == pytest.approx([6.015, 5.952], abs=2e-3)
    assert NL.space_words(_space(half=1.11), "s")["word"].startswith("確かめられない（前提")
    assert NL.space_words(_space(scale={32: 1.12}), "s")["word"] == "外れ"            # value and slope
    assert NL.space_words(_space(scale={12: 1.5}), "s")["word"] == "外れ"             # a value out of 0.9 .. 1.1
    w = NL.space_words(_space(scale={12: 1.05, 16: 1.05}), "s")
    assert w["word"] == "当たり"                                                        # 12 -> 16 is not read
    r = _space()
    r.pop(("s", 24, 2048))
    assert NL.space_words(r, "s")["word"] == "確かめられない（本が欠けている）"
    r = _space(scale={32: 1e-4 * 0 + 1.0})
    r[("s", 32, 4096)]["error"] = 4e-10                                                # the roundoff line 5.3e-11 > 0.1 e
    r[("s", 32, 2048)]["error"] = 4e-10
    assert NL.space_words(r, "s")["word"].startswith("確かめられない（前提")


def test_space_keys():
    ks = NL.space_keys()
    assert len(ks) == 16 and ("s", 32, 4096) in ks and ("c", 32, 2048) in ks


def test_main_stops(tmp_path, monkeypatch):
    out = tmp_path / "o.json"
    out.write_text("keep")
    monkeypatch.setattr(NL, "tools", lambda: (_ for _ in ()).throw(AssertionError("ran")))
    assert NL.main([str(tmp_path / "r"), str(out)]) == 2 and out.read_text() == "keep"
    d = tmp_path / "r2"
    d.mkdir()
    (d / "x").write_text("x")
    with pytest.raises(RuntimeError):
        NL.main([str(d), str(tmp_path / "o2.json")])                                    # CaseStore refuses
    monkeypatch.setattr(NL, "tools", lambda: ({"B": False}, {}))
    monkeypatch.setattr(NL, "precheck_rows", lambda: (True, {}))
    monkeypatch.setattr(NL, "hard_rows", lambda: (_ for _ in ()).throw(AssertionError("ran")))
    o3 = tmp_path / "o3.json"
    assert NL.main([str(tmp_path / "r3"), str(o3)]) == 1
    assert json.load(open(o3))["words"]["all"].startswith("読まない")
    monkeypatch.setattr(NL, "tools", lambda: ({"B": True}, {}))
    monkeypatch.setattr(NL, "precheck_rows", lambda: (False, {}))
    o4 = tmp_path / "o4.json"
    assert NL.main([str(tmp_path / "r4"), str(o4)]) == 1


def test_known_answer_n8_is_ds():
    assert NL.K_D8[("S-a", "s")] == 8.996285763e-05 and len(NL.K_D8) == 8
    assert NL.K_D8[("S-b", "s")] == 1.758882925e-04 and NL.K_D8[("S-b", "c")] == 2.186778788e-04   # E #597
    e = float(np.abs(NL.run(8, 8, "S-a", "s")[0] - NL.exact(8, NL.T_END)).max())
    assert abs(e / NL.K_D8[("S-a", "s")] - 1) <= NL.K_TOL


# ---------------------------------------------------------------- C #597 7482628920
def test_space_reads_the_last_two_slopes_only():
    """12 -> 16 out of the band (values in 0.9 .. 1.1) is not read; 16 -> 24 out of the band is read."""
    w = NL.space_words(_space(scale={12: 0.95}), "s")
    assert w["slopes"][0] < 5.7 and w["word"] == "当たり"
    w = NL.space_words(_space(scale={16: 0.9, 24: 1.1}), "s")
    assert w["slopes"][1] < 5.7 and w["word"] == "外れ"


def test_precheck_rows_settings_and_line(monkeypatch):
    seen = []

    def fake(n, form, tr, nu, cfl, nsteps=16):
        seen.append((n, form, tr, nu, cfl, nsteps))
        return (1e-16, -1e-16, 1e-15, 1e-14)
    monkeypatch.setattr(NL, "free", fake)
    ok, tab = NL.precheck_rows()
    assert ok and sorted(tab) == ["N-2", "N-3 divergence", "N-3 momentum"]
    assert (12, "A1m", "s", 0.0, 5.0, 16) in seen and (12, "S-a", "s", NL.NU, 2.0, 16) in seen
    assert all(t["line"]["value"] == 1e-9 for t in tab.values())
    monkeypatch.setattr(NL, "free", lambda *a, **k: (1.1e-10, -1e-16, 1e-15, 1e-14))   # 0.11 of the line
    assert not NL.precheck_rows()[0]
    monkeypatch.setattr(NL, "free", lambda *a, **k: (1e-16, -1e-16, 1e-15, 1.1e-10))
    assert not NL.precheck_rows()[0]



# ---------------------------------------------------------------- E #597 7482794736
def test_free_cfl_and_momentum_scale(monkeypatch):
    """free(): tau n max|u| = CFL, and the momentum is |sum u_1 - sum u_0| h^2 (per component, the max)."""
    seen = []
    real_step = NL.NL.step

    def step(self, u, t, tau, form, f=None):
        seen.append((tau, float(np.abs(u).max())))
        return real_step(self, u, t, tau, form, f)
    monkeypatch.setattr(NL.NL, "step", step)
    n = 8
    hi, lo, mom, div = NL.free(n, "S-a", "s", NL.NU, 2.0, nsteps=1)
    tau, umax0 = seen[0]
    u0 = NL.project(NL.sops(n), NL.exact(n, 0.0))
    assert tau * n * float(np.abs(u0).max()) == pytest.approx(2.0)
    u1 = real_step(NL.NL(n, NL.NU, "s"), u0, 0.0, tau, "S-a")
    m = n * n
    want = max(abs(u1[:m].sum() - u0[:m].sum()), abs(u1[m:].sum() - u0[m:].sum())) / m
    assert mom == pytest.approx(want, rel=1e-6, abs=1e-18)
    assert hi == pytest.approx(float(np.linalg.norm(u1)) / float(np.linalg.norm(u0)) - 1.0, abs=1e-14)


def test_space_premise_both_signs():
    assert NL.space_words(_space(half=0.5), "s")["word"].startswith("確かめられない（前提")   # half steps smaller
    assert NL.space_words(_space(half=0.92), "s")["word"] == "当たり"


def test_stage_errors_and_projection(monkeypatch):
    monkeypatch.setattr(NL, "NEWTON_TOL", -1.0)                       # never converges: an error, not a silent result
    S = NL.NL(8, NL.NU, "s")
    u = NL.project(S.O, NL.exact(8, 0.0))
    with pytest.raises(RuntimeError):
        S.solve(u, 0.01, 1.0, 1.0, u)
    monkeypatch.setattr(NL, "NEWTON_TOL", 1e-13)
    calls = []
    real = NL.project
    monkeypatch.setattr(NL, "project", lambda O, q: calls.append(1) or real(O, q))
    NL.run(8, 1, "S-a", "s")
    assert calls                                                     # the initial value is projected


def test_tools_restore_chord_refresh():
    before = NL.CHORD_REFRESH
    ok, info = NL.tools()
    assert NL.CHORD_REFRESH == before == 8
    assert all(ok.values()), (ok, info)                   # K8 now holds S-b too (E #597)


def test_main_pool_is_spawn(tmp_path, monkeypatch):
    import concurrent.futures as cf
    seen = {}

    class Pool:
        def __init__(self, workers, mp_context=None):
            seen["ctx"] = mp_context.get_start_method()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, f, xs):
            return []
    monkeypatch.setattr(cf, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(NL, "tools", lambda: ({"B": True}, {}))
    monkeypatch.setattr(NL, "precheck_rows", lambda: (True, {}))
    monkeypatch.setattr(NL, "hard_rows", lambda: {"N-1": {}, "N-2": {}, "N-3": {}})
    monkeypatch.setattr(NL, "time_rows", lambda: {k: {"d": list(v), "ratios": [v[0] / v[1], v[1] / v[2]]}
                                                  for k, v in NL.D_T.items()})
    monkeypatch.setattr(NL, "obs_rows", lambda: {})
    assert NL.main([str(tmp_path / "r"), str(tmp_path / "o.json")]) == 0
    assert seen["ctx"] == "spawn"


# ---------------------------------------------------------------- the stage solve's convergence (user 77 1, C #482 7490938453)
A = NL


def test_solve_lines_pinned():
    assert (A.NEWTON_TOL, A.RES_TOL, A.DIV_TOL, A.STALL_ITS, A.MAX_ITS) == (1e-13, 1e-11, 1e-11, 12, 80)
    assert issubclass(A.StageSolveError, RuntimeError)


def _indep_res(O, u, ub, c):
    """The midpoint stage's residual with the pressure projected out (not NL.solve's own measure)."""
    r = A.project(O, ub + c * (A.adv_sp(O, ub, "s") @ ub) - u)
    return float(np.abs(r).max()) / max(float(np.abs(u).max()), float(np.abs(ub).max()))


def test_rough_field_never_returns_unconverged():
    """C's set: N = 12, nu = 0, midpoint, skew, rough projected fields (max 1.9), CFL 5, one step (= the last
    step): every seed either raises StageSolveError or returns a finite state whose independent residual is small."""
    n, raised, returned = 12, 0, 0
    for seed in range(8):
        S = A.NL(n, 0.0, "s")
        rng = np.random.default_rng(seed)
        u = A.project(S.O, rng.standard_normal(2 * n * n))
        u *= 1.9 / np.abs(u).max()
        tau = 5.0 / (n * np.abs(u).max())
        try:
            un = S.step(u, 0.0, tau, "A1m")
        except A.StageSolveError:
            raised += 1
            continue
        returned += 1
        assert np.all(np.isfinite(un))
        assert _indep_res(S.O, u, 0.5 * (un + u), 0.5 * tau) <= 10 * A.RES_TOL
        assert S.stats["max_res"] <= A.RES_TOL and S.stats["solves"] == 1
    assert raised >= 6 and raised + returned == 8          # C: 7 of 8 returned diverged values before


def _setup(n=8, cfl=2.0):
    S = A.NL(n, A.NU, "s")
    u = A.project(S.O, A.exact(n, 0.0))
    return S, u, cfl / (n * float(np.abs(u).max()))


def test_not_finite_raises_at_once(monkeypatch):
    S, u, tau = _setup()
    real = A.spla.splu

    class Bad:
        def __init__(self, K):
            self.lu = real(K)

        def solve(self, b):
            x = self.lu.solve(b)
            x[0] = np.nan
            return x
    monkeypatch.setattr(A.spla, "splu", Bad)
    with pytest.raises(A.StageSolveError, match="^not finite"):     # the iterate's own check, not the residual's
        S.solve(u, 0.5 * tau, 1.0, 1.0, u)
    assert S.its == 1


def test_residual_not_finite_raises(monkeypatch):
    """The iterate is finite but its residual is not (the advecting operator overflows after the update)."""
    S, u, tau = _setup()
    real, calls = A.adv_sp, [0]

    def adv(O, F, form):
        calls[0] += 1
        m = real(O, F, form)
        return m * np.inf if calls[0] == 2 else m
    monkeypatch.setattr(A, "adv_sp", adv)
    with pytest.raises(A.StageSolveError, match="^residual not finite"):
        S.solve(u, 0.5 * tau, 1.0, 1.0, u)


def test_small_update_is_not_enough(monkeypatch):
    """A residual line no solve can reach: the small update alone does not return -- it stagnates."""
    S, u, tau = _setup()
    monkeypatch.setattr(A, "RES_TOL", 1e-30)
    with pytest.raises(A.StageSolveError, match="stagnated"):
        S.solve(u, 0.5 * tau, 1.0, 1.0, u)
    S2, u2, tau2 = _setup()
    monkeypatch.setattr(A, "RES_TOL", 1e-11)
    monkeypatch.setattr(A, "DIV_TOL", 1e-30)
    with pytest.raises(A.StageSolveError, match="stagnated"):
        S2.solve(u2, 0.5 * tau2, 1.0, 1.0, u2)


def test_iteration_cap_raises(monkeypatch):
    S, u, tau = _setup()
    monkeypatch.setattr(A, "MAX_ITS", 1)
    with pytest.raises(A.StageSolveError, match="did not converge"):
        S.solve(u, 0.5 * tau, 1.0, 1.0, u)


def test_constraint_residual_is_measured(monkeypatch):
    """A solve whose update leaves D U != 0 (the constraint row dropped from the right side) is not returned."""
    S, u, tau = _setup()
    real = A.spla.splu

    class Drift:
        def __init__(self, K):
            self.lu = real(K)

        def solve(self, b):
            b = b.copy()
            b[S.m2:S.m2 + S.mp] = 0.0                           # ignore the constraint's residual
            x = self.lu.solve(b)
            x[:S.m2] += 1e-6 * (S.O["G"] @ np.arange(S.mp, dtype=float))   # a gradient: D (G q) != 0
            return x
    monkeypatch.setattr(A.spla, "splu", Drift)
    with pytest.raises(A.StageSolveError):
        S.solve(u, 0.5 * tau, 1.0, 1.0, u)


def test_stats_and_rows_record_residuals():
    S, u, tau = _setup()
    S.step(u, 0.0, tau, "S-b")
    st = S.stats
    assert st["solves"] == 2 and 0 < st["max_res"] <= A.RES_TOL and 0 <= st["max_div"] <= A.DIV_TOL and st["max_its"] >= 1
    rs = {}
    A.run(8, 2, "A3", "c", stats=rs)
    assert rs["solves"] == 2 * (2 + 1 + 2) and rs["max_res"] <= A.RES_TOL
    fs = {}
    A.free(8, "S-a", "s", A.NU, 2.0, 2, stats=fs)
    assert fs["solves"] == 4


def test_solve_check():
    good = {"solves": 3, "max_res": 1e-14, "max_div": 1e-15, "max_its": 5}
    h = {"solve": {"s_A1m_nu0_cfl2": dict(good)}}
    t = {("s", "S-a"): {"solve": dict(good)}}
    o = {"c_A3_nu0_cfl5": {"solve": dict(good)}}
    r = {("s", 12, 256): {"solve": dict(good)}}
    c = A.solve_check(h, t, o, r)
    assert c["ok"] and c["rows"] == 4 and c["solves"] == 12 and c["missing"] == [] and c["lines"] == {"res": 1e-11, "div": 1e-11}
    r2 = {("s", 12, 256): {}}
    c2 = A.solve_check(h, t, o, r2)
    assert not c2["ok"] and c2["missing"] == ["space_('s', 12, 256)"]
    h3 = {"solve": {"x": dict(good, max_res=2e-11)}}
    assert not A.solve_check(h3, t, o, r)["ok"]
    assert not A.solve_check({}, {}, {}, {})["ok"]


def test_space_row_records_the_solves():
    rec = A.space_one(("s", 8, 2))
    assert rec["solve"]["solves"] == 2 * 2 and 0 < rec["solve"]["max_res"] <= A.RES_TOL and rec["solve"]["max_its"] >= 1


# ---------------------------------------------------------------- E #603 7517842677 Major 1: the scale, h, the wiring
@pytest.mark.parametrize("k", [1e-6, 1e3])
def test_residual_scale_is_relative(k):
    """A linear stage (st = 0): field and right side times k give the same rho_m, rho_d and iterations (the scale s
    divides the residuals; an absolute measure would move them by k)."""
    def one(kk):
        S, u, tau = _setup(12)
        S.solve(kk * u, 0.5 * tau, 1.0, 0.0, kk * u)
        return S.stats
    a, b = one(1.0), one(k)
    assert b["max_its"] == a["max_its"]
    for key in ("max_res", "max_div"):                     # both at roundoff: equal within the rounding (x 10),
        assert 0.1 <= b[key] / a[key] <= 10.0, (key, a[key], b[key])     # an absolute measure moves them by k


@pytest.mark.parametrize("n", [12, 24])
def test_constraint_residual_uses_h_and_is_kept(n):
    """stats["max_div"] of one solve = h |D U|_inf / max(|r|_inf, |U|_inf) of the returned U, measured here."""
    S, u, tau = _setup(n)
    r = u.copy()
    U = S.solve(r, 0.5 * tau, 1.0, 1.0, u)
    want = (1.0 / n) * float(np.abs(S.O["D"] @ U).max()) / max(float(np.abs(r).max()), float(np.abs(U).max()))
    assert S.stats["solves"] == 1 and S.stats["max_div"] > 0.0
    assert S.stats["max_div"] == pytest.approx(want, rel=1e-12, abs=0.0)


def _small_rows(monkeypatch):
    monkeypatch.setattr(A, "HARD_N", 8)
    monkeypatch.setattr(A, "HARD_STEPS", 1)
    monkeypatch.setattr(A, "HARD_CFLS", (2.0,))
    monkeypatch.setattr(A, "T_N", 8)
    monkeypatch.setattr(A, "T_STEPS", (1, 2, 4, 8))


def test_rows_carry_solve_stats(monkeypatch):
    _small_rows(monkeypatch)
    h, t, o = A.hard_rows(), A.time_rows(), A.obs_rows()
    assert h["solve"] and all(v["solves"] > 0 for v in h["solve"].values())
    want = {"s_%s_nu%g_cfl%g" % (f, nu, c) for f in ("S-b", "A1m", "A3") for nu in A.HARD_NUS for c in A.HARD_CFLS}
    want |= {"%s_%s_nu%g_cfl%g" % (tr, f, A.NU, c) for tr in ("s", "c") for f in A.FORMS for c in (0.5, 2.0)}
    assert set(h["solve"]) == want                                                   # every free() call has a row
    assert all(v["solve"]["solves"] > 0 for v in t.values()) and len(t) == 8
    assert all(v["solve"]["solves"] > 0 for v in o.values())
    c = A.solve_check(h, t, o, {("s", 8, 2): A.space_one(("s", 8, 2))})
    assert c["ok"] and c["missing"] == [] and c["max_div"] > 0.0


def test_main_record_has_solve_check(tmp_path, monkeypatch):
    """The real main through the record write (small rows, one small space run, in this process)."""
    _small_rows(monkeypatch)
    monkeypatch.setattr(A, "tools", lambda: ({"x": True}, {}))
    monkeypatch.setattr(A, "precheck_rows", lambda: (True, {}))
    monkeypatch.setattr(A, "SPACE", {8: 4})
    monkeypatch.setattr(A, "space_words", lambda r, tr: {"word": "（試験）"})
    monkeypatch.setenv("WORKERS", "1")
    out = tmp_path / "o.json"
    assert A.main([str(tmp_path / "runs"), str(out)]) == 0
    rec = json.load(open(out))
    sc = rec["solve_check"]
    assert sc["ok"] and sc["missing"] == [] and sc["rows"] == len(rec["hard"]["solve"]) + len(rec["time"]) + len(rec["obs"]) + len(rec["space"])
    assert all("solve" in v for v in rec["space"].values())
