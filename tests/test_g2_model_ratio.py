"""prototypes/g2/model_ratio (#482 A 7529811620 ff.): the readers on constructed rows with known answers, the lines'
edges, the tool rows' arithmetic, D's files' check, and Model.rows on a fake march (no D code needed here; the real
D code is read by --tools at the design commit)."""

import math
import os
import shutil
import tempfile

import numpy as np
import pytest

from prototypes.g2 import model_ratio as M


def _row(rho, finf=4e-3, k2=2e-2, q_scale=True):
    """Rows of the model's form: D_pi = f C on the 1st-order side (C rho >= 10), 3rd order below; E2 = 3/4 K2 C^2;
    S^q(C) from e = K2 C^2 + (f/q) C (same sign); E^q(C) = e(C); dQ, ref tiny."""
    r = {"rho": rho, "D_pi": {}, "E2": {}, "E": {}, "S": {}, "Dq": {}, "dQ": {}}
    for C in M.CS + (M.CS[-1] / 2,):
        r["D_pi"][C] = finf * C if C * rho >= 10 else finf * C * (C * rho / 10) ** 2
        r["E2"][C] = 0.75 * k2 * C * C
    e = lambda q, C: k2 * C * C + (finf / q) * C                                 # noqa: E731
    for q in M.QS:
        for C in M.CS:                                                           # as Model.rows: S at C in CS only
            r["S"][(q, C)] = abs(e(q, C) - e(q, C / 2))
    for C in M.CE:
        for q in M.QS + (M.QREF,):
            r["E"][(q, C)] = e(q, C)
    for C in M.CF + (M.CF[-1] / 2,):
        r["dQ"][C] = 1e-15
    r["ref_dQ"] = r["ref_dC"] = 1e-15
    r["t5"] = {0.25: 0.0, 0.03125: 1e-16}
    r["t5s"] = {0.25: 0.5 * r["D_pi"][0.25], 0.03125: 0.5 * r["D_pi"][0.03125]}   # 0.5 D_pi (norm 1)
    r["t5s_pi2"] = {0.25: 1e-3, 0.03125: 1e-4}
    r["t5_ulp"] = {0.25: 1e-15, 0.03125: 1e-15}
    r["m"] = 4
    r["t6"] = {"ratios": [M.r_poisson(4)] * 4, "r": M.r_poisson(4)}
    reg = lambda: {g: {"all": 1.0, "u": 0.6, "v": 0.8} for g in M.REGIONS}      # noqa: E731
    r["reg"] = {"E": {(q, C): reg() for q in M.QS + (M.QREF,) for C in M.CE},
                "E2": {(q, C): reg() for q in M.QS + (M.QREF,) for C in M.CE},
                "S": {(q, C): reg() for q in M.QS for C in M.CS}, "Dq": {(q, C): reg() for q in M.QS for C in M.CS}}
    r["E1_cost"] = {C: e(1, C) for C in M.CS if C >= M.LINES["cp_min"]}
    return r


def test_finf_k2_known():
    r = _row(1e3)
    f = M.read_finf(r)
    assert f["min"] == pytest.approx(4e-3) and f["max"] == pytest.approx(4e-3)
    assert all(C * 1e3 >= 10 for C in f["C"]) and 2.0 ** -7 not in f["C"]       # 2^-7 * 1e3 = 7.8 < 10
    k = M.read_k2(r, f["max"])
    assert k["min"] == pytest.approx(2e-2) and k["max"] == pytest.approx(2e-2)
    r2 = _row(1e2)
    assert M.read_finf(r2)["C"] == [0.25]                    # C = 1/8 (C rho 12.5) has D_pi(1/16) on the 3rd-order side
    r3 = _row(10.0)
    assert M.read_finf(r3) is None                                               # no C on the 1st-order side


def test_k2_t3_drops():
    r = _row(1e3)
    k = M.read_k2(r, finf_max=1e6)                                               # a huge f_inf: every C fails T3
    assert k is None
    k2 = M.read_k2(r, finf_max=0.1 * 2e-2 * 0.75 * M.QREF * 0.25 * 0.99)         # just under the line at C = 1/4
    assert 0.25 in k2["C"]


def test_slope_b_words():
    per = {rho: ((1e-3, 1e-3), (2e-2, 2e-2)) for rho in (1e2, 1e3, 1e4)}
    assert M.slope_b(per)["word"] == M.WORDS["b_ok"] and abs(M.slope_b(per)["s_b"]) < 1e-12
    per = {rho: ((1e-3 * rho ** 0.5, 1e-3 * rho ** 0.5), (2e-2, 2e-2)) for rho in (1e2, 1e3, 1e4, 1e5)}
    b = M.slope_b(per)
    assert b["word"] == M.WORDS["b_no"] % 0.5 and b["s_b"] == pytest.approx(0.5)
    per = {rho: ((1e-3 * rho ** 0.05, 1e-3 * rho ** 0.15), (2e-2, 2e-2)) for rho in (1e2, 1e3, 1e4)}
    assert M.slope_b(per)["word"] == M.WORDS["b_undecided"]                       # the ends straddle 0.1
    assert M.slope_b({1e2: per[1e2], 1e3: per[1e3]})["word"] == M.WORDS["unread"]
    edge = {rho: ((1e-3 * rho ** 0.1, 1e-3 * rho ** 0.1), (2e-2, 2e-2)) for rho in (1e2, 1e3, 1e4)}
    assert M.slope_b(edge)["word"] == M.WORDS["b_ok"]                            # |s_b| = 0.1 is inside


def test_order_fine_side():
    r = _row(1e2)
    o = M.read_order(r, 1)
    assert set(o["ratios"]) == {C for C in M.CS if C * 1e2 <= 0.8 and C / 2 in M.CS}
    assert M.read_order(_row(1e6), 1)["word"] == M.WORDS["unread_fine"]


def test_3b_sides_and_opposite():
    r = _row(1e3)
    b = M.read_3b(r)
    q1 = b["rows"][1]["fails"]
    assert q1 and all(s == "i" for _, s, _ in q1)                                 # the 1st-order component at q = 1
    assert b["need"] != 1
    r["S"][(4, 0.25)] = 10 * r["S"][(4, 0.125)]                                  # ratio 10 > 4.4: marked, not used
    assert 0.25 in M.read_3b(r)["rows"][4]["opposite"]
    r = _row(1e3, finf=0.0)
    assert M.read_3b(r)["need"] == 1                                             # no 1st-order part: q = 1 enough
    assert M.side(0.25, 1e3, 1) == "i" and M.side(1 / 32, 1e3, 4) == "ii" and M.side(1 / 32, 10.0, 1) == "iii"
    r = _row(1e3, finf=1e3)
    assert M.read_3b(r)["need"] == "> 256"


def test_3a_and_cost_cp():
    r = _row(1e3)
    a = M.read_3a(r)
    for C in M.CE:
        q = a[C]
        lim = 1.1 * r["E"][(M.QS[-1], C)]                                       # E^(Q) = E^(256) (E 7534883908)
        assert r["E"][(q, C)] <= lim and all(r["E"][(p, C)] > lim for p in M.QS if p < q)
    e1 = {0.25: 5.0, 0.125: 1.0, 0.0625: 3.0, 0.03125: 1.0}                      # not monotone
    assert M.cost_cp(e1, 2.0) == 0.03125                                         # 1/16 fails: the coarsest with all finer ok
    assert M.cost_cp(e1, 0.5) is None
    assert M.cost_cp({0.25: 1.0, 0.125: 0.5}, 2.0) == 0.25


def test_qstar():
    q = M.qstar(1e3, 4e-3, 2e-2)
    assert q["q_star"] == pytest.approx(math.sqrt(1e3 * 4e-3 / (0.8 * 0.4 * 2e-2)))
    assert q["floor"] == pytest.approx(32 * 4e-3 / (0.4 * 2e-2))


def test_eps_b_line():
    eps = M.LINES["eps_b"]
    assert 4 * (3 + 2 * eps) / (3 + 4 * eps) >= 3.3 > 4 * (3 + 2 * 0.41) / (3 + 4 * 0.41)


def test_t1_t2_t5():
    r = _row(1e3)
    t = M.t1(r)
    assert t["E"] and t["f_inf"] and t["K2"]
    r["ref_dQ"] = 0.2 * min(r["E"][(q, C)] for q in M.QS for C in M.CE)
    assert not M.t1(r)["E"]
    r = _row(1e3)
    r["dQ"][M.CF[-1] / 2] = 1.0                                                  # 2^-9 counts for K2 (E2 uses C / 2)
    assert M.t1(r)["f_inf"] and not M.t1(r)["K2"]
    r = _row(1e3)
    assert not M.t2(r)["ok"]                                                     # no D_pi at the table's Q = 256
    r["t2_dpi"] = {C: v * C * 1.004 for C, v in zip(M.CE, M.T2_TABLE[1e3])}
    r["D_pi"] = {C: 1.0 for C in r["D_pi"]}                                      # the QREF values are not used by T2
    assert M.t2(r)["ok"]
    r["t2_dpi"] = {C: v * C * 1.006 for C, v in zip(M.CE, M.T2_TABLE[1e3])}
    assert not M.t2(r)["ok"] and M.t2(_row(1e4)) is None
    r["t5"][0.25] = 2e-12
    r["t5_ulp"] = {0.25: 1e-12, 0.03125: 1e-12}
    assert M.t5(r)["ok"]                                                          # roundline: 1e3 -> line 1e-9
    r["t5"][0.25] = 0.11 * M.RL.Line("matrix", ratio=1e3, n=32).value
    assert not M.t5(r)["ok"]                                                      # over 0.1 x the line (precheck)
    r6 = _row(1e6)
    r6["t5"] = {0.25: 1.3e-11, 0.03125: 1.8e-11}                                  # the measured roundoff at 1e6
    r6["t5_ulp"] = {0.25: 1e-11, 0.03125: 1e-11}
    assert M.t5(r6)["ok"] and M.t5(r6)["over_line"] < 0.1
    r6["t5_ulp"] = {0.25: 1e-11, 0.03125: 1e-11}                                 # the 1-ulp motion at 1e6
    assert M.t5(r6)["ok"]
    r6["t5_ulp"] = {0.25: 1e-14, 0.03125: 1e-11}                                 # 1.3e-11 > 100 x 1e-14 at 1/4
    t = M.t5(r6)
    assert not t["ok"] and any("1 ulp" in w and "0.25" in w and "q = 1 は形 P" in w for w in t["words"])
    r6["t5_ulp"] = {0.25: 1e-11, 0.03125: 1e-11}
    r6["t5s"] = {0.25: 1e-4, 0.03125: 1e-12}                                     # blind at 1/32: not ok, the word says so
    t = M.t5(r6)
    assert not t["ok"] and any(w.startswith("同一の証拠にならない（0.5") and "0.03125" in w for w in t["words"])
    r6["t5s"] = {0.25: 1e-4, 0.03125: 1e-4}
    r6["t5s_pi2"] = {0.25: 1e-3, 0.03125: 5 * M.RL.Line("matrix", ratio=1e6, n=32).value}
    t = M.t5(r6)
    assert t["ok"] and any("弱い" in w and "0.03125" in w for w in t["words"])   # weak is a word, not a failure


def test_read_all_unread_ref():
    rs = [_row(rho) for rho in (1e2, 1e3, 1e4)]
    rs[1]["ref_dQ"] = 1.0
    out = M.read_all(rs)
    assert out["1000_m4"]["E"] == M.WORDS["unread_ref"] and out["1000_m4"]["cost_choice"] == M.WORDS["unread_ref"]
    assert isinstance(out["100_m4"]["f_inf"], dict) and out["b"]["n"] == 3
    assert "この配置（N = 32・a = 0・m = 4）" in out["100_m4"]["scope"]


def test_check_dcode():
    d = tempfile.mkdtemp()
    try:
        for f in M.DFILES:
            open(os.path.join(d, f), "w").write("x")
        res = M.check_dcode(d)
        assert not any(ok for ok, _ in res.values())
        with pytest.raises(RuntimeError):
            M.load_d(d)
        os.remove(os.path.join(d, "_template.py"))
        assert M.check_dcode(d)["_template.py"] == (False, None)
    finally:
        shutil.rmtree(d)


def test_model_rows_fake_march():
    calls = []

    def march(rho, C, form, q=1):
        calls.append((form, q))
        base = np.zeros(128)
        base[0] = 1.0
        e = np.zeros(128)
        e[20] = 1.0
        if form == "P" or q == 1:
            return base + (2e-2 * C * C + 4e-3 * C) * e
        return base + (2e-2 * C * C + 4e-3 * C / q) * e
    r = M.Model(march, 1e3).rows()
    assert r["t5"][0.25] == 0.0 and ("Ppi", 1) in calls
    assert None in r["t6"]["ratios"] and not M.t6(r)["ok"]                        # zero columns: T6 cannot pass
    assert r["D_pi"][0.25] == pytest.approx(4e-3 * 0.25 * (1 - 1 / M.QREF))
    assert set(r["E"]) == {(q, C) for q in M.QS + (M.QREF,) for C in M.CE}
    assert set(r["dQ"]) == set(M.CF + (M.CF[-1] / 2,))


def test_load_d_restores_sys_path():
    """D's scripts insert the design checkout first on sys.path; load_d restores it (a failing load too)."""
    import sys
    before = list(sys.path)
    d = tempfile.mkdtemp()
    try:
        with pytest.raises(RuntimeError):
            M.load_d(d)
        assert sys.path == before
    finally:
        shutil.rmtree(d)
    real = os.environ.get("G2_DCODE", "")                                        # D's checks at the design commit, if given
    if real and os.path.isdir(real):
        M.load_d(real)
        assert sys.path == before


def test_regions_masks_and_far_word():
    mk = M.region_masks(32)
    assert [int(mk[g].sum()) for g in ("front", "back", "far")] == [5, 5, 17]
    assert list(np.where(mk["front"])[0]) == [11, 12, 13, 14, 15] and list(np.where(mk["back"])[0]) == [3, 4, 5, 6, 7]
    assert not any(mk["far"][4:13])                                              # the band (0-based 4 .. 12) is not far
    v = np.zeros(128)
    v[13] = 3.0                                                                  # u, block 0, column 13 (front)
    v[64 + 20] = 4.0                                                             # v, block 2, column 20 (far)
    g = M.regional(v)
    assert g["front"] == {"all": 3.0, "u": 3.0, "v": 0.0} and g["far"]["all"] == 4.0 and g["far"]["v"] == 4.0
    r = _row(1e3)
    k = (1, 0.25)
    r["reg"]["E2"][k] = {gg: {"all": 1.2, "u": 0.0, "v": 0.0} for gg in M.REGIONS}  # 20 % apart from E (1.0)
    out = M.read_regions(r)
    assert out["E"]["1_0.25"]["far"]["word"] == "読めない（基準に依る）" and "word" not in out["E"]["1_0.25"]["front"]
    assert out["E"]["4_0.25"]["far"]["spread"] == 0.0 and "word" not in out["E"]["4_0.25"]["far"]


def test_t6_t7():
    r = _row(1e3)
    assert M.t6(r)["ok"]
    r["t6"]["ratios"][2] = 1.03 * M.r_poisson(4)
    assert not M.t6(r)["ok"]
    assert abs(M.r_poisson(4) - 0.4734) < 1e-4 and abs(M.r_poisson(2) - 0.6786) < 1e-4

    class B:
        nc = 2

        def __init__(self, m):
            self.m = m

        def mass(self, k):
            return np.ones(4)

        def x0(self, ic):
            return np.arange(1.0, 5.0)
        Sb = np.eye(4)

    class Get:
        @staticmethod
        def get(n, rho, m, C):
            return B(m)

    class P129:
        P125 = Get
        _cache = {}

        @staticmethod
        def gmap(Bx, k, form, q, w):
            return np.eye(4) * (1.0 + 0.01 * Bx.m)

        @staticmethod
        def march(rho, C, form, q=1):                                            # D's: m = 4 only, the same loop
            Bx = Get.get(32, rho, 4, C)
            g = np.sqrt(Bx.mass(0)) * Bx.x0("L")
            n0 = float(np.linalg.norm(g))
            for k in range(Bx.nc):
                g = P129.gmap(Bx, k, form, q, None) @ g
            return Bx.Sb @ g / n0
    t = M.t7(P129)
    assert t["ok"] and t["same_bits"] and min(t["differ"]) > 1e-3


def test_store_reads_back(monkeypatch):
    """ratio_job keeps its result under the code key and a later call of the same code reads it back."""
    def march(rho, C, form, q=1):
        v = np.zeros(128)
        v[0], v[20] = 1.0, 2e-2 * C * C + 4e-3 * C / q
        return v

    class P129:
        pass
    P129.march = staticmethod(march)
    monkeypatch.setattr(M, "load_d", lambda d: (None, P129))
    monkeypatch.setattr(M, "march_p_mass_ulp", lambda P, m: (lambda rho, C: [march(rho, C, "P") * (1 + 1e-16)] * 5))
    monkeypatch.setattr(M, "code_key", lambda d: "k" * 64)
    d = tempfile.mkdtemp()
    try:
        r1 = M.ratio_job(("dcode", 1e3, 4, d))
        r2 = M.ratio_job(("dcode", 1e3, 4, d))
        assert r1["read_back"] is False and r2["read_back"] is True and r2["E"] == r1["E"] and r2["t8"]["ok"]
        assert os.listdir(d) == ["kkkkkkkkkkkkkkkk_1000_m4.pkl"]
        monkeypatch.setattr(M, "code_key", lambda d_: "j" * 64)                   # other code: not read
        assert M.ratio_job(("dcode", 1e3, 4, d))["read_back"] is False
        P129.march = staticmethod(lambda rho, C, form, q=1: march(rho, C, form, q) * (1 + 1e-15))   # T8: bits differ
        r4 = M.ratio_job(("dcode", 1e3, 4, d))
        assert r4["read_back"] is False                                          # the store was not used
    finally:
        shutil.rmtree(d)


def test_roundoff_lines_only_through_roundline():
    """6.1a (#482): the script compares no roundoff quantity with a hand-written number: LINES has no roundoff line,
    and t5 reads through roundline (a bare number as the line is refused by roundline.ok)."""
    assert not any(k.startswith("t5") for k in M.LINES)
    import inspect
    src = inspect.getsource(M.t5)
    assert "RL.Line(" in src and "RL.precheck(" in src and "RL.ok(" in src
    with pytest.raises(TypeError):
        M.RL.ok(1e-12, 1e-13)


def test_t9_shift_back_map():
    n = 32
    S = np.zeros((4 * n, 4 * n))
    for b in range(4):
        for i in range(n):
            S[b * n + i, b * n + (i + 1) % n] = 1.0                               # 482_74 shift_back, written as there

    class B:
        Sb = S

    class Get:
        @staticmethod
        def get(n_, rho, m, C):
            return B

    class P129:
        P125 = Get
    t = M.t9(P129)
    assert t["ok"] and t["map"]["0_0"] == [31] and t["map"]["2_4"] == [67]
    B.Sb = np.roll(np.eye(4 * n), 1, axis=0)                                     # the other way: not ok
    assert not M.t9(P129)["ok"]


def test_fixed_numbers_pinned():
    """E #609 7666699382 Minor: the numbers fixed before the run are pinned here (a change of the script's constants
    fails this test, not only the store's key)."""
    assert M.T6_K == (6, 7, 8, 9, 10) and (M.QREF, M.QCHK) == (1024, 4096) and M.T2_Q == 256
    assert M.LINES["t3"] == 0.1 and M.LINES["t1"] == 0.1 and M.LINES["t6"] == 0.02 and M.LINES["far_spread"] == 0.1
    assert M.LINES["ulp_factor"] == 100.0 and M.LINES["eps_b"] == 0.40 and M.LINES["s_b"] == 0.1
    assert M.QS == (1, 4, 16, 64, 256) and M.CS == tuple(2.0 ** -k for k in range(2, 11)) and M.CREF == 2.0 ** -10
    assert M.CONFIGS == ((1e2, 4), (1e3, 4), (1e4, 4), (1e5, 4), (1e6, 4), (1e3, 2), (1e5, 2))


def test_code_key_covers_d_files():
    """E #609 Minor: the store's key changes when any of D's seven files changes (and when the files are the same,
    it is the same)."""
    d = tempfile.mkdtemp()
    try:
        for f in M.DFILES:
            open(os.path.join(d, f), "w").write("x " + f)
        k0 = M.code_key(d)
        assert M.code_key(d) == k0
        for f in M.DFILES:
            p = os.path.join(d, f)
            old = open(p).read()
            open(p, "w").write(old + " ")
            assert M.code_key(d) != k0, f
            open(p, "w").write(old)
        assert M.code_key(d) == k0
    finally:
        shutil.rmtree(d)


def test_main_end_to_end_writes_record(monkeypatch):
    """main from the tool rows to the record files (the 12-13 run failed at json.dump of the T8 probe arrays): rows from
    the real Model.rows on a fake march, every file written and read back as JSON."""
    import json

    def march(rho, C, form, q=1):
        v = np.zeros(128)
        v[0] = 1.0
        v[20] = 2e-2 * C * C + 4e-3 * C / (1 if form == "P" else q)
        v[19] = 0.5 * v[20]
        return v

    rs = []
    for rho, m in M.CONFIGS:
        r = M.Model(march, rho, m, perturbed=lambda rho_, C: [march(rho_, C, "P") * (1 + 1e-16)] * 5).rows()
        r["E1_cost"] = {C: 1e-5 for C in M.CS if C >= M.LINES["cp_min"]}
        r.update(read_back=True, wall_s=1.0, cpu_s=1.0, t8={"ok": True, "points": [[0.25, 1]]})
        rs.append(r)
    info = {"T1": {M.ckey(r): M.t1(r) for r in rs}, "T5": {M.ckey(r): M.t5(r) for r in rs}}
    monkeypatch.setattr(M, "tools", lambda dcode, store=None, dmarch=None: ({"T1": False}, info, rs))
    monkeypatch.setattr(M, "load_d", lambda d: (None, None))
    monkeypatch.setattr(M, "cost_rows", lambda P129, choices: {k: {"word": "試験"} for k in choices})
    monkeypatch.setattr(M, "code_key", lambda d: "k" * 64)
    d = tempfile.mkdtemp()
    try:
        out = os.path.join(d, "out.json")
        assert M.main([os.path.join(d, "runs"), out, "--dcode", "x"]) == 0
        rec = json.load(open(out))
        assert set(rec) >= {"tools", "tools_info", "reads", "cost", "ladder", "disclosure", "note", "read_back"}
        assert rec["read_back"] == len(M.CONFIGS) and "b" in rec["reads"]
        files = sorted(os.listdir(os.path.join(d, "runs")))
        assert len(files) == len(M.CONFIGS)
        raw = json.load(open(os.path.join(d, "runs", files[0])))
        assert isinstance(raw["probe"]["0.25_1"], list) and len(raw["probe"]["0.25_1"]) == 128   # the arrays as lists
    finally:
        shutil.rmtree(d)
