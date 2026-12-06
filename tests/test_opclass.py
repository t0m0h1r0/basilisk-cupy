"""#422 record 12 rev. 2 (2): prototypes/opclass.py -- the spatial operator's class from its output, recorded from the
operators a run actually called, and the gate. E's mutants M1-M11 (#422 7449468995): M1-M5 and M8-M10 give INVALID /
確かめられない, M6 breaks the pinned table AND the symbol still refuses, M7 passes, M11 is a stated limit. The known
answers of the symbols first (E: the library's CCD = CCD, G1's D0 T = CD, the 2nd-order central, the explicit 4th order).
Mutants of the module's own lines fail these tests."""

import contextlib
import types

import numpy as np
import pytest

from prototypes import opclass as O

N = 64


# ---- operators used by the cases ----------------------------------------------------------------------------------
def _mats(sym1, sym2=None):
    """(D1, D2) periodic matrices with the given symbols (functions of theta, h = 1/n) -- the library's signature."""
    def f(n, h, lo, hi):
        t = 2 * np.pi * np.fft.fftfreq(n)
        F = np.fft.fft(np.eye(n), axis=0)
        Fi = np.fft.ifft(np.eye(n), axis=0)
        D1 = (Fi @ np.diag(sym1(t) / h) @ F).real
        D2 = (Fi @ np.diag((sym2(t) if sym2 else 0 * t) / h ** 2) @ F).real
        return D1, D2, None, None, None, None
    return f


central2 = _mats(lambda t: 1j * np.sin(t))
explicit4 = _mats(lambda t: 1j * (8 * np.sin(t) - np.sin(2 * t)) / 6)
pade4 = _mats(lambda t: 1.5j * np.sin(t) / (1 + 0.5 * np.cos(t)))


def _uncoupled_ccd(t):
    """Chu-Fan's CCD with the coupling terms B1, B2 set to 0 (M8): f' and f'' decouple."""
    return 2j * 15 / 16 * np.sin(t) / (1 + 2 * 7 / 16 * np.cos(t)), 3 * (2 * np.cos(t) - 2) / (1 - 0.25 * np.cos(t))


uncoupled = _mats(lambda t: _uncoupled_ccd(t)[0], lambda t: _uncoupled_ccd(t)[1])


def renamed(func, module, name):
    g = types.FunctionType(func.__code__, func.__globals__, name, func.__defaults__, func.__closure__)
    g.__module__, g.__qualname__ = module, name
    return g


def run_with(*funcs):
    """A run: the stage calls each function through opclass.call (as a stage does); the record from the trace."""
    with O.trace() as tr:
        for f in funcs:
            O.call(f, *((N, 1.0 / N, "periodic", "periodic") if f.__qualname__ != "symbols" else (N,)))
    return O.space_record(tr)


def lib_ccd():
    from basilisk_cupy.discretization import ccd
    return ccd.ccd_matrices


def g1_symbols():
    from prototypes.g1 import periodic as P
    return P.symbols


@contextlib.contextmanager
def ccd_coupling_zero_at_run_time():
    from basilisk_cupy.discretization import ccd
    saved = ccd.B1, ccd.B2
    ccd.B1 = ccd.B2 = 0.0
    clear = getattr(ccd.ccd_matrices, "cache_clear", lambda: None)
    clear()
    try:
        yield
    finally:
        ccd.B1, ccd.B2 = saved
        clear()


# ---- the known answers first (E) ----------------------------------------------------------------------------------
def check_known_answers():
    assert O.classify(O._ccd_adapter(lib_ccd(), N)) == ("CCD", "CCD")
    assert O.classify(O._g1_adapter(g1_symbols(), N)) == ("CD", "CD:staggered-pade4")
    assert O.classify(O._ccd_adapter(central2, N)) == ("基準", "基準:central2")
    assert O.classify(O._ccd_adapter(pade4, N)) == ("CD", "CD:collocated-pade4")
    assert O.classify(O._ccd_adapter(explicit4, N))[0] == "未知"          # explicit 4th: not a class of the table
    assert O.classify(O._ccd_adapter(uncoupled, N))[0] == "未知"          # M8's operator: leading error theta^3
    t = 2 * np.pi * np.arange(1, 4) / 64                                 # the reference is 6th order: halving
    e1 = [np.abs(O._ccd_ref(x)[0] / x - 1) for x in (t, t / 2)]          # theta divides the error by about 64
    e2 = [np.abs(O._ccd_ref(x)[1] / x ** 2 - 1) for x in (t, t / 2)]
    assert np.all(np.abs(e1[0] / e1[1] / 64 - 1) < 0.05) and np.all(np.abs(e2[0] / e2[1] / 64 - 1) < 0.05)

    def shift(f):
        return f * (1 + np.arange(N) / N), None
    assert O.classify(shift)[0] == "未知"                                   # not translation-invariant
    c = O._ccd_adapter(central2, N)

    def nonuniform(f):                                         # the central difference at j = 0, scaled elsewhere
        d1, _ = c(f)
        return d1 * (1 + np.arange(N) / N), None
    assert O.classify(nonuniform) == ("未知", "一様でない")
    lib = O._ccd_adapter(lib_ccd(), N)
    assert O.classify(lambda f: (lib(f)[0], None))[0] == "CCD の消去形"      # f' only: not CCD


def test_known_answers():
    check_known_answers()


# ---- E's M1-M11 -----------------------------------------------------------------------------------------------------
def check_mutants_m():
    # M7 (the control): the library's CCD, called by the run -> OK
    rec = run_with(lib_ccd())
    assert O.gate_space(rec, "CCD")[0] == "OK" and rec["space_class"] == "CCD"
    # M1: G1's CD run, the record's class edited to CCD -> INVALID (derived again, not read)
    rec = run_with(g1_symbols())
    assert rec["space_class"] == "CD" and O.gate_space(rec, "CCD")[0] == "INVALID"
    rec_m1 = dict(rec, space_class="CCD")
    assert O.gate_space(rec_m1, "CCD")[0] == "INVALID"
    # M2: named ccd_d1 (a new module), content the 2nd-order central -> not in the table
    rec = run_with(renamed(central2, "prototypes.somewhere", "ccd_d1"))
    assert rec["space_class"].startswith("確かめられない") and O.gate_space(rec, "CCD")[0] != "OK"
    #     and named exactly as the library's CCD, content the central difference -> the symbol and the hash refuse
    rec = run_with(renamed(central2, "basilisk_cupy.discretization.ccd", "ccd_matrices"))
    assert rec["space_ops"][0]["symbol"] == "基準" and rec["space_ops"][0]["table"] != "OK"
    assert not rec["space_class"] == "CCD"
    # M3: the fields removed -> 確かめられない
    for k in ("space_class", "space_ops", "space_scope"):
        r = run_with(lib_ccd())
        del r[k]
        assert O.gate_space(r, "CCD")[0] == "確かめられない", k
    # M4: a module not in the table -> 確かめられない
    rec = run_with(renamed(pade4, "prototypes.newmodule", "operator"))
    assert rec["space_ops"][0]["table"] == "表に無い" and rec["space_class"].startswith("確かめられない")
    # M5: the class CCD, the called operator G1's CD module -> INVALID
    rec = dict(run_with(g1_symbols()), space_class="CCD")
    assert O.gate_space(rec, "CCD")[0] == "INVALID"
    # M6: the table's G1 row rewritten to CCD (hash kept) -> the symbol still refuses (and test_table_pinned fails)
    saved = dict(O.TABLE)
    try:
        O.TABLE["prototypes.g1.periodic:symbols"] = ("CCD",) + saved["prototypes.g1.periodic:symbols"][1:]
        rec = run_with(g1_symbols())
        assert rec["space_class"] != "CCD" and O.gate_space(rec, "CCD")[0] != "OK"
    finally:
        O.TABLE.clear()
        O.TABLE.update(saved)
    # M8: the CCD with its coupling coefficients 0 in the code (a new source: another hash) -> refused
    rec = run_with(renamed(uncoupled, "basilisk_cupy.discretization.ccd", "ccd_matrices"))
    assert rec["space_ops"][0]["symbol"] == "未知" and rec["space_class"] != "CCD"
    # M9: the library's CCD with B1 = B2 = 0 at run time (name, file and hash unchanged) -> refused
    with ccd_coupling_zero_at_run_time():
        rec = run_with(lib_ccd())
    assert rec["space_ops"][0]["symbol"] == "未知" and rec["space_class"] != "CCD"
    assert O.gate_space(rec, "CCD")[0] == "INVALID"            # the gate derives CCD again now: the record disagrees
    assert rec["space_ops"][0]["table"].startswith("類が表と違う")         # same hash, another symbol
    # a copy of the library's CCD (same symbol) under its name but from another file -> the hash refuses
    lib = lib_ccd()

    def copy(n, h, lo, hi):
        return lib(n, h, lo, hi)
    rec = run_with(renamed(copy, "basilisk_cupy.discretization.ccd", "ccd_matrices"))
    assert rec["space_ops"][0]["symbol"] == "CCD" and rec["space_ops"][0]["table"] == "hash が表と違う"
    assert rec["space_class"] != "CCD"
    # M10: the label differs from what the stage calls -> the record holds what was CALLED

    class Stage:
        label = staticmethod(lib_ccd())                         # the name tag (never called)

        def step(self):
            return O.call(g1_symbols(), N)                      # the operator actually called
    with O.trace() as tr:
        Stage().step()
    rec = O.space_record(tr)
    assert [o["op"] for o in rec["space_ops"]] == ["prototypes.g1.periodic:symbols"]
    assert O.gate_space(rec, "CCD")[0] == "INVALID"

    class Bypass:
        def step(self):
            return g1_symbols()(N)                              # not through call(): nothing recorded
    with O.trace() as tr:
        Bypass().step()
    rec = O.space_record(tr)
    assert rec["space_class"].startswith("確かめられない") and O.gate_space(rec, "CCD")[0] != "OK"
    # mixed: CCD and CD called in one run -> not CCD
    rec = run_with(lib_ccd(), g1_symbols())
    assert rec["space_class"].startswith("混成") and O.gate_space(rec, "CCD")[0] == "INVALID"
    # M11: the limit stated in the record and the module text
    assert "周期・一様" in rec["space_scope"] and "壁" in rec["space_scope"]
    assert "a CCD interior with CD / explicit end rows passes this gate" in O.__doc__


def test_mutants_m():
    check_mutants_m()


def test_table_pinned():
    """M6 / E's 7th: the table changes only with C / E approval -- written here again."""
    assert {k: v[:2] for k, v in O.TABLE.items()} == {
        "basilisk_cupy.discretization.ccd:ccd_matrices":
            ("CCD", "6151833206026ac4a9e8cdb902e052d51bd8a9d7e027566e116919741be9ecfb"),
        "prototypes.g1.periodic:symbols":
            ("CD", "0a462dea456bcac53890ea491b38cc97463a3ba66536312d33fe44a4c48a1578"),
    }
    assert O.TABLE["basilisk_cupy.discretization.ccd:ccd_matrices"][2] is O._ccd_adapter
    assert O.TABLE["prototypes.g1.periodic:symbols"][2] is O._g1_adapter
    assert O.TOL == 1e-9 and O.N_PROBE == 64


# ---- mutants of the module's own lines ----------------------------------------------------------------------------
MUTANTS = [
    ("d2 not required", "        if s2 is not None and _match(s2, R[\"d2\"]) == \"CCD\":", "        if True:"),
    ("uniform ignored", "    if not uniform:\n        return \"未知\"", "    if False:\n        return \"未知\""),
    ("table ignored", "    bad = [o for o in ops if o[\"table\"] != \"OK\"]", "    bad = []"),
    ("hash ignored", "\"OK\" if (row[1] == sha and row[0] == sym)", "\"OK\" if (row[0] == sym)"),
    ("class vs table ignored", "\"OK\" if (row[1] == sha and row[0] == sym)", "\"OK\" if (row[1] == sha)"),
    ("not derived again", "    if again != scheme[\"space_class\"]:", "    if False:"),
    ("need ignored", "    if again != need:", "    if False:"),
    ("fields not required", "    if not all(k in scheme for k in (\"space_class\", \"space_ops\", \"space_scope\")):",
     "    if False:"),
    ("empty trace allowed", "    if not ops:\n        return \"確かめられない", "    if not ops:\n        return \"CCD\"\n        return \"確かめられない"),
    ("mixed read as one", "    return classes.pop() if len(classes) == 1 else", "    return classes.pop() if True else"),
    ("loose tolerance", "TOL = 1e-9", "TOL = 1e-1"),
    ("CCD coupling in the reference", "a1, A1, b1, be2, A2, b2 = 7.0 / 16.0, 15.0 / 16.0, 1.0 / 16.0,",
     "a1, A1, b1, be2, A2, b2 = 7.0 / 16.0, 15.0 / 16.0, 0.0,"),
    ("CD named as CCD", "\"CD:staggered-pade4\":", "\"CCD:staggered-pade4\":"),
    ("call not traced", "    for tr in _ACTIVE:\n        tr.add(func)", "    for tr in []:\n        tr.add(func)"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(O.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("opclass_mut")
    mod.__file__ = O.__file__
    exec(compile(src.replace(old, new), "opclass_mut", "exec"), mod.__dict__)
    mod.TABLE = {k: (v[0], v[1], getattr(mod, v[2].__name__)) for k, v in mod.TABLE.items()}
    for k in list(vars(O)):
        if not k.startswith("__") and k in mod.__dict__:
            monkeypatch.setattr(O, k, mod.__dict__[k])
    failed = False
    for fn in (check_known_answers, check_mutants_m, test_table_pinned):
        try:
            fn()
        except Exception:                                      # noqa: BLE001 -- a wrong result or a crash
            failed = True
    assert failed, name
