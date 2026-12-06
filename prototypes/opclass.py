"""#422 record 12, revision 2, (2) (F; E 7449425297 / 7449468995 M1-M11, C 7449437331): the class of the SPATIAL
OPERATOR a run called, derived from the operator's OUTPUT, never declared; the record in the dossier and the gate.

How a run records it (M10: the object probed is the object called)
    with opclass.trace() as tr:          # the run
        ... opclass.call(op, *args) ...  # every spatial operator the stage uses goes through call()
    scheme.update(opclass.space_record(tr))
space_record classifies EACH distinct function called (by probing that very object through its adapter) and writes
    space_class   CCD / CCD の消去形 / CD / 基準 / 未知, or 確かめられない（...）; CCD only if every called operator is CCD
    space_ops     [{op, symbol, match, module_sha, table}] per called function
    space_scope   the range of the check (M11): 周期・一様・1 つの向きの記号の照合
A run that called nothing through call() records 確かめられない（呼んだ作用素の記録が無い）.

The gate (gate_space): the fields must be there (M3); the class is DERIVED AGAIN from the named functions (imported
by module and qualified name, probed through the table's adapter) and must equal the recorded one (M1, M5: a declared
or edited class is not read); then it must equal the class the plan row needs. Otherwise INVALID / 確かめられない.

Main check -- the symbol: the operator on the periodic modes exp(i theta j) (N = 64, h = 1/N, theta = 2 pi m / N, m =
1..31); the response over the mode is the symbol (a response not proportional to the mode: 未知). |symbol| h is compared
(1e-9 relative) with references written HERE from the formulas (a run-time change of the library's constants cannot
move them, M9):
  CCD       Chu-Fan's 6th-order CCD (7/16, 15/16, 1/16; -1/8, 3, -9/8): f' AND f'' from one coupled system, both
            outputs must match. d1 alone matching is "CCD の消去形" (the eliminated CCD is a wider CD; the coupled
            solve is seen only through the f'' output: C's limit (ii)).
  CD        the staggered 4th-order Pade (G1's D0 T) and the collocated 4th-order Pade.
  基準      the explicit 2nd order: central and MAC's staggered.
  未知      none (e.g. the CCD with its coupling set to 0: M8, M9).
Second check -- the table (E): module:qualname -> (class, SHA-256 of the source file, adapter). Not in the table:
確かめられない (M4, M2). Another hash or a class other than the symbol's: 確かめられない (M6, M8). Rows change only
with C / E approval (the test pins them). The symbol decides; the table only refuses.
Limits (M11; C 7449437331): periodic, uniform, one direction. Walls, end rows, interfaces and variable coefficients are
NOT seen: a CCD interior with CD / explicit end rows passes this gate. That is C's verdict line (the cited functions),
not this gate. An operator called outside call() is not seen either.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import inspect

import numpy as np

N_PROBE = 64
TOL = 1e-9
SCOPE = "周期・一様・1 つの向きの記号の照合（壁・端の行・界面・変係数は見ない）"


def _ccd_adapter(func, n):
    h = 1.0 / n

    def apply(f):
        D1, D2 = func(n, h, "periodic", "periodic")[:2]
        return D1 @ f, D2 @ f
    return apply


def _g1_adapter(func, n):
    def apply(f):
        S = func(n)
        sym = (S["Dx"] * S["Tx"])[:, 0]                      # G1's x operator D0 T (no f'' output)
        return np.fft.ifft(sym * np.fft.fft(f)), None
    return apply


# module:qualname -> (class, SHA-256 of the source file, adapter). Changes need C / E approval (the test pins them).
TABLE = {
    "basilisk_cupy.discretization.ccd:ccd_matrices":
        ("CCD", "6151833206026ac4a9e8cdb902e052d51bd8a9d7e027566e116919741be9ecfb", _ccd_adapter),
    "prototypes.g1.periodic:symbols":
        ("CD", "0a462dea456bcac53890ea491b38cc97463a3ba66536312d33fe44a4c48a1578", _g1_adapter),
}


def _ccd_ref(t):
    """|f'| h and |f''| h^2 of Chu-Fan's CCD for the mode exp(i t j) (h = 1): the 2 x 2 system solved per t."""
    a1, A1, b1, be2, A2, b2 = 7.0 / 16.0, 15.0 / 16.0, 1.0 / 16.0, -1.0 / 8.0, 3.0, -9.0 / 8.0
    out1, out2 = [], []
    for si, ci in zip(np.sin(t), np.cos(t)):
        M = np.array([[1 + 2 * a1 * ci, -2j * b1 * si], [-2j * b2 * si, 1 + 2 * be2 * ci]])
        x = np.linalg.solve(M, np.array([2j * A1 * si, A2 * (2 * ci - 2)]))
        out1.append(abs(x[0]))
        out2.append(abs(x[1]))
    return np.array(out1), np.array(out2)


def references(t):
    c1, c2 = _ccd_ref(t)
    return {"d1": {"CCD": c1,
                   "CD:staggered-pade4": 2 * np.sin(t / 2) / (1 - np.sin(t / 2) ** 2 / 6),
                   "CD:collocated-pade4": 1.5 * np.sin(t) / (1 + 0.5 * np.cos(t)),
                   "基準:central2": np.abs(np.sin(t)),
                   "基準:mac2": 2 * np.sin(t / 2)},
            "d2": {"CCD": c2}}


def _symbol(apply, n=N_PROBE):
    j, h = np.arange(n), 1.0 / n
    t = 2 * np.pi * np.arange(1, n // 2) / n
    s1, s2, uniform = [], [], True
    for ti in t:
        f = np.exp(1j * ti * j)
        d1, d2 = apply(f)
        d1 = np.asarray(d1, complex)
        k1 = d1[0] / f[0]
        uniform &= bool(np.abs(d1 - k1 * f).max() <= TOL * max(np.abs(d1).max(), 1e-300))
        s1.append(abs(k1) * h)
        if d2 is None:
            s2 = None
        elif s2 is not None:
            d2 = np.asarray(d2, complex)
            k2 = d2[0] / f[0]
            uniform &= bool(np.abs(d2 - k2 * f).max() <= TOL * max(np.abs(d2).max(), 1e-300))
            s2.append(abs(k2) * h * h)
    return t, np.array(s1), (None if s2 is None else np.array(s2)), uniform


def _match(s, refs):
    for name, r in refs.items():
        if np.abs(s - r).max() <= TOL * np.abs(r).max():
            return name
    return None


def classify(apply):
    """The class from the output only, and the matched reference."""
    t, s1, s2, uniform = _symbol(apply)
    if not uniform:
        return "未知", "一様でない"
    R = references(t)
    m1 = _match(s1, R["d1"])
    if m1 == "CCD":
        if s2 is not None and _match(s2, R["d2"]) == "CCD":
            return "CCD", "CCD"
        return "CCD の消去形", "CCD（f″ の出力が無いか合わない）"
    if m1 is None:
        return "未知", None
    return m1.split(":")[0], m1


def name_of(func):
    return "%s:%s" % (func.__module__, func.__qualname__)


def _source_sha(func):
    with open(inspect.getsourcefile(inspect.unwrap(func)), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def op_record(func):
    """One called function: its symbol class (probed through the table's adapter on THIS object) and the table's
    verdict. Not in the table: no adapter, not probed (確かめられない)."""
    name = name_of(func)
    row = TABLE.get(name)
    if row is None:
        return {"op": name, "symbol": None, "match": None, "module_sha": None, "table": "表に無い"}
    try:
        sym, match = classify(row[2](func, N_PROBE))
    except Exception as exc:                                  # noqa: BLE001 -- recorded: the probe failed
        sym, match = "未知", "呼べない：%s" % type(exc).__name__
    sha = _source_sha(func)
    table = "OK" if (row[1] == sha and row[0] == sym) else (
        "hash が表と違う" if row[1] != sha else "類が表と違う（表 %s、記号 %s）" % (row[0], sym))
    return {"op": name, "symbol": sym, "match": match, "module_sha": sha, "table": table}


def _class_of(ops):
    if not ops:
        return "確かめられない（呼んだ作用素の記録が無い）"
    bad = [o for o in ops if o["table"] != "OK"]
    if bad:
        return "確かめられない（%s：%s）" % (bad[0]["op"], bad[0]["table"])
    classes = {o["symbol"] for o in ops}
    return classes.pop() if len(classes) == 1 else "混成（%s）" % "・".join(sorted(classes))


class _Trace:
    def __init__(self):
        self.funcs = {}

    def add(self, func):
        self.funcs.setdefault(name_of(func), func)


_ACTIVE = []


@contextlib.contextmanager
def trace():
    tr = _Trace()
    _ACTIVE.append(tr)
    try:
        yield tr
    finally:
        _ACTIVE.remove(tr)


def call(func, *args, **kw):
    """Call a spatial operator and note it in the active traces (the object called is the object probed)."""
    for tr in _ACTIVE:
        tr.add(func)
    return func(*args, **kw)


def space_record(tr):
    ops = [op_record(f) for f in tr.funcs.values()]
    return {"space_class": _class_of(ops), "space_ops": ops, "space_scope": SCOPE}


def gate_space(scheme, need):
    """The run's spatial operator against the class its plan row needs: (status, reason). The recorded class is not
    read as such: it is derived again from the named functions and must agree (M1, M5)."""
    if not all(k in scheme for k in ("space_class", "space_ops", "space_scope")):
        return "確かめられない", "空間の作用素の欄が無い"
    funcs = []
    for o in scheme["space_ops"]:
        mod, _, qual = str(o.get("op", "")).partition(":")
        try:
            obj = importlib.import_module(mod)
            for part in qual.split("."):
                obj = getattr(obj, part)
        except (ImportError, AttributeError, ValueError):
            return "確かめられない", "記録の作用素 %s が見つからない" % o.get("op")
        funcs.append(obj)
    again = _class_of([op_record(f) for f in funcs])
    if again != scheme["space_class"]:
        return "INVALID", "記録の類 %s と、作用素からの再導出 %s が違う" % (scheme["space_class"], again)
    if again != need:
        return "INVALID", "要る類 %s、呼んだ作用素は %s" % (need, again)
    return "OK", "%s（%s）" % (again, scheme["space_scope"])
