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
    assert O.classify(*O._ccd_adapter(lib_ccd()(N, 1.0 / N, "periodic", "periodic"))) == ("CCD", "CCD")
    assert O.classify(*O._g1_adapter(g1_symbols()(N))) == ("CD", "CD:staggered-pade4")
    assert O.classify(*O._ccd_adapter(central2(N, 1.0 / N, "periodic", "periodic"))) == ("基準", "基準:central2")
    assert O.classify(*O._ccd_adapter(pade4(N, 1.0 / N, "periodic", "periodic"))) == ("CD", "CD:collocated-pade4")
    assert O.classify(*O._ccd_adapter(explicit4(N, 1.0 / N, "periodic", "periodic")))[0] == "未知"          # explicit 4th: not a class of the table
    assert O.classify(*O._ccd_adapter(uncoupled(N, 1.0 / N, "periodic", "periodic")))[0] == "未知"          # M8's operator: leading error theta^3
    t = 2 * np.pi * np.arange(1, 4) / 64                                 # the reference is 6th order: halving
    e1 = [np.abs(O._ccd_ref(x)[0] / x - 1) for x in (t, t / 2)]          # theta divides the error by about 64
    e2 = [np.abs(O._ccd_ref(x)[1] / x ** 2 - 1) for x in (t, t / 2)]
    assert np.all(np.abs(e1[0] / e1[1] / 64 - 1) < 0.05) and np.all(np.abs(e2[0] / e2[1] / 64 - 1) < 0.05)

    def shift(f):
        return f * (1 + np.arange(N) / N), None
    assert O.classify(shift)[0] == "未知"                                   # not translation-invariant
    c = O._ccd_adapter(central2(N, 1.0 / N, "periodic", "periodic"))[0]

    def nonuniform(f):                                         # the central difference at j = 0, scaled elsewhere
        d1, _ = c(f)
        return d1 * (1 + np.arange(N) / N), None
    assert O.classify(nonuniform) == ("未知", "一様でない")
    lib = O._ccd_adapter(lib_ccd()(N, 1.0 / N, "periodic", "periodic"))[0]
    assert O.classify(lambda f: (lib(f)[0], None))[0] == "CCD の消去形"      # f' only: not CCD


def test_known_answers():
    check_known_answers()


def _fft_op(T_of_theta, n=N):
    """The staggered D0 T of a T given on |theta| (a symbol operator: i n 2 sin(theta/2) T(|theta|))."""
    th = 2 * np.pi * np.fft.fftfreq(n)
    a = np.abs(th)
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(a > 0, T_of_theta(np.where(a > 0, a, 1.0)), 1.0)
    sym = 1j * n * 2 * np.sin(th / 2) * T

    def apply(f):
        return np.fft.ifft(sym * np.fft.fft(f)), None
    return apply


def check_t6():
    """G's spec (#145 7454529904) and D's #518 sec. 75.2: T6's known answers, its class, the counterexamples."""
    for t in (0.05, 0.1, 0.2, 0.39):
        ex = (t / 2) / np.sin(t / 2)
        r = (O._t6_ref(np.array([t]))[0] - ex) / ex / t ** 6
        assert 8.9e-5 <= r <= 9.2e-5, (t, r)
    th = 2 * np.pi * np.arange(1, N // 2) / N
    assert O._t6_ref(th).min() >= 1.0
    assert O.classify(_fft_op(O._t6_ref)) == ("CCD から導いた作用素", "CCD から導いた作用素:staggered-T6")
    assert O.classify(_fft_op(lambda t: (t / 2) / np.sin(t / 2)))[0] == "未知"          # exact: same to theta^4, not T6
    k2 = lambda t: O._ccd_ref(t)[1]                                                   # noqa: E731
    assert O.classify(_fft_op(lambda t: 1 + k2(t) / 24 + 7 * k2(t) ** 2 / 5760))[0] == "未知"   # D2 applied twice
    assert O.classify(_fft_op(lambda t: 1 + k2(t) / 24))[0] != "CCD から導いた作用素"            # T4 (CCD-derived)
    assert O.classify(*O._g1_adapter(g1_symbols()(N))) == ("CD", "CD:staggered-pade4")     # T4 of G1: unchanged


WALL_T6_TABLE = "tests/data/wall_t6_K10R10.json"      # D's main-form coefficients (#518 head 15e4eea, D 7456784210)
WALL_T6_SHA = "8d972221d19d959c3af37f376accdce95af3b8b4ddd1f3f4884031ff330d85e3"


def _wall_coeffs(K, R, n=256, J=70, nv=7):
    """Type-C coefficients solved here from #518 77.2 (index units, the min-norm solution from 0 / Hv = 1): the
    K = R = 5 known answer (D's 78.2: Hv 0.3488, 1.2263, 0.9558, 0.9123, 1.0758, 0.9811, 1.0000)."""
    import json
    from basilisk_cupy.discretization import ccd
    lib = ccd.ccd_matrices(n + 1, 1.0, "extrapolate", "extrapolate")
    D1, D2 = np.asarray(lib[0], float), np.asarray(lib[1], float)
    base = O._t6_wall_lib(D1, D2, 1.0)
    hc = np.ones(n)
    tab = json.load(open(WALL_T6_TABLE, encoding="utf-8"))["hc"]
    hc[:len(tab)] = tab
    c, L, I = np.arange(n) + 0.5, R + K, np.eye(n + 1)
    vecs = [(i, (I[r], D1[r], D2[r])[t]) for i in range(K) for r in range(R + 1) for t in range(3)]
    nu = len(vecs) + nv
    A, b = [], []
    for i in range(K):
        for k in range(4):
            w = (np.arange(n + 1) - c[i]) ** k
            a = np.zeros(nu)
            for q, (ii, v) in enumerate(vecs):
                if ii == i:
                    a[q] = v @ w
            A.append(a / L ** k)
            b.append(((hc[i] if k == 1 else 0.0) - base[i] @ w) / L ** k)
    for jj in range(J + 1):
        for k in range(4):
            w = (c - jj) ** k
            a = np.array([w[ii] * v[jj] for ii, v in vecs] + [0.0] * nv)
            t = -1.0 if (jj == 0 and k == 0) else 0.0
            if k == 1:
                if jj < nv:
                    a[len(vecs) + jj] = 1.0
                else:
                    t = -1.0
            A.append(a / max(L, jj) ** k)
            b.append((t - base[:, jj] @ w) / max(L, jj) ** k)
    A, b = np.array(A), np.array(b)
    x0 = np.r_[np.zeros(len(vecs)), np.ones(nv)]
    x = x0 + np.linalg.lstsq(A, b - A @ x0, rcond=1e-13)[0]
    co = x[:len(vecs)].reshape(K, R + 1, 3)
    return {"K": K, "R": R, "alpha": co[:, :, 0], "beta": co[:, :, 1], "gamma": co[:, :, 2], "hc": hc[:K],
            "hv": x[len(vecs):], "residual": float(np.abs(A @ x - b).max())}


def _t6_wall(N, co, delta=None, G_from_lib=False, lo="extrapolate", random=False, mirror=(-1.0, 1.0, -1.0), left=1.0):
    """A type-C wall T6 (#518 78.2) on N cells from coefficients ``co`` (left wall; the right one mirrored: -alpha,
    +beta, -gamma), weights Hc, Hv from ``co``. delta: added to the dimensionless D (rows x columns)."""
    from basilisk_cupy.discretization import ccd
    h, K, R = 1.0 / N, co["K"], co["R"]
    lib = ccd.ccd_matrices(N + 1, h, "extrapolate", "extrapolate")
    D1, D2 = np.asarray(lib[0], float), np.asarray(lib[1], float)
    base = O._t6_wall_lib(D1, D2, h)
    E, I = np.zeros_like(base), np.eye(N + 1)
    a, b, g = (np.asarray(co[k], float) for k in ("alpha", "beta", "gamma"))
    if random:
        rng = np.random.default_rng(0)
        a, b, g = (0.05 * rng.standard_normal(a.shape) for _ in range(3))
    for i in range(K):
        for r in range(R + 1):
            E[i] += left * (a[i, r] * I[r] + b[i, r] * h * D1[r] + g[i, r] * h * h * D2[r])
            E[N - 1 - i] += (mirror[0] * a[i, r] * I[N - r] + mirror[1] * b[i, r] * h * D1[N - r]
                             + mirror[2] * g[i, r] * h * h * D2[N - r])
    Dn = base + E + (0.0 if delta is None else delta)
    Hc, Hv = np.ones(N), np.ones(N + 1)
    Hc[:K], Hc[N - K:] = co["hc"], np.asarray(co["hc"])[::-1]
    nv = len(co["hv"])
    Hv[:nv], Hv[N + 1 - nv:] = co["hv"], np.asarray(co["hv"])[::-1]
    G = -(base / h).T / Hv[:, None] if G_from_lib else -(Dn / h).T / Hv[:, None]
    return {"D": Dn / h, "scale": 1.0 / h, "h": h, "Hc": Hc, "Hv": Hv, "G": G, "lib": lib,
            "lo": lo, "hi": "extrapolate", "K": K, "R": R}


def _hidden(N, rows, amp=1e-3):
    """s (x) v: a 4th difference over 5 rows times a 4th difference over 5 far columns -- every cubic row and column
    moment of #518 77.2 stays (invisible to the gate's check 5); only checks 2 / 3 can see it."""
    d = np.zeros((N, N + 1))
    s4 = np.array([1.0, -4.0, 6.0, -4.0, 1.0])
    j0 = (3 * N) // 4
    for q, i in enumerate(rows):
        d[i, j0:j0 + 5] = amp * s4[q] * s4
    return d


def check_t6_wall():
    """G #145 7456753279 + D 7456784210 (F): the wall T6 (type C) gate -- known answers, each check's own violation,
    the table dispatch."""
    import hashlib
    import inspect as _i
    import json
    W = "CCD から導いた作用素"
    with open(WALL_T6_TABLE, "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == WALL_T6_SHA
    main_ = {k: v for k, v in json.load(open(WALL_T6_TABLE, encoding="utf-8")).items()
             if k in ("K", "R", "alpha", "beta", "gamma", "hc", "hv")}
    narrow = _wall_coeffs(5, 5)
    assert narrow["residual"] < 1e-12 and np.allclose(narrow["hv"][:6], [0.3488, 1.2263, 0.9558, 0.9123, 1.0758, 0.9811],
                                                      atol=1e-4)
    for N, co in ((24, main_), (64, main_), (128, main_), (64, narrow), (128, narrow)):
        cls, why = O.classify_t6_wall(_t6_wall(N, co))
        assert cls == W and why.startswith(O.T6_WALL_LABEL), (N, co["K"], why)
    N = 64
    no_corr = dict(main_, alpha=np.zeros((10, 11)), beta=np.zeros((10, 11)), gamma=np.zeros((10, 11)))
    cases = {
        "5: the library's closure as it is": _t6_wall(N, no_corr),
        "5: random type-C coefficients": _t6_wall(N, main_, random=True),
        "3: an end-row correction out of the span": _t6_wall(N, main_, delta=_hidden(N, range(5))),
        "2: an interior change": _t6_wall(N, main_, delta=_hidden(N, range(30, 35))),
        "4: G not from D": _t6_wall(N, main_, G_from_lib=True),
        "1: the material is not the CCD with the declared closure": _t6_wall(N, main_, lo="dirichlet"),
        "3 loose: far out of the span": _t6_wall(N, main_, delta=_hidden(N, range(5), amp=1e3)),
        "5 right: the right wall not mirrored": _t6_wall(N, main_, mirror=(1.0, 1.0, 1.0)),
        "5 left: the left wall's correction reversed": _t6_wall(N, main_, left=-1.0),
    }
    r = _t6_wall(N, main_)
    r["R"] = 9                                                                       # declared R below the points used
    assert O.classify_t6_wall(r)[0] == "未知"
    for i in (1, N - 1):                                  # a wall-side Hv: only that wall's column moments see it
        r = _t6_wall(N, main_)
        r["Hv"] = r["Hv"].copy()
        r["Hv"][i] *= 1.01
        r["G"] = -r["D"].T / r["Hv"][:, None]
        assert O.classify_t6_wall(r)[0] == "未知", i
    for i, v in ((N // 2, -1.0), (N // 2, 2.0), (10, 0.5)):                       # D 7456859643: interior Hc
        r = _t6_wall(N, main_)
        r["Hc"] = r["Hc"].copy()
        r["Hc"][i] = v
        assert O.classify_t6_wall(r)[0] == "未知", (i, v)
    for name, r in cases.items():
        assert O.classify_t6_wall(r)[0] == "未知", name
    r = _t6_wall(N, main_)
    r["Hv"] = np.diag(r["Hv"])
    assert O.classify_t6_wall(r)[0] == "未知"                                       # weights not diagonal
    r = _t6_wall(N, dict(main_, hv=-np.asarray(main_["hv"])))
    assert O.classify_t6_wall(r)[0] == "未知"                                       # a weight not positive

    def wall_t6_probe(n):
        return _t6_wall(n, main_)
    name = O.name_of(wall_t6_probe)
    with open(_i.getsourcefile(wall_t6_probe), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    saved = dict(O.TABLE)
    try:
        O.TABLE[name] = (W, sha, O.T6_WALL)                  # the table dispatch: the adapter T6_WALL
        with O.trace() as tr:
            O.call(wall_t6_probe, 64)
        ops = O.space_record(tr)["space_ops"]
        assert [(o["symbol"], o["table"]) for o in ops] == [(W, "OK")], ops
    finally:
        O.TABLE.clear()
        O.TABLE.update(saved)


def check_t6_wall_parts():
    """E #572 7456881505 / 7456895573: each part of the wall gate on its own inputs (check 5 would otherwise hide
    the parts' own errors): the interior rows' range and its scale, the span's three components / mirror / rows /
    both walls, the weights, the cubic moment and its length L = R + K, the shape guard, the returned name."""
    from basilisk_cupy.discretization import ccd
    assert O.T6_WALL_LABEL == "CCD から導いた作用素:wall-T6-C" and O.T6_WALL == "classify_t6_wall"
    N, K, R = 48, 10, 10
    h = 1.0 / N
    lib = ccd.ccd_matrices(N + 1, h, "extrapolate", "extrapolate")
    D1, D2 = np.asarray(lib[0], float), np.asarray(lib[1], float)
    I = np.eye(N + 1)
    # interior rows: exactly K .. N - K - 1, scaled by big (not by E)
    for i, want in ((K - 1, 0.0), (K, 1e-6), (N - K - 1, 1e-6), (N - K, 0.0)):
        E = np.zeros((N, N + 1))
        E[i, N // 2] = 1e-6
        assert O._t6_wall_inner(E, K, 1.0) == want, (i, want)
    # span: a random type C with all three components on both walls is inside; each component / mirror / row alone
    rng = np.random.default_rng(3)
    E = np.zeros((N, N + 1))
    for i in range(K):
        for r in range(R + 1):
            a, b, g = rng.standard_normal(3)
            E[i] += a * I[r] + b * h * D1[r] + g * h * h * D2[r]
            a, b, g = rng.standard_normal(3)
            E[N - 1 - i] += a * I[N - r] + b * h * D1[N - r] + g * h * h * D2[N - r]
    assert O._t6_wall_span(E, D1, D2, h, K, R, 1.0) < 1e-12
    for comp in range(3):                                  # one component alone, at both walls
        E1 = np.zeros((N, N + 1))
        E1[0] = (I[R], h * D1[R], h * h * D2[R])[comp]
        E1[N - 1] = (I[N - R], h * D1[N - R], h * h * D2[N - R])[comp]
        assert O._t6_wall_span(E1, D1, D2, h, K, R, 1.0) < 1e-12, comp
    for i in (0, K - 1, N - K, N - 1):                     # a row out of the span, each end row alone
        E1 = np.zeros((N, N + 1))
        E1[i, N // 2] = 1.0
        assert O._t6_wall_span(E1, D1, D2, h, K, R, 1.0) > 0.1, i
    E1 = np.zeros((N, N + 1))
    E1[N - 1] = I[N - R - 1]                               # one point beyond the right wall's R + 1 points
    assert O._t6_wall_span(E1, D1, D2, h, K, R, 1.0) > 1e-3
    E1 = np.zeros((N, N + 1))
    E1[0] = I[R + 1]                                       # the same at the left wall
    assert O._t6_wall_span(E1, D1, D2, h, K, R, 1.0) > 1e-3
    B = np.array([v for r in range(R + 1) for v in (I[r], h * D1[r], h * h * D2[r])])
    S = np.linalg.svd(B, compute_uv=False)
    assert np.linalg.matrix_rank(B, tol=1e-12 * S[0]) == R + 3                         # G: rank R + 3
    # weights
    assert O._t6_wall_weights_ok(np.ones(N), np.ones(N + 1))
    for Hc, Hv in ((-np.ones(N), np.ones(N + 1)), (np.ones(N), -np.ones(N + 1))):
        assert not O._t6_wall_weights_ok(Hc, Hv)
    # the cubic moment alone, and its length L = R + K: s (rows, 4th difference) x v (columns, 3rd difference)
    s4, v3, amp = np.array([1.0, -4.0, 6.0, -4.0, 1.0]), np.array([-1.0, 3.0, -3.0, 1.0]), 1e-6
    d = np.zeros((N, N + 1))
    for q in range(5):
        d[K + q, 20:24] = amp * s4[q] * v3
    import json
    main_ = {k: v for k, v in json.load(open(WALL_T6_TABLE, encoding="utf-8")).items()
             if k in ("K", "R", "alpha", "beta", "gamma", "hc", "hv")}
    r = _t6_wall(N, main_)
    Dn = r["D"] / r["scale"]
    m0 = max(O._t6_wall_order3(Dn, r["Hc"], r["Hv"], K, R),
             O._t6_wall_order3(-Dn[::-1, ::-1], r["Hc"][::-1], r["Hv"][::-1], K, R))
    m = O._t6_wall_order3(Dn + d, r["Hc"], r["Hv"], K, R)
    want = 6.0 * amp * 6.0 / (R + K) ** 3                  # the 3rd difference of j^3 is 6; max |s| = 6
    assert m0 < 1e-13 and abs(m - want) < 1e-6 * want, (m0, m, want)
    # the shape guard: N < 2K + 1
    from basilisk_cupy.discretization import ccd as _c
    small = {"D": np.zeros((15, 16)), "scale": 1.0, "h": 1 / 15, "K": 10, "R": 10,
             "lib": _c.ccd_matrices(16, 1 / 15, "extrapolate", "extrapolate"), "lo": "extrapolate", "hi": "extrapolate",
             "Hc": np.ones(15), "Hv": np.ones(16), "G": np.zeros((16, 15))}
    assert O.classify_t6_wall(small) == ("未知", "形が違う")


def test_t6_wall_parts():
    check_t6_wall_parts()


def test_t6_wall():
    check_t6_wall()


def test_t6():
    check_t6()


def _interp_op(A_of_theta, n=N):
    """A staggered interpolation given by its amplitude on |theta|: symbol e^{i theta/2} A(|theta|), as a matrix."""
    th = 2 * np.pi * np.fft.fftfreq(n)
    sym = np.exp(1j * th / 2) * A_of_theta(np.abs(th))
    sym[n // 2] = sym[n // 2].real                    # the Nyquist mode of a real operator
    c = np.fft.ifft(sym).real
    a = np.arange(n)
    return c[(a[:, None] - a[None, :]) % n]


def check_iota6():
    """#145 F (before the steady advecting-field run; D's #518 79.1 / 79.5): iota6's known answer, its class through
    _interp_adapter, the real functions of prototypes/g1/ccd_stagger, and the counterexamples."""
    from prototypes.g1 import ccd_stagger as S
    for t in (0.05, 0.1, 0.2):
        r = (O._iota6_ref(np.array([t]))[0] - 1.0) / t ** 6
        assert -2.27e-5 <= r <= -2.17e-5, (t, r)
    k1 = lambda t: O._ccd_ref(t)[0]                                                    # noqa: E731
    k2 = lambda t: O._ccd_ref(t)[1]                                                    # noqa: E731
    six = lambda t: np.cos(t / 2) * (1 - k2(t) / 32) + (5 / 16) * k1(t) * np.sin(t / 2)  # noqa: E731
    assert O.classify(*O._interp_adapter(_interp_op(six))) == ("CCD から導いた作用素", "CCD から導いた作用素:staggered-iota6")
    assert O.classify(*O._interp_adapter(_interp_op(lambda t: np.cos(t / 2))))[0] == "未知"           # the plain average
    assert O.classify(*O._interp_adapter(_interp_op(lambda t: (9 * np.cos(t / 2) - np.cos(1.5 * t)) / 8)))[0] == "未知"  # 4th order
    assert O.classify(*O._interp_adapter(_interp_op(
        lambda t: np.cos(t / 2) * (1 - t ** 2 / 32) + (5 / 16) * t * np.sin(t / 2))))[0] == "未知"    # exact kappas
    assert O.classify(*O._interp_adapter(_interp_op(
        lambda t: np.cos(t / 2) * (1 - k2(t) / 32))))[0] == "未知"                                     # no f' term
    assert O.classify(*O._matrix_adapter(_interp_op(six)))[0] == "未知"          # an interpolation read as a derivative
    for f, m in ((S.delta_vc, "CCD から導いた作用素:staggered-T6"), (S.iota_c, "CCD から導いた作用素:staggered-iota6")):
        with O.trace() as tr:
            O.call(f, N)
        rec = O.space_record(tr)
        assert rec["space_operator_class"] == "CCD から導いた作用素", (f, rec)
        assert [(o["match"], o["table"]) for o in rec["space_ops"]] == [(m, "OK")]
    for n in (16, 32):                                 # the matrices are the ones of D's #518 79.1 (transpose pairs)
        th = 2 * np.pi * np.fft.fftfreq(n)
        _, c1, c2 = S.ccd_kappas(n)
        amp = np.cos(th / 2) * (1 - c2 / 32) + (5 / 16) * c1 * np.sin(th / 2)
        assert np.abs(np.fft.fft(S.iota_c(n)[:, 0]) - np.exp(1j * th / 2) * amp).max() <= 1e-12
        assert np.abs(np.abs(amp[1:n // 2]) - O._iota6_ref(th[1:n // 2])).max() <= 1e-12      # the gate's own reference
        sym = np.fft.fft(S.delta_vc(n)[:, 0])
        assert np.abs(sym - (np.exp(1j * th) - 1) * n * S.t6_symbol(n)).max() <= 1e-10 * n


def test_iota6():
    check_iota6()


def check_d2_and_string_adapters():
    """#145 F 7450042672: 2nd-derivative-only operators (no f' output) and the table's string adapters
    (prototypes.iface1d.forms): the Pade rows are CD, the flux rows 基準, the CCD rows CCD -- through call()."""
    from prototypes.iface1d import forms as IF
    t = 2 * np.pi * np.fft.fftfreq(N)

    def d2only(sym):
        def apply(f):
            return None, np.fft.ifft(sym * np.fft.fft(f)) * N ** 2
        return apply
    assert O.classify(d2only(-12 * (1 - np.cos(t)) / (5 + np.cos(t)))) == ("CD", "CD:pade2-4")
    assert O.classify(d2only(-2 * (1 - np.cos(t))))[0] == "基準"
    got = {}
    for fn in (IF.ccd_rows, IF.flux2_rows, IF.pade2_rows):
        with O.trace() as tr:
            O.call(fn, 80, 1 / 80)
        rec = O.space_record(tr)
        got[fn.__name__] = rec["space_operator_class"]
    assert got == {"ccd_rows": "CCD", "flux2_rows": "基準", "pade2_rows": "CD"}


def test_d2_and_string_adapters():
    check_d2_and_string_adapters()


def check_d2_branches():
    """E 7450396231 / 7450400242: the f''-only branch -- (1) the CCD's f'' alone is "CCD の消去形", never CCD;
    (2) no f' and no f'' output is 未知; (3) an f'' output not proportional to the mode is 未知（一様でない）
    (with or without f')."""
    c2 = O._ccd_adapter(lib_ccd()(N, 1.0 / N, "periodic", "periodic"))[0]
    assert O.classify(lambda f: (None, c2(f)[1])) == ("CCD の消去形", "CCD（f′ の出力が無い）")
    assert O.classify(lambda f: (None, None)) == ("未知", None)
    w = 1 + np.arange(N) / N

    def d2_nonuniform(f):
        return None, c2(f)[1] * w
    assert O.classify(d2_nonuniform) == ("未知", "一様でない")

    def d2_nonuniform_with_d1(f):
        d1, d2 = c2(f)
        return d1, d2 * w
    assert O.classify(d2_nonuniform_with_d1) == ("未知", "一様でない")


def test_d2_branches():
    check_d2_branches()


# ---- E's M1-M11 -----------------------------------------------------------------------------------------------------
def check_mutants_m():
    # M7 (the control): the library's CCD, called by the run -> OK
    rec = run_with(lib_ccd())
    assert O.gate_space(rec, "CCD")[0] == "OK" and rec["space_operator_class"] == "CCD"
    # M1: G1's CD run, the record's class edited to CCD -> INVALID (derived again, not read)
    rec = run_with(g1_symbols())
    assert rec["space_operator_class"] == "CD" and O.gate_space(rec, "CCD")[0] == "INVALID"
    rec_m1 = dict(rec, space_operator_class="CCD")
    assert O.gate_space(rec_m1, "CCD")[0] == "INVALID"
    # M2: named ccd_d1 (a new module), content the 2nd-order central -> not in the table
    rec = run_with(renamed(central2, "prototypes.somewhere", "ccd_d1"))
    assert rec["space_operator_class"].startswith("確かめられない") and O.gate_space(rec, "CCD")[0] != "OK"
    #     and named exactly as the library's CCD, content the central difference -> the symbol and the hash refuse
    rec = run_with(renamed(central2, "basilisk_cupy.discretization.ccd", "ccd_matrices"))
    assert rec["space_ops"][0]["symbol"] == "基準" and rec["space_ops"][0]["table"] != "OK"
    assert not rec["space_operator_class"] == "CCD"
    # M3: the fields removed -> 確かめられない
    for k in ("space_operator_class", "space_ops", "space_scope"):
        r = run_with(lib_ccd())
        del r[k]
        assert O.gate_space(r, "CCD")[0] == "確かめられない", k
    # M4: a module not in the table -> 確かめられない
    rec = run_with(renamed(pade4, "prototypes.newmodule", "operator"))
    assert rec["space_ops"][0]["table"] == "表に無い" and rec["space_operator_class"].startswith("確かめられない")
    # M5: the class CCD, the called operator G1's CD module -> INVALID
    rec = dict(run_with(g1_symbols()), space_operator_class="CCD")
    assert O.gate_space(rec, "CCD")[0] == "INVALID"
    # M6: the table's G1 row rewritten to CCD (hash kept) -> the symbol still refuses (and test_table_pinned fails)
    saved = dict(O.TABLE)
    try:
        O.TABLE["prototypes.g1.periodic:symbols"] = ("CCD",) + saved["prototypes.g1.periodic:symbols"][1:]
        rec = run_with(g1_symbols())
        assert rec["space_operator_class"] != "CCD" and O.gate_space(rec, "CCD")[0] != "OK"
    finally:
        O.TABLE.clear()
        O.TABLE.update(saved)
    # M8: the CCD with its coupling coefficients 0 in the code (a new source: another hash) -> refused
    rec = run_with(renamed(uncoupled, "basilisk_cupy.discretization.ccd", "ccd_matrices"))
    assert rec["space_ops"][0]["symbol"] == "未知" and rec["space_operator_class"] != "CCD"
    # M9: the library's CCD with B1 = B2 = 0 at run time (name, file and hash unchanged) -> refused. The library's
    # ccd_matrices is cached: ccd_coupling_zero_at_run_time clears the cache so the run really uses the changed
    # operator (E minor 4); the probe reads what the call returned, so a cached true CCD would be recorded as CCD
    with ccd_coupling_zero_at_run_time():
        rec = run_with(lib_ccd())
    assert rec["space_ops"][0]["symbol"] == "未知" and rec["space_operator_class"] != "CCD"
    assert O.gate_space(rec, "CCD")[0] == "INVALID"            # the gate derives CCD again now: the record disagrees
    assert rec["space_ops"][0]["table"].startswith("類が表と違う")         # same hash, another symbol
    # a copy of the library's CCD (same symbol) under its name but from another file -> the hash refuses
    lib = lib_ccd()

    def copy(n, h, lo, hi):
        return lib(n, h, lo, hi)
    rec = run_with(renamed(copy, "basilisk_cupy.discretization.ccd", "ccd_matrices"))
    assert rec["space_ops"][0]["symbol"] == "CCD" and rec["space_ops"][0]["table"] == "hash が表と違う"
    assert rec["space_operator_class"] != "CCD"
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
    assert rec["space_operator_class"].startswith("確かめられない") and O.gate_space(rec, "CCD")[0] != "OK"
    # mixed: CCD and CD called in one run -> not CCD
    rec = run_with(lib_ccd(), g1_symbols())
    assert rec["space_operator_class"].startswith("混成") and O.gate_space(rec, "CCD")[0] == "INVALID"
    # M11: the limit stated in the record and the module text
    assert "周期・一様" in rec["space_scope"] and "壁" in rec["space_scope"]
    assert "a CCD interior with CD / explicit end rows passes this gate" in O.__doc__


def test_mutants_m():
    check_mutants_m()


def check_review_cases():
    """C 7449550824 (important) and E 7449545305 (minor 1, 3, 4, 5)."""
    from basilisk_cupy.discretization import ccd
    # C: the cache filled with the true CCD at N = 64, then the coupling set to 0 and the run at N = 128 (a cache
    # miss: the changed operator), the constants put back before the record is read -> the record is what the run
    # used (probed at the call), not the restored CCD
    ccd.ccd_matrices(64, 1 / 64, "periodic", "periodic")
    with ccd_coupling_zero_at_run_time():
        with O.trace() as tr:
            O.call(lib_ccd(), 128, 1 / 128, "periodic", "periodic")
    rec = O.space_record(tr)
    assert rec["space_ops"][0]["symbol"] == "未知" and rec["space_ops"][0]["args"][0] == 128
    assert O.gate_space(rec, "CCD")[0] != "OK"
    # E (a): an operator that differs from CCD only at high wavenumbers (m >= 20) -> 未知
    D1, D2 = lib_ccd()(N, 1 / N, "periodic", "periodic")[:2]
    m = np.abs(np.fft.fftfreq(N) * N)
    filt = np.where(m >= 20, 1 + 1e-3, 1.0)
    F, Fi = np.fft.fft(np.eye(N), axis=0), np.fft.ifft(np.eye(N), axis=0)
    D1f = (Fi @ np.diag(filt) @ F @ D1).real

    def high(n, h, lo, hi):
        return D1f, D2, None, None, None, None
    assert O.classify(*O._ccd_adapter(high(N, 1 / N, "periodic", "periodic")))[0] == "未知"
    # E (b): a probe that fails (a wrong return) -> 未知（呼べない）, never a class
    rec = run_with(renamed(lambda n, h, lo, hi: "garbage", "basilisk_cupy.discretization.ccd", "ccd_matrices"))
    assert rec["space_ops"][0]["symbol"] == "未知" and rec["space_ops"][0]["match"].startswith("呼べない")
    # E (c): two functions with the same first letter (and one function with two argument sets) are all recorded
    a = renamed(central2, "prototypes.somewhere", "cd_a")
    b = renamed(pade4, "prototypes.somewhere", "cd_b")
    rec = run_with(a, b)
    assert [o["op"] for o in rec["space_ops"]] == ["prototypes.somewhere:cd_a", "prototypes.somewhere:cd_b"]
    with O.trace() as tr:
        O.call(lib_ccd(), 32, 1 / 32, "periodic", "periodic")
        O.call(lib_ccd(), 64, 1 / 64, "periodic", "periodic")
    assert [o["args"][0] for o in O.space_record(tr)["space_ops"]] == [32, 64]
    # E (3): the arguments are recorded; a wall call of the library CCD is read as the closed CCD (F, #145)
    with O.trace() as tr:
        O.call(lib_ccd(), N, 1 / N, "dirichlet", "dirichlet")
    rec = O.space_record(tr)
    assert rec["space_ops"][0]["args"][2:] == ["dirichlet", "dirichlet"]
    assert rec["space_ops"][0]["match"] == "CCD（片側の閉じ方つき）"           # F's decision (#145): closed CCD read
    assert O.gate_space(rec, "CCD")[0] == "OK"
    # E (5): 確かめられない is not OK
    assert O.gate_space({}, "CCD") == ("確かめられない", "空間の作用素の欄が無い")
    # F 7449585946 3 (a): the gate's output carries the gate's code SHA-256 and the head (40 hex)
    import hashlib
    rec = run_with(lib_ccd())
    out = O.gate_output(rec, "CCD", "a" * 40)
    with open(O.__file__, "rb") as fh:
        assert out["gate_sha256"] == hashlib.sha256(fh.read()).hexdigest()
    assert out["head"] == "a" * 40 and out["space_operator_class"] == "CCD" and out["status"] == "OK"
    out = O.gate_output(run_with(g1_symbols()), "CCD", "b" * 40)
    assert out["space_operator_class"] == "INVALID" and out["status"] == "INVALID"
    for bad in ("a" * 39, "A" * 40, "a" * 41):
        with pytest.raises(ValueError):
            O.gate_output(rec, "CCD", bad)


def test_review_cases():
    check_review_cases()


def check_review_cases_2():
    """E 7449649622: call() refuses keyword arguments (they would be passed unrecorded); sizes other than 64 are
    probed at their own size (N = 32 and 128: the CCD passes, G1 is CD); the gate's output carries space_ops with
    module_sha (E 7449625663 important 2)."""
    lib0 = lib_ccd()

    def with_default(n, h, lo, hi="periodic"):              # a keyword dropped would still run (unrecorded)
        return lib0(n, h, lo, hi)
    with pytest.raises(TypeError):
        with O.trace():
            O.call(with_default, 32, 1 / 32, "periodic", hi="periodic")
    for n in (32, 128):
        with O.trace() as tr:
            O.call(lib_ccd(), n, 1 / n, "periodic", "periodic")
        rec = O.space_record(tr)
        assert rec["space_operator_class"] == "CCD" and rec["space_ops"][0]["args"][0] == n
        assert O.gate_space(rec, "CCD")[0] == "OK"
        with O.trace() as tr:
            O.call(g1_symbols(), n)
        rec = O.space_record(tr)
        assert rec["space_operator_class"] == "CD" and O.gate_space(rec, "CD")[0] == "OK"
    # the CCD at N = 64 only, the central difference otherwise: called at 32 -> refused
    lib = lib_ccd()

    def only64(n, h, lo, hi):
        return lib(n, h, lo, hi) if n == 64 else central2(n, h, lo, hi)
    with O.trace() as tr:
        O.call(renamed(only64, "basilisk_cupy.discretization.ccd", "ccd_matrices"), 32, 1 / 32, "periodic", "periodic")
    assert O.space_record(tr)["space_ops"][0]["symbol"] == "基準"
    import hashlib
    import inspect as _i
    out = O.gate_output(run_with(lib_ccd()), "CCD", "c" * 40)
    with open(_i.getsourcefile(_i.unwrap(lib_ccd())), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    assert [(o["op"], o["module_sha"]) for o in out["space_ops"]] == [("basilisk_cupy.discretization.ccd:ccd_matrices", sha)]


def test_review_cases_2():
    check_review_cases_2()


def test_table_pinned():
    """M6 / E's 7th: the table changes only with C / E approval -- written here again."""
    assert {k: v[:2] for k, v in O.TABLE.items()} == {
        "basilisk_cupy.discretization.ccd:ccd_matrices":
            ("CCD", "6151833206026ac4a9e8cdb902e052d51bd8a9d7e027566e116919741be9ecfb"),
        "prototypes.g1.periodic:symbols":
            ("CD", "0a462dea456bcac53890ea491b38cc97463a3ba66536312d33fe44a4c48a1578"),
        "prototypes.iface1d.forms:ccd_rows": ("CCD", "e0521b8f240c71d0a244dca2c501bbeaa5e7c19fab667dd787c0b9df9f89a5ab"),
        "prototypes.iface1d.forms:flux2_rows": ("基準", "e0521b8f240c71d0a244dca2c501bbeaa5e7c19fab667dd787c0b9df9f89a5ab"),
        "prototypes.iface1d.forms:pade2_rows": ("CD", "e0521b8f240c71d0a244dca2c501bbeaa5e7c19fab667dd787c0b9df9f89a5ab"),
        "prototypes.g1.ccd_periodic:symbols_t6": ("CCD から導いた作用素", "793fe871f39509361e582f580e390fca33bf18259ba8166f31be37a27cd6b539"),
        "prototypes.g1.wall_t6:wall_pair_c10": ("CCD から導いた作用素", "4fb0a83fae6231b8a57bf7910143ec53d673c623ddc920046e0faddc6d579c37"),
        "prototypes.g1.ccd_stagger:delta_vc": ("CCD から導いた作用素", "fce7f6859d660fb259b70571794306639f7ee3f82c792ae5f919edb07b13879e"),
        "prototypes.g1.ccd_stagger:iota_c": ("CCD から導いた作用素", "fce7f6859d660fb259b70571794306639f7ee3f82c792ae5f919edb07b13879e"),
        "prototypes.g1.cd_stagger:delta_vc": ("CD", "fe7daf6255f869dc1a3116cb7ad0ab6448149bffa987652b1bcc3b75d81489cd"),
        "prototypes.g1.cd_stagger:iota_c": ("CD", "fe7daf6255f869dc1a3116cb7ad0ab6448149bffa987652b1bcc3b75d81489cd"),
        "prototypes.g1.cd_stagger:d2": ("CD", "fe7daf6255f869dc1a3116cb7ad0ab6448149bffa987652b1bcc3b75d81489cd"),
    }
    assert O.TABLE["prototypes.g1.cd_stagger:delta_vc"][2] is O._matrix_adapter
    assert O.TABLE["prototypes.g1.cd_stagger:iota_c"][2] is O._interp_adapter
    assert O.TABLE["prototypes.g1.cd_stagger:d2"][2] is O._matrix_d2_adapter
    assert O.TABLE["prototypes.g1.ccd_stagger:delta_vc"][2] is O._matrix_adapter
    assert O.TABLE["prototypes.g1.ccd_stagger:iota_c"][2] is O._interp_adapter
    assert O.TABLE["prototypes.g1.ccd_periodic:symbols_t6"][2] is O._g1_adapter
    assert O.TABLE["prototypes.g1.wall_t6:wall_pair_c10"][2] == O.T6_WALL
    assert O.TABLE["basilisk_cupy.discretization.ccd:ccd_matrices"][2] is O._ccd_adapter
    assert O.TABLE["prototypes.g1.periodic:symbols"][2] is O._g1_adapter
    assert O.TOL == 1e-9 and O.N_PROBE == 64


# ---- mutants of the module's own lines ----------------------------------------------------------------------------
MUTANTS = [
    ("wall: interior check dropped", "    if inner > TOL:\n        return \"未知\", \"内部の行が", "    if False:\n        return \"未知\", \"内部の行が"),
    ("wall: span to R + 1", "        pts = [r if side == 0 else N - r for r in range(R + 1)]", "        pts = [r if side == 0 else N - r for r in range(R + 2)]"),
    ("wall: material check dropped", "    if cls != \"CCD\":\n        return \"未知\", \"材料が", "    if False:\n        return \"未知\", \"材料が"),
    ("wall: pair check dropped", "    if G.shape != gref.shape or gerr > TOL:", "    if False:"),
    ("wall: named CCD", "    return \"CCD から導いた作用素\", \"%s（K = %d", "    return \"CCD\", \"%s（K = %d"),
    ("wall: TOL loose", "    if worst > TOL:\n        return \"未知\", \"端の行が CCD", "    if worst > 1.0:\n        return \"未知\", \"端の行が CCD"),
    ("wall: order-3 check dropped", "    if o3 > TOL:", "    if False:"),
    ("wall: interior rows' Hc not checked", "        rows = ((j[None, :] - c[:, None]) ** k * Dn).sum(axis=1)\n        want = Hc if k == 1 else np.zeros(N)",
     "        rows = ((j[None, :] - c[:K, None]) ** k * Dn[:K]).sum(axis=1)\n        want = Hc[:K] if k == 1 else np.zeros(K)"),
    ("wall: left wall not checked", "    o3 = max(_t6_wall_order3(Dn, Hc, Hv, K, R),", "    o3 = max(0.0,"),
    ("wall: right wall not checked", "             _t6_wall_order3(-Dn[::-1, ::-1], Hc[::-1], Hv[::-1], K, R))", "             0.0)"),
    # E #572 7456881505 (the strings follow the parts' functions). Not here, equivalent on the gate's inputs:
    # "span drops D1" / "span drops D2" ({e_r, D1[r]} and {e_r, D2[r]} already span the same rank-(R + 3) space) and
    # "svd cut loose 1e-3" (the kept singular values are >= 2e-3 of the largest, the rest <= 1e-17; N = 48, R = 10)
    ("E inner skips first row", "    return float(np.abs(E[K:N - K]).max()) / big if", "    return float(np.abs(E[K + 1:N - K]).max()) / big if"),
    ("E inner skips last row", "    return float(np.abs(E[K:N - K]).max()) / big if", "    return float(np.abs(E[K:N - K - 1]).max()) / big if"),
    ("E inner norm by E", "    return float(np.abs(E[K:N - K]).max()) / big if", "    return float(np.abs(E[K:N - K]).max()) / max(float(np.abs(E).max()), 1e-300) if"),
    ("E svd cut none", "        P = U[:, S > 1e-12 * S[0]]", "        P = U[:, S > 0]"),
    ("E mirror pts N-r-1", "        pts = [r if side == 0 else N - r for r in range(R + 1)]", "        pts = [r if side == 0 else N - r - 1 for r in range(R + 1)]"),
    ("E span drops e_r", "(I[r], h * D1[r], h * h * D2[r])])\n        U, S", "(h * D1[r], h * h * D2[r])])\n        U, S"),
    ("E right rows skip one", "        for i in (range(K) if side == 0 else range(N - K, N)):", "        for i in (range(K) if side == 0 else range(N - K + 1, N)):"),
    ("E left rows skip one", "        for i in (range(K) if side == 0 else range(N - K, N)):", "        for i in (range(1, K) if side == 0 else range(N - K, N)):"),
    ("E only left side", "    for side in (0, 1):\n        pts", "    for side in (0,):\n        pts"),
    ("E positivity Hv only", "    return bool(np.all(Hv > 0) and np.all(Hc > 0))", "    return bool(np.all(Hv > 0))"),
    ("E positivity Hc only", "    return bool(np.all(Hv > 0) and np.all(Hc > 0))", "    return bool(np.all(Hc > 0))"),
    ("E order3 k range 3", "    for k in range(4):\n        rows =", "    for k in range(3):\n        rows ="),
    ("E order3 L = R", "    L = R + K\n", "    L = R\n"),
    ("E shape guard N < K", "if D.shape != (N, N + 1) or N < 2 * K + 1:", "if D.shape != (N, N + 1) or N < K:"),
    ("E label changed", "T6_WALL_LABEL = \"CCD から導いた作用素:wall-T6-C\"", "T6_WALL_LABEL = \"CCD から導いた作用素:wall-T6-X\""),
    ("wall: dispatch dropped", "        elif row[2] == T6_WALL:", "        elif False:"),
    ("d2 not required", "        if s2 is not None and _match(s2, R[\"d2\"]) == \"CCD\":", "        if True:"),
    ("uniform ignored", "    if not uniform:\n        return \"未知\"", "    if False:\n        return \"未知\""),
    ("table ignored", "    bad = [o for o in ops if o[\"table\"] != \"OK\"]", "    bad = []"),
    ("hash ignored", "\"OK\" if (row[1] == sha and row[0] == sym)", "\"OK\" if (row[0] == sym)"),
    ("class vs table ignored", "\"OK\" if (row[1] == sha and row[0] == sym)", "\"OK\" if (row[1] == sha)"),
    ("not derived again", "    if again != scheme[\"space_operator_class\"]:", "    if False:"),
    ("need ignored", "    if again != need:", "    if False:"),
    ("fields not required", "    if not all(k in scheme for k in (\"space_operator_class\", \"space_ops\", \"space_scope\")):",
     "    if False:"),
    ("empty trace allowed", "    if not ops:\n        return \"確かめられない", "    if not ops:\n        return \"CCD\"\n        return \"確かめられない"),
    ("mixed read as one", "    return classes.pop() if len(classes) == 1 else", "    return classes.pop() if True else"),
    ("loose tolerance", "TOL = 1e-9", "TOL = 1e-1"),
    ("CCD coupling in the reference", "a1, A1, b1, be2, A2, b2 = 7.0 / 16.0, 15.0 / 16.0, 1.0 / 16.0,",
     "a1, A1, b1, be2, A2, b2 = 7.0 / 16.0, 15.0 / 16.0, 0.0,"),
    ("CD named as CCD", "\"CD:staggered-pade4\":", "\"CCD:staggered-pade4\":"),
    ("modes m = 1 only (E a)", "    t = 2 * np.pi * np.arange(1, n // 2) / n", "    t = 2 * np.pi * np.arange(1, 2) / n"),
    ("probe failure as CD (E b)", "        sym, match = \"未知\", \"呼べない：%s\" % type(exc).__name__",
     "        sym, match = \"CD\", \"呼べない：%s\" % type(exc).__name__"),
    ("dedupe by first letter (E c)", "        key = (name_of(func), repr(args))", "        key = name_of(func)[:1]"),
    ("args not recorded", "\"op\": name, \"args\": list(args), \"symbol\": sym,", "\"op\": name, \"args\": [], \"symbol\": sym,"),
    ("gate re-call cached", "            result = inspect.unwrap(obj)(*args)", "            result = obj(64, 1 / 64, \"periodic\", \"periodic\")"),
    ("head not checked", "    if not re.fullmatch(r\"[0-9a-f]{40}\", str(head)):", "    if False:"),
    ("gate sha of another file", "    with open(__file__, \"rb\") as fh:\n        code", "    with open(inspect.__file__, \"rb\") as fh:\n        code"),
    ("keywords dropped (E 1)", "    if kw:\n        raise TypeError", "    if False:\n        raise TypeError"),
    ("size fixed at 64 (E 2)", "            apply, n = adapter(result)\n", "            apply, n = adapter(result)\n            n = 64\n"),
    ("d2-only CCD read as CCD (E 1)", "            return \"CCD の消去形\", \"CCD（f′ の出力が無い）\"", "            return \"CCD\", \"CCD\""),
    ("no output read as CD (E 2)", "        if s2 is None:\n            return \"未知\", None\n        m2", "        if s2 is None:\n            return \"CD\", None\n        m2"),
    ("d2 uniformity off (E 3)", "            uniform &= bool(np.abs(d2 - k2 * f).max() <= TOL * max(np.abs(d2).max(), 1e-300))",
     "            pass"),
    ("d2-only read as d1", "        if d1 is None:                                 # a 2nd-derivative operator only",
     "        if False:                                      # a 2nd-derivative operator only"),
    ("string adapter not resolved", "        if isinstance(adapter, str):", "        if False:"),
    ("ops not in the output", "\"head\": head, \"space_ops\": ops, \"space_scope\": SCOPE}", "\"head\": head, \"space_ops\": [], \"space_scope\": SCOPE}"),
    ("call not traced", "    for tr in _ACTIVE:\n        tr.add(func, args, result)", "    for tr in []:\n        tr.add(func, args, result)"),
    ("T6 coefficient 7/16", "    return 15.0 / 8.0 - (7.0 / 16.0) * k1 *", "    return 15.0 / 8.0 - (7.0 / 17.0) * k1 *"),
    ("T6 cot as 2/theta", "k1 * np.cos(t / 2) / np.sin(t / 2) - k2 / 32.0", "k1 * 2.0 / t - k2 / 32.0"),
    ("T6 kappa2 as theta^2", "np.sin(t / 2) - k2 / 32.0", "np.sin(t / 2) - t ** 2 / 32.0"),
    ("T6 named CCD", "\"CCD から導いた作用素:staggered-T6\": 2 * np.sin", "\"CCD:staggered-T6\": 2 * np.sin"),
    ("T6 row removed", "                   \"CCD から導いた作用素:staggered-T6\": 2 * np.sin(t / 2) * _t6_ref(t),\n", ""),
    ("iota 5/16", "+ (5.0 / 16.0) * k1 * np.sin(t / 2))", "+ (5.0 / 17.0) * k1 * np.sin(t / 2))"),
    ("iota k2 as t^2", "np.cos(t / 2) * (1.0 - k2 / 32.0)", "np.cos(t / 2) * (1.0 - t ** 2 / 32.0)"),
    ("iota k1 as t", "+ (5.0 / 16.0) * k1 * np.sin(t / 2))", "+ (5.0 / 16.0) * t * np.sin(t / 2))"),
    ("iota named CCD", "\"CCD から導いた作用素:staggered-iota6\": _iota6_ref(t)", "\"CCD:staggered-iota6\": _iota6_ref(t)"),
    ("iota row removed", "                   \"CCD から導いた作用素:staggered-iota6\": _iota6_ref(t),\n", ""),
    ("interp adapter without n", "        return n * (M @ f), None", "        return M @ f, None"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, monkeypatch):
    src = open(O.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("opclass_mut")
    mod.__file__ = O.__file__
    exec(compile(src.replace(old, new), "opclass_mut", "exec"), mod.__dict__)
    for k in list(vars(O)):
        if not k.startswith("__") and k in mod.__dict__:
            monkeypatch.setattr(O, k, mod.__dict__[k])
    failed = False
    for fn in (check_known_answers, check_mutants_m, test_table_pinned, check_review_cases, check_review_cases_2,
               check_d2_and_string_adapters, check_d2_branches, check_t6, check_t6_wall, check_t6_wall_parts,
               check_iota6):
        try:
            fn()
        except (Exception, pytest.fail.Exception):             # noqa: BLE001 -- a wrong result or a crash
            failed = True
    assert failed, name


# ---- the output's fixed bytes and its head (#544 F 7449821192) ----------------------------------------------------
def _copy_in_repo(tmp_path):
    """A git repository holding a copy of opclass.py (committed); the copy imported as a module."""
    import importlib.util
    import shutil
    import subprocess
    r = tmp_path / "repo"
    (r / "prototypes").mkdir(parents=True)
    shutil.copy(O.__file__, r / "prototypes" / "opclass.py")
    g = ["git", "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false", "-C", str(r)]
    subprocess.run(g[:-2] + ["init", "-q", str(r)], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "c"], check=True)
    head = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True).stdout.strip()
    spec = importlib.util.spec_from_file_location("opclass_copy", r / "prototypes" / "opclass.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return r, head, mod


def test_output_bytes_fixed():
    rec = run_with(lib_ccd())
    out = O.gate_output(rec, "CCD", "d" * 40)
    shuffled = dict(reversed(list(out.items())))
    b = O.dumps(out)
    assert b == O.dumps(shuffled) and b.endswith(b"\n") and b.count(b"\n") > 3
    assert "周期・一様".encode("utf-8") in b                     # not escaped
    assert O.dumps(O.gate_output(rec, "CCD", "d" * 40)) == b      # the same run: the same bytes
    assert out["space_scope"] == O.SCOPE


def test_head_is_the_commit_the_gate_ran_at(tmp_path, monkeypatch, capsys):
    import hashlib
    import json
    r, head, mod = _copy_in_repo(tmp_path)
    assert mod.run_head(str(r)) == head
    scheme = run_with(lib_ccd())
    (tmp_path / "scheme.json").write_text(json.dumps(scheme), encoding="utf-8")
    monkeypatch.chdir(r)
    capsys.readouterr()
    assert mod.main([str(tmp_path / "scheme.json"), "CCD", str(tmp_path / "out.json")]) == 0
    data = (tmp_path / "out.json").read_bytes()
    assert capsys.readouterr().out.strip() == hashlib.sha256(data).hexdigest()   # E: the printed SHA-256 = the file's
    out = json.loads(data)
    assert out["head"] == head and out["space_operator_class"] == "CCD" and data == mod.dumps(out)
    assert out["gate_sha256"] == hashlib.sha256((r / "prototypes" / "opclass.py").read_bytes()).hexdigest()
    with open(r / "prototypes" / "opclass.py", "a") as fh:      # the gate's code changed after the commit
        fh.write("\n# changed\n")
    with pytest.raises(RuntimeError):
        mod.run_head(str(r))
    assert mod.main([str(tmp_path / "scheme.json"), "CCD"]) == 2
    import subprocess
    subprocess.run(["git", "-C", str(r), "checkout", "-q", "--", "prototypes/opclass.py"], check=True)
    assert mod.run_head(str(r)) == head
    (r / "other.py").write_text("x = 1\n")                     # another tracked file changed (E minor 1)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t", "-C", str(r), "add", "other.py"], check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t", "-C", str(r), "commit", "-qm", "o"], check=True)
    head2 = mod.run_head(str(r))
    (r / "other.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError):
        mod.run_head(str(r))
    (r / "untracked.txt").write_text("u")                      # untracked files do not stop it
    (r / "other.py").write_text("x = 1\n")
    assert mod.run_head(str(r)) == head2
    _untracked_gate_refused(mod, tmp_path)
    with pytest.raises(RuntimeError):                          # not a repository: RuntimeError (E 2)
        mod.run_head(str(tmp_path / "nogit_dir_that_is_empty"))


def _printed_sha_matches(mod, r, tmp_path, monkeypatch):
    """The CLI's printed SHA-256 is the output file's (E 7449978145); a tracked change elsewhere stops run_head."""
    import contextlib
    import hashlib
    import io
    import json
    import subprocess
    (tmp_path / "s2.json").write_text(json.dumps(run_with(lib_ccd())), encoding="utf-8")
    monkeypatch.chdir(r)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert mod.main([str(tmp_path / "s2.json"), "CCD", str(tmp_path / "o2.json")]) == 0
    assert buf.getvalue().strip() == hashlib.sha256((tmp_path / "o2.json").read_bytes()).hexdigest()
    (r / "t.py").write_text("a = 1\n")
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t", "-C", str(r), "add", "t.py"], check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t", "-C", str(r), "commit", "-qm", "t"], check=True)
    (r / "t.py").write_text("a = 2\n")
    with pytest.raises(RuntimeError):
        mod.run_head(str(r))


OUT_MUTANTS = [
    ("keys not sorted", "json.dumps(out, sort_keys=True, indent=1", "json.dumps(out, sort_keys=False, indent=1"),
    ("escaped", "ensure_ascii=False) + \"\\n\").encode", "ensure_ascii=True) + \"\\n\").encode"),
    ("dirty gate allowed", "    if rel.returncode != 0 or _git(cwd, \"diff\", \"--quiet\", \"HEAD\", \"--\", __file__).returncode != 0:",
     "    if False:"),
    ("printed SHA-256 of other bytes", "    print(hashlib.sha256(data).hexdigest())", "    print(hashlib.sha256(data + b\"x\").hexdigest())"),
    ("tracked changes allowed", "    if st.returncode != 0 or st.stdout.strip():", "    if False:"),
    ("scope dropped", "\"head\": head, \"space_ops\": ops, \"space_scope\": SCOPE}", "\"head\": head, \"space_ops\": ops}"),
]


@pytest.mark.parametrize("name,old,new", OUT_MUTANTS)
def test_output_mutants_fail(name, old, new, tmp_path, monkeypatch):
    src = open(O.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    r, head, _ = _copy_in_repo(tmp_path)
    mutated = src.replace(old, new)
    (r / "prototypes" / "opclass.py").write_text(mutated, encoding="utf-8")
    import subprocess
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t", "-C", str(r), "commit", "-qam", "m"], check=True)
    import importlib.util
    spec = importlib.util.spec_from_file_location("opclass_om", r / "prototypes" / "opclass.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(O, "dumps", mod.dumps)
    monkeypatch.setattr(O, "gate_output", mod.gate_output)
    monkeypatch.setattr(O, "_gate", mod._gate)
    failed = False
    for fn in (test_output_bytes_fixed, lambda: _printed_sha_matches(mod, r, tmp_path, monkeypatch),
               lambda: _head_dirty_refused(mod, r, tmp_path, monkeypatch)):
        try:
            fn()
        except (Exception, pytest.fail.Exception):              # noqa: BLE001
            failed = True
    assert failed, name


def _head_dirty_refused(mod, r, tmp_path, monkeypatch):
    """The second half of test_head_is_the_commit_the_gate_ran_at on a given copy (for the mutants)."""
    _untracked_gate_refused(mod, tmp_path)
    with open(r / "prototypes" / "opclass.py", "a") as fh:
        fh.write("\n# changed\n")
    with pytest.raises(RuntimeError):
        mod.run_head(str(r))


def _untracked_gate_refused(mod, tmp_path):
    """A repository where the gate's code is NOT tracked (another file committed): run_head refuses."""
    import shutil
    import subprocess
    u = tmp_path / "untracked_repo"
    (u / "prototypes").mkdir(parents=True)
    g = ["git", "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false", "-C", str(u)]
    subprocess.run(["git", "init", "-q", str(u)], check=True)
    (u / "x.txt").write_text("x")
    subprocess.run(g + ["add", "x.txt"], check=True)
    subprocess.run(g + ["commit", "-qm", "c"], check=True)
    shutil.copy(mod.__file__, u / "prototypes" / "opclass.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("opclass_untracked", u / "prototypes" / "opclass.py")
    m2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m2)
    with pytest.raises(RuntimeError):
        m2.run_head(str(u))


# ---- the library's CCD with closures (F's decision on #145, model (d)) --------------------------------------------
def check_closed():
    from basilisk_cupy.discretization import ccd
    n, h = 40, 1.0 / 40
    for lo, hi in (("extrapolate", "extrapolate"), ("dirichlet", "neumann"), ("neumann", "dirichlet"),
                   ("dirichlet", "dirichlet")):
        assert O.classify_ccd_closed(ccd.ccd_matrices(n, h, lo, hi), n, h, lo, hi) == ("CCD", "CCD（片側の閉じ方つき）")
    good = [np.array(x, float) for x in ccd.ccd_matrices(n, h, "extrapolate", "extrapolate")]

    def tampered(i, fn):
        r = [x.copy() for x in good]
        fn(r[i])
        return O.classify_ccd_closed(r, n, h, "extrapolate", "extrapolate")
    assert tampered(1, lambda D2: D2.__setitem__((20, 21), D2[20, 21] * (1 + 1e-6)))[1].startswith("内部の行")
    assert tampered(0, lambda D1: D1.__setitem__((0, 1), D1[0, 1] * (1 + 1e-6)))[1].startswith("内部の行") or \
        tampered(0, lambda D1: D1.__setitem__((0, 1), D1[0, 1] * (1 + 1e-6)))[0] == "未知"
    # the end row: the closure of another kind under the claimed kind
    dn = ccd.ccd_matrices(n, h, "dirichlet", "dirichlet")
    assert O.classify_ccd_closed(dn, n, h, "extrapolate", "extrapolate")[1].startswith("端の行")
    assert O.classify_ccd_closed(dn, n, h, "neumann", "neumann")[1].startswith("端の行")
    # a datum column changed in the middle (the interior's datum rows must be 0 there)
    r = [np.array(x, float).copy() for x in dn]
    r[2][20] += 1e-3 * np.abs(r[2]).max()
    assert O.classify_ccd_closed(r, n, h, "dirichlet", "dirichlet")[1].startswith("内部の行")
    # the coupling set to 0 at run time (B1 = B2 = 0): the interior fails
    saved = ccd.B1, ccd.B2
    clear = getattr(ccd.ccd_matrices, "cache_clear", lambda: None)
    try:
        ccd.B1 = ccd.B2 = 0.0
        clear()
        r0 = ccd.ccd_matrices(n, h, "extrapolate", "extrapolate")
    finally:
        ccd.B1, ccd.B2 = saved
        clear()
    assert O.classify_ccd_closed(r0, n, h, "extrapolate", "extrapolate")[1].startswith("内部の行")
    # through call(): the record and the gate
    with O.trace() as tr:
        O.call(ccd.ccd_matrices, 30, 1 / 30, "extrapolate", "extrapolate")
    rec = O.space_record(tr)
    assert rec["space_operator_class"] == "CCD" and O.gate_space(rec, "CCD")[0] == "OK"
    assert rec["space_ops"][0]["match"] == "CCD（片側の閉じ方つき）"


def test_closed():
    check_closed()


CLOSED_MUTANTS = [
    ("interior check off", "    if worst > TOL:\n        return \"未知\", \"内部の行", "    if False:\n        return \"未知\", \"内部の行"),
    ("end check off", "            if err > TOL:\n                return \"未知\", \"端の行", "            if False:\n                return \"未知\", \"端の行"),
    ("coupling constant 0", "\"b1\": 1.0 / 16.0,", "\"b1\": 0.0,"),
    ("interior datum not checked", "                    np.abs(q1).max() * h / scale, np.abs(q2).max() * h * h / scale)",
     "                    0.0)"),
    ("wall reference read at run time (C)", "    CCD_WALL = _WALL\n", "    from basilisk_cupy.discretization.ccd_coefficients import CCD_WALL\n"),
    ("interior r1 off (E)", "        worst = max(worst, np.abs(r1).max() * h / scale, np.abs(r2).max() * h * h / scale,",
     "        worst = max(worst, np.abs(r2).max() * h * h / scale,"),
    ("interior r2 off (E)", "        worst = max(worst, np.abs(r1).max() * h / scale, np.abs(r2).max() * h * h / scale,",
     "        worst = max(worst, np.abs(r1).max() * h / scale,"),
    ("skip node 1 (E)", "    for k in range(1, n - 1):\n        r1 =", "    for k in range(2, n - 1):\n        r1 ="),
    ("skip node n-2 (E)", "    for k in range(1, n - 1):\n        r1 =", "    for k in range(1, n - 2):\n        r1 ="),
    ("lower end only (E)", "    for side, kind in ((1, lo), (-1, hi)):", "    for side, kind in ((1, lo),):"),
    ("upper end only (E)", "    for side, kind in ((1, lo), (-1, hi)):", "    for side, kind in ((-1, hi),):"),
    ("unknown kind ignored (E)", "        if kind not in CCD_WALL:\n            return", "        if False:\n            return"),
    ("row II only (E)", "        for main, label in ((1, \"I\"), (2, \"II\")):", "        for main, label in ((2, \"II\"),):"),
    ("end datum compare off (E)", "err = max(np.abs(lhs_op - rhs).max(), np.abs(lhs_dat - dat).max())", "err = np.abs(lhs_op - rhs).max()"),
    ("shape check off (E)", "    if D1.shape != (n, n) or D2.shape != (n, n):", "    if False:"),
    ("closed path off", "        if name == CCD_LIB and len(args) >= 4 and (args[2], args[3]) != (\"periodic\", \"periodic\"):",
     "        if False:"),
]


@pytest.mark.parametrize("name,old,new", CLOSED_MUTANTS)
def test_closed_mutants_fail(name, old, new, monkeypatch):
    src = open(O.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = types.ModuleType("opclass_cl_mut")
    mod.__file__ = O.__file__
    exec(compile(src.replace(old, new), "opclass_cl_mut", "exec"), mod.__dict__)
    for k in list(vars(O)):
        if not k.startswith("__") and k in mod.__dict__:
            monkeypatch.setattr(O, k, mod.__dict__[k])
    failed = False
    for fn in (check_closed, check_wall_runtime_change, check_one_at_a_time):
        try:
            fn()
        except (Exception, pytest.fail.Exception):          # noqa: BLE001
            failed = True
    assert failed, name


def test_wall_copy_pinned():
    """C on #551: the gate's end-row constants equal the library's CCD_WALL file (as written, not at run time)."""
    import importlib.util
    from basilisk_cupy.discretization import ccd_coefficients as CC
    spec = importlib.util.spec_from_file_location("ccd_coefficients_file", CC.__file__)   # the file, fresh
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    W = fresh.CCD_WALL
    for kind, rows in O._WALL.items():
        for label, r in rows.items():
            w = W[kind][label]
            assert tuple(r["terms"]) == tuple(w["terms"]), (kind, label)
            assert np.allclose(r["implicit"], [float(v) for v in w["implicit"]], rtol=0, atol=1e-15), (kind, label)
            assert np.allclose(r["explicit"], [float(v) for v in w["explicit"]], rtol=0, atol=1e-15), (kind, label)


def check_wall_runtime_change():
    """C on #551: CCD_WALL's extrapolate row II explicit set to 0 at run time -> the library's matrix changes; the gate,
    whose reference is its own copy, refuses (end rows)."""
    from basilisk_cupy.discretization import ccd
    row = ccd.CCD_WALL["extrapolate"]["II"]                  # the dict the library's ccd_matrices reads
    saved = row["explicit"]
    clear = getattr(ccd.ccd_matrices, "cache_clear", lambda: None)
    try:
        row["explicit"] = tuple(0 * v for v in saved)
        clear()
        with O.trace() as tr:
            O.call(ccd.ccd_matrices, 30, 1 / 30, "extrapolate", "extrapolate")
    finally:
        row["explicit"] = saved
        clear()
    rec = O.space_record(tr)
    assert rec["space_ops"][0]["symbol"] == "未知" and rec["space_ops"][0]["match"].startswith("端の行")
    assert rec["space_operator_class"] != "CCD"


def test_wall_runtime_change():
    check_wall_runtime_change()


# ---- E 7451149863: one check at a time (a copy of the library's assembly with one row altered) --------------------
def _assemble(n, h, lo, hi, node=None, eq=None, side_tweak=None, datum_tweak=False):
    """The library's ccd_matrices assembly (ccd.py 84-123), with optionally: the interior equation ``eq`` (1 or 2) of
    ``node`` altered; the closure row ``side_tweak = (side, label)`` of one end altered; the lower end's datum scaled."""
    from basilisk_cupy.discretization import ccd
    M = np.zeros((2 * n, 2 * n))
    R = np.zeros((2 * n, n))
    datum = np.zeros((2 * n, 2))
    for k in range(1, n - 1):
        km, kp = k - 1, k + 1
        i, j = 2 * k, 2 * k + 1
        a1 = ccd.ALPHA1 * (1.01 if (k == node and eq == 1) else 1.0)
        be2 = ccd.BETA2 * (1.01 if (k == node and eq == 2) else 1.0)
        M[i, i] = 1.0
        M[i, 2 * km] += a1
        M[i, 2 * kp] += a1
        M[i, 2 * km + 1] += ccd.B1 * h
        M[i, 2 * kp + 1] -= ccd.B1 * h
        R[i, kp] += ccd.A1 / h
        R[i, km] -= ccd.A1 / h
        M[j, j] = 1.0
        M[j, 2 * km + 1] += be2
        M[j, 2 * kp + 1] += be2
        M[j, 2 * km] += ccd.B2 / h
        M[j, 2 * kp] -= ccd.B2 / h
        R[j, km] += ccd.A2 / h ** 2
        R[j, kp] += ccd.A2 / h ** 2
        R[j, k] -= 2 * ccd.A2 / h ** 2
    for side, kind in ((ccd.LOWER, lo), (ccd.UPPER, hi)):
        saved = None
        if side_tweak and side_tweak[0] == side:
            row = ccd.CCD_WALL[kind][side_tweak[1]]
            saved = row["implicit"]
            row["implicit"] = tuple(v * 1.01 for v in saved)
        try:
            ccd._closure_rows(M, R, datum[:, 0 if side == ccd.LOWER else 1], kind, side, n, h)
        finally:
            if saved is not None:
                ccd.CCD_WALL[kind][side_tweak[1]]["implicit"] = saved
    if datum_tweak:
        datum[0, 0] *= 1.01
    T = np.linalg.solve(M, np.concatenate([R, datum], axis=1))
    d1, d2 = T[0::2], T[1::2]
    return d1[:, :n], d2[:, :n], d1[:, n], d1[:, n + 1], d2[:, n], d2[:, n + 1]


def check_one_at_a_time():
    from basilisk_cupy.discretization import ccd
    n, h = 32, 1.0 / 32
    good = _assemble(n, h, "dirichlet", "neumann")
    assert O.classify_ccd_closed(good, n, h, "dirichlet", "neumann") == ("CCD", "CCD（片側の閉じ方つき）")
    for node in (1, 15, n - 2):                                  # the nodes next to the ends included
        for eq in (1, 2):                                        # extrapolate: no datum, so only r1 / r2 can see it
            r = _assemble(n, h, "extrapolate", "extrapolate", node=node, eq=eq)
            got = O.classify_ccd_closed(r, n, h, "extrapolate", "extrapolate")
            assert got[0] == "未知" and got[1].startswith("内部の行"), (node, eq, got)
    for side, word in ((ccd.LOWER, "端の行（下"), (ccd.UPPER, "端の行（上")):
        for label in ("I", "II"):
            r = _assemble(n, h, "dirichlet", "neumann", side_tweak=(side, label))
            got = O.classify_ccd_closed(r, n, h, "dirichlet", "neumann")
            assert got[0] == "未知" and got[1].startswith(word) and ("・%s）" % label) in got[1], (side, label, got)
    r = _assemble(n, h, "dirichlet", "neumann", datum_tweak=True)        # the lower end's datum only
    got = O.classify_ccd_closed(r, n, h, "dirichlet", "neumann")
    assert got[0] == "未知" and got[1].startswith("端の行（下・dirichlet・I）"), got
    assert O.classify_ccd_closed(good, n, h, "robin", "neumann")[1].startswith("端の閉じ方 robin")
    bad = list(good)
    bad[0] = np.vstack([good[0], good[0][:1]])
    assert O.classify_ccd_closed(bad, n, h, "dirichlet", "neumann") == ("未知", "形が違う")


def test_one_at_a_time():
    check_one_at_a_time()


def check_cd_stagger():
    """#145 A 7527606203 sec. 5 (D 7527647957): the CD arm's three operators -- the tridiagonal rows hold for the
    matrices (known answer, no FFT), the transpose pairs, the gate's class through call(), and counterexamples."""
    from prototypes.g1 import cd_stagger as S
    for n in (8, 16, 33):
        h, a = 1.0 / n, np.arange(n)
        E = lambda k: np.eye(n)[:, (a + k) % n].T                                       # noqa: E731  (E(k) f)_j = f_{j+k}
        I = np.eye(n)
        dl, il, d2 = S.delta_vc(n), S.iota_c(n), S.d2(n)
        assert np.abs((E(-1) + 22 * I + E(1)) / 24 @ dl - (E(1) - I) / h).max() <= 1e-10 * n
        assert np.abs((E(-1) + 6 * I + E(1)) / 6 @ il - (2.0 / 3.0) * (I + E(1))).max() <= 1e-12
        assert np.abs((E(-1) + 10 * I + E(1)) / 10 @ d2 - 1.2 * (E(1) - 2 * I + E(-1)) / h ** 2).max() <= 1e-9 * n * n
        x = (a + 0.5) * h                                                                 # centres; vertices a h
        f = np.sin(2 * np.pi * a * h + 0.3)
        assert np.abs(dl @ f - 2 * np.pi * np.cos(2 * np.pi * x + 0.3)).max() <= 0.05 * (8.0 / n) ** 4 + 1e-12
        assert np.abs(il @ f - np.sin(2 * np.pi * x + 0.3)).max() <= 0.01 * (8.0 / n) ** 4 + 1e-12
    t = 2 * np.pi * np.fft.fftfreq(N)
    assert O.classify(*O._interp_adapter(_interp_op(lambda t: (4 / 3) * np.cos(t / 2) / (1 + np.cos(t) / 3)))) == \
        ("CD", "CD:staggered-interp4")
    assert O.classify(*O._interp_adapter(_interp_op(lambda t: np.cos(t / 2))))[0] == "未知"           # the plain average
    assert O.classify(*O._interp_adapter(_interp_op(lambda t: (9 * np.cos(t / 2) - np.cos(1.5 * t)) / 8)))[0] == "未知"
    assert O.classify(*O._matrix_adapter(S.iota_c(N)))[0] == "未知"           # an interpolation read as a derivative
    assert O.classify(*O._matrix_d2_adapter(S.d2(N))) == ("CD", "CD:pade2-4")
    assert O.classify(*O._matrix_d2_adapter(N * N * (np.roll(np.eye(N), 1, 0) - 2 * np.eye(N) + np.roll(np.eye(N), -1, 0))))[0] == "基準"
    for f, m in ((S.delta_vc, "CD:staggered-pade4"), (S.iota_c, "CD:staggered-interp4"), (S.d2, "CD:pade2-4")):
        with O.trace() as tr:
            O.call(f, N)
        rec = O.space_record(tr)
        assert rec["space_operator_class"] == "CD", (f, rec)
        assert [(o["match"], o["table"]) for o in rec["space_ops"]] == [(m, "OK")]
    with O.trace() as tr:                                     # both arms in one record: mixed, not CD
        O.call(S.delta_vc, N)
        from prototypes.g1 import ccd_stagger as C
        O.call(C.iota_c, N)
    assert O.space_record(tr)["space_operator_class"].startswith("混成")


def test_cd_stagger():
    check_cd_stagger()
