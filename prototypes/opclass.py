"""#422 record 12, revision 2, (2) (F; E 7449425297 / 7449468995 M1-M11, C 7449437331): the class of the SPATIAL
OPERATOR a run called, derived from the operator's OUTPUT, never declared; the record in the dossier and the gate.

How a run records it (M10: the object probed is the object called)
    with opclass.trace() as tr:          # the run
        ... opclass.call(op, *args) ...  # every spatial operator the stage uses goes through call()
    scheme.update(opclass.space_record(tr))
call() probes, AT THE CALL, what the operator RETURNED (the object the run then uses: a cached or a run-time-changed
operator is seen as it is, C 7449550824), on the call's own size; one record per function and arguments.
space_record writes (the key names as #544's merge_check reads them)
    space_operator_class  CCD / CCD の消去形 / CD / 基準 / 未知, or 確かめられない（...）; CCD only if every call is CCD
    space_ops     [{op, args, symbol, match, module_sha, table}] per function and arguments
    space_scope   the range of the check (M11): 周期・一様・1 つの向きの記号の照合
A run that called nothing through call() records 確かめられない（呼んだ作用素の記録が無い）.

The gate (gate_space): the fields must be there (M3); the class is DERIVED AGAIN from the named functions (imported
by module and qualified name, called afresh -- unwrapped, no cache -- with the recorded arguments, probed through the
table's adapter) and must equal the recorded one (M1, M5: a declared or edited class is not read); then it must equal
the class the plan row needs. Otherwise INVALID / 確かめられない (neither is OK). gate_output adds the gate's code
SHA-256 and the head it ran at (F 7449585946 3 (a)).
The record is not authenticated (E 7449545305 minor 2): it is what trace() writes from the run; a hand-written or
copied record that agrees with itself cannot be told apart here. C's verdict line (the functions read, cited) and the
check that the run's script goes through call() cover that.

Main check -- the symbol: the operator on the periodic modes exp(i theta j) (N = 64, h = 1/N, theta = 2 pi m / N, m =
1..31); the response over the mode is the symbol (a response not proportional to the mode: 未知). |symbol| h is compared
(1e-9 relative) with references written HERE from the formulas (a run-time change of the library's constants cannot
move them, M9):
  CCD       Chu-Fan's 6th-order CCD (7/16, 15/16, 1/16; -1/8, 3, -9/8): f' AND f'' from one coupled system, both
            outputs must match. d1 alone matching is "CCD の消去形" (the eliminated CCD is a wider CD; the coupled
            solve is seen only through the f'' output: C's limit (ii)).
  CD        the staggered 4th-order Pade (G1's D0 T) and the collocated 4th-order Pade.
  CCD から導いた作用素  (#145 B 7454244860, G's spec 7454529904; the formula: D's #518 sec. 75.2) the staggered
            D0 T6: T6(theta) = 15/8 - (7/16) k1 cot(theta/2) - k2/32 with k1 = |f'| h, k2 = |f''| h^2 of the CCD
            above -- the library's FCCD 6th-order face gradient applied to the primitive of the cell averages, i.e.
            BOTH outputs of one coupled solve (not D2 applied twice). Known answers: (T6 - (theta/2)/sin(theta/2)) /
            ((theta/2)/sin(theta/2)) / theta^6 = +8.9e-5 .. +9.2e-5 (theta = 0.05 .. 0.39); T6 >= 1 on the modes.
            Also (#145 F, before the steady advecting-field run; D's #518 79.1 / 79.5) the staggered interpolation iota6:
            the library's FCCD 6th-order face interpolation (u_l + u_r)/2 + (5h/32)(p_l - p_r) + (h^2/64)(q_l + q_r),
            p = f', q = f'' of one coupled solve: |iota| = |cos(theta/2)(1 - k2/32) + (5/16) k1 sin(theta/2)| (BOTH
            outputs of the CCD above). An interpolation has no 1/h: it is probed through _interp_adapter (the operator
            times n), so the gate's |symbol| h reads |iota|. Known answer (the exact interpolation is the half-cell shift
            e^{i theta/2}, |.| = 1): (|iota| - 1) / theta^6 = -2.17e-5 .. -2.27e-5 (theta = 0.05 .. 0.2); the plain
            average cos(theta/2), 4th-order coefficients or k2 = theta^2: 未知.
  基準      the explicit 2nd order: central and MAC's staggered.
  未知      none (e.g. the CCD with its coupling set to 0: M8, M9).
Second check -- the table (E): module:qualname -> (class, SHA-256 of the source file, adapter). Not in the table:
確かめられない (M4, M2). Another hash or a class other than the symbol's: 確かめられない (M6, M8). Rows change only
with C / E approval (the test pins them). The symbol decides; the table only refuses.
Limits (M11; C 7449437331): periodic, uniform, one direction -- for every operator EXCEPT the library's CCD called
with closures (below). Walls, end rows, interfaces and variable coefficients are NOT seen otherwise:
a CCD interior with CD / explicit end rows passes this gate. That is C's verdict line (the cited functions), not this
gate. An operator
called outside call() is not seen either. The arguments are recorded (N, lo, hi) and the gate calls again with them.
A non-periodic call of any other operator returns a matrix that is not translation-invariant: 未知（一様でない）.
The library's CCD with closures (ccd_matrices with lo / hi not periodic; F's decision on #145 for model (d)): read by
classify_ccd_closed -- the interior rows against Chu-Fan's coupled rows and the end rows against the closure rows
rebuilt from the library's CCD_WALL: "CCD（片側の閉じ方つき）". Interfaces, variable coefficients and other closures
are still not seen.
The wall T6 of D's #518 78.2 (type C; G's spec #145 7456753279): an operator whose table row's adapter is T6_WALL is
read by classify_t6_wall -- its construction from the library's CCD with closures (the material through
classify_ccd_closed, the interior rows = Delta T6, the K end rows in the span of the CCD tuple (v, D1 v, D2 v) at the
end R + 1 points, the pair G = -Hv^-1 D^T): "CCD から導いた作用素:wall-T6-C". The coefficients' values, the end
rows' quality and the order are NOT seen (the experiment's tool rows).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import inspect

import numpy as np

N_PROBE = 64
TOL = 1e-9
SCOPE = ("周期・一様・1 つの向きの記号の照合（壁・端の行・界面・変係数は見ない）。ただしライブラリの CCD の閉じ方つきの呼び出し"
         "は、内部の結合の式と CCD_WALL の端の行で照らす（界面・変係数は見ない）。壁の T₆（型 C）は作りで照らす（材料の CCD・内部の"
         "行・端の行が CCD の組の端の点で書ける事・対。係数の質と次数は見ない）")


def _ccd_adapter(result):
    """The library's CCD: the matrices the call RETURNED (D1, D2, ...) -- what the run uses, cache included."""
    D1, D2 = result[:2]

    def apply(f):
        return D1 @ f, D2 @ f
    return apply, D1.shape[0]


def _matrix_adapter(result):
    """An operator returned as an n x n matrix (a derivative: its symbol carries 1/h)."""
    M = np.asarray(result)

    def apply(f):
        return M @ f, None
    return apply, M.shape[0]


def _matrix_d2_adapter(result):
    """A second derivative returned as an n x n matrix (no f' output: its symbol carries 1/h^2)."""
    M = np.asarray(result)

    def apply(f):
        return None, M @ f
    return apply, M.shape[0]


def _interp_adapter(result):
    """An interpolation returned as an n x n matrix: probed as n M (no 1/h of its own), so |symbol| h = |iota|."""
    M = np.asarray(result)
    n = M.shape[0]

    def apply(f):
        return n * (M @ f), None
    return apply, n


def _g1_adapter(result):
    """G1's x operator D0 T from the symbols the call returned (no f'' output)."""
    sym = (result["Dx"] * result["Tx"])[:, 0]

    def apply(f):
        return np.fft.ifft(sym * np.fft.fft(f)), None
    return apply, sym.shape[0]


# module:qualname -> (class, SHA-256 of the source file, adapter). Changes need C / E approval (the test pins them).
TABLE = {
    "basilisk_cupy.discretization.ccd:ccd_matrices":
        ("CCD", "6151833206026ac4a9e8cdb902e052d51bd8a9d7e027566e116919741be9ecfb", _ccd_adapter),
    "prototypes.g1.periodic:symbols":
        ("CD", "0a462dea456bcac53890ea491b38cc97463a3ba66536312d33fe44a4c48a1578", _g1_adapter),
    # #145 F 7450042672 (1-D still interface, D 7450139148): the interior rows of the three forms
    "prototypes.iface1d.forms:ccd_rows": ("CCD", "e0521b8f240c71d0a244dca2c501bbeaa5e7c19fab667dd787c0b9df9f89a5ab", "prototypes.iface1d.forms:adapter_ccd_rows"),
    "prototypes.iface1d.forms:flux2_rows": ("基準", "e0521b8f240c71d0a244dca2c501bbeaa5e7c19fab667dd787c0b9df9f89a5ab", "prototypes.iface1d.forms:adapter_d2_rows"),
    "prototypes.iface1d.forms:pade2_rows": ("CD", "e0521b8f240c71d0a244dca2c501bbeaa5e7c19fab667dd787c0b9df9f89a5ab", "prototypes.iface1d.forms:adapter_d2_rows"),
    # #566 (G 7454529904: the row once A's function exists): the T6 runs' symbols, D0 T6 read by the G1 adapter
    "prototypes.g1.ccd_periodic:symbols_t6": ("CCD から導いた作用素", "793fe871f39509361e582f580e390fca33bf18259ba8166f31be37a27cd6b539", _g1_adapter),
    # #145 G1 wall experiment (F 7456711072 (3); G 7456753279 / #572): the y pair of the main form, read by classify_t6_wall
    "prototypes.g1.wall_t6:wall_pair_c10": ("CCD から導いた作用素", "4fb0a83fae6231b8a57bf7910143ec53d673c623ddc920046e0faddc6d579c37", "classify_t6_wall"),
    # #145 F (the steady advecting-field run, D's #518 79.5: "ι の行は門に無い：足す事になる"): D0 T6 and iota6 as matrices
    "prototypes.g1.ccd_stagger:delta_vc": ("CCD から導いた作用素", "fce7f6859d660fb259b70571794306639f7ee3f82c792ae5f919edb07b13879e", _matrix_adapter),
    "prototypes.g1.ccd_stagger:iota_c": ("CCD から導いた作用素", "fce7f6859d660fb259b70571794306639f7ee3f82c792ae5f919edb07b13879e", _interp_adapter),
    # #145 A 7527606203 sec. 5 (the user's 91 3, the cost comparison's CD arm; D 7527647957): the three CD operators
    "prototypes.g1.cd_stagger:delta_vc": ("CD", "fe7daf6255f869dc1a3116cb7ad0ab6448149bffa987652b1bcc3b75d81489cd", _matrix_adapter),
    "prototypes.g1.cd_stagger:iota_c": ("CD", "fe7daf6255f869dc1a3116cb7ad0ab6448149bffa987652b1bcc3b75d81489cd", _interp_adapter),
    "prototypes.g1.cd_stagger:d2": ("CD", "fe7daf6255f869dc1a3116cb7ad0ab6448149bffa987652b1bcc3b75d81489cd", _matrix_d2_adapter),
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


def _t6_ref(t):
    """D's T6 (#518 sec. 75.2) from the CCD reference above: 15/8 - (7/16) k1 cot(t/2) - k2/32, k1 = |f'| h,
    k2 = |f''| h^2 (h = 1); small t: 1 + t^2/24 + 7 t^4/5760 + O(t^6)."""
    k1, k2 = _ccd_ref(t)
    return 15.0 / 8.0 - (7.0 / 16.0) * k1 * np.cos(t / 2) / np.sin(t / 2) - k2 / 32.0


def _iota6_ref(t):
    """|iota6| (D's #518 79.1; the library's FCCD interp_f) from the CCD reference above: |cos(t/2)(1 - k2/32) +
    (5/16) k1 sin(t/2)| (h = 1); small t: 1 + O(t^6) (the exact half-cell shift has |.| = 1)."""
    k1, k2 = _ccd_ref(t)
    return np.abs(np.cos(t / 2) * (1.0 - k2 / 32.0) + (5.0 / 16.0) * k1 * np.sin(t / 2))


def references(t):
    c1, c2 = _ccd_ref(t)
    return {"d1": {"CCD": c1,
                   "CCD から導いた作用素:staggered-T6": 2 * np.sin(t / 2) * _t6_ref(t),
                   "CCD から導いた作用素:staggered-iota6": _iota6_ref(t),
                   "CD:staggered-pade4": 2 * np.sin(t / 2) / (1 - np.sin(t / 2) ** 2 / 6),
                   "CD:staggered-interp4": (4.0 / 3.0) * np.cos(t / 2) / (1 + np.cos(t) / 3),
                   "CD:collocated-pade4": 1.5 * np.sin(t) / (1 + 0.5 * np.cos(t)),
                   "基準:central2": np.abs(np.sin(t)),
                   "基準:mac2": 2 * np.sin(t / 2)},
            "d2": {"CCD": c2,
                   "CD:pade2-4": 12 * (1 - np.cos(t)) / (5 + np.cos(t)),
                   "基準:central2-d2": 2 * (1 - np.cos(t))}}


def _symbol(apply, n=N_PROBE):
    j, h = np.arange(n), 1.0 / n
    t = 2 * np.pi * np.arange(1, n // 2) / n
    s1, s2, uniform = [], [], True
    for ti in t:
        f = np.exp(1j * ti * j)
        d1, d2 = apply(f)
        if d1 is None:                                 # a 2nd-derivative operator only (no f' output)
            s1 = None
        elif s1 is not None:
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
    return t, (None if s1 is None else np.array(s1)), (None if s2 is None else np.array(s2)), uniform


def _match(s, refs):
    for name, r in refs.items():
        if np.abs(s - r).max() <= TOL * np.abs(r).max():
            return name
    return None


def classify(apply, n=N_PROBE):
    """The class from the output only, and the matched reference (modes m = 1 .. n/2 - 1 of a periodic n)."""
    t, s1, s2, uniform = _symbol(apply, n)
    if not uniform:
        return "未知", "一様でない"
    R = references(t)
    if s1 is None:                                     # f'' only: its own references (CD / 基準 / the CCD's f'')
        if s2 is None:
            return "未知", None
        m2 = _match(s2, R["d2"])
        if m2 == "CCD":
            return "CCD の消去形", "CCD（f′ の出力が無い）"
        return ("未知", None) if m2 is None else (m2.split(":")[0], m2)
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


CCD_LIB = "basilisk_cupy.discretization.ccd:ccd_matrices"
# Chu-Fan's CCD interior rows, written here (not read from the library at run time)
_CF = {"a1": 7.0 / 16.0, "A1": 15.0 / 16.0, "b1": 1.0 / 16.0, "be2": -1.0 / 8.0, "A2": 3.0, "b2": -9.0 / 8.0}
# The end-row constants, written here from basilisk_cupy/discretization/ccd_coefficients.py (C on #551: not read from the
# library at run time, so a run-time change of CCD_WALL cannot move the reference along with the operator). A test pins
# this copy against the library's file.
_WALL = {
    "dirichlet": {"I": {"terms": ((2, 0), (1, 1), (2, 1)), "implicit": (1 / 2, 11 / 9, -1 / 6), "explicit": (32 / 27, -4.0, 76 / 27)},
                  "II": {"terms": ((1, 0), (2, 1)), "implicit": (-3 / 4, 1 / 8), "explicit": (4.0, -21 / 4, 5 / 4)}},
    "neumann": {"I": {"terms": ((2, 0), (1, 1), (2, 1)), "implicit": (3 / 10, 119 / 135, -11 / 90), "explicit": (-16 / 135, -2.0, 2.0)},
                "II": {"terms": ((1, 1), (2, 1)), "implicit": (-8 / 9, 1 / 3), "explicit": (-8 / 9, 0.0, 0.0)}},
    "extrapolate": {"I": {"terms": ((2, 0), (1, 1), (2, 1)), "implicit": (1 / 6, 1.0, -1 / 6), "explicit": (-2.0, 2.0)},
                    "II": {"terms": ((1, 0), (2, 1)), "implicit": (3.0, 1 / 2), "explicit": (-3.0, 3.0)}},
}


def classify_ccd_closed(result, n, h, lo, hi):
    """A non-periodic CCD (the library's ccd_matrices with wall / extrapolate closures; F's decision on #145 for model
    (d)): (1) the interior rows -- the returned (D1, D2) and their datum columns satisfy Chu-Fan's two coupled rows at
    every interior node (constants written above), and (2) the end rows -- the closure rows rebuilt here from the
    library's CCD_WALL constants (basilisk_cupy.discretization.ccd_coefficients) hold at both ends, with the datum
    columns as the library's _closure_rows puts them. The end-row constants are the gate's own copy (_WALL), pinned by a
test against the library's file. "CCD（片側の閉じ方つき）" means the library's CCD_WALL closures as they are; the
closures' order / quality is not checked (E 7451149863). A change of the library's closure constants needs _WALL and
its test changed in the same PR. Both: ("CCD", "CCD（片側の閉じ方つき）"). The interior is checked
    through the coupled rows rather than the symbol: an eliminated non-periodic CCD is dense and its interior rows are
    not exactly translation-invariant, while the coupled rows hold exactly."""
    CCD_WALL = _WALL
    D1, D2, b1lo, b1hi, b2lo, b2hi = (np.asarray(x, float) for x in result)
    n = int(n)
    if D1.shape != (n, n) or D2.shape != (n, n):
        return "未知", "形が違う"
    c = _CF
    E = np.eye(n)
    B1 = np.stack([b1lo, b1hi], axis=1)
    B2 = np.stack([b2lo, b2hi], axis=1)
    scale = max(np.abs(D2).max() * h * h, np.abs(D1).max() * h, 1.0)
    worst = 0.0
    for k in range(1, n - 1):
        r1 = (D1[k] + c["a1"] * (D1[k - 1] + D1[k + 1]) + c["b1"] * h * (D2[k - 1] - D2[k + 1])
              - c["A1"] / h * (E[k + 1] - E[k - 1]))
        r2 = (D2[k] + c["be2"] * (D2[k - 1] + D2[k + 1]) + c["b2"] / h * (D1[k - 1] - D1[k + 1])
              - c["A2"] / h ** 2 * (E[k - 1] - 2 * E[k] + E[k + 1]))
        q1 = B1[k] + c["a1"] * (B1[k - 1] + B1[k + 1]) + c["b1"] * h * (B2[k - 1] - B2[k + 1])
        q2 = B2[k] + c["be2"] * (B2[k - 1] + B2[k + 1]) + c["b2"] / h * (B1[k - 1] - B1[k + 1])
        worst = max(worst, np.abs(r1).max() * h / scale, np.abs(r2).max() * h * h / scale,
                    np.abs(q1).max() * h / scale, np.abs(q2).max() * h * h / scale)
    if worst > TOL:
        return "未知", "内部の行が CCD の結合の式を満たさない（%.1e）" % worst
    Dd = {1: (D1, B1), 2: (D2, B2)}
    for side, kind in ((1, lo), (-1, hi)):
        if kind not in CCD_WALL:
            return "未知", "端の閉じ方 %s が CCD_WALL に無い" % kind
        k0 = 0 if side == 1 else n - 1
        for main, label in ((1, "I"), (2, "II")):
            rw = CCD_WALL[kind][label]
            sm = side ** main
            lhs_op = Dd[main][0][k0].copy()
            lhs_dat = Dd[main][1][k0].copy()
            for (d, kk), v in zip(rw["terms"], rw["implicit"]):
                lhs_op += float(v) * side ** d * sm * h ** (d - main) * Dd[d][0][k0 + side * kk]
                lhs_dat += float(v) * side ** d * sm * h ** (d - main) * Dd[d][1][k0 + side * kk]
            explicit = [float(v) for v in rw["explicit"]]
            dat = np.zeros(2)
            if kind != "extrapolate":
                bcoef, explicit = explicit[0], explicit[1:]
                dat[0 if side == 1 else 1] = bcoef * sm / h ** main * (1.0 if kind == "dirichlet" else side * h)
            rhs = np.zeros(n)
            for kk, v in enumerate(explicit):
                rhs[k0 + side * kk] += v * sm / h ** main
            err = max(np.abs(lhs_op - rhs).max(), np.abs(lhs_dat - dat).max()) * h ** main / scale
            if err > TOL:
                return "未知", "端の行（%s・%s・%s）が CCD_WALL の閉じ方と違う（%.1e）" % ("下" if side == 1 else "上", kind, label, err)
    return "CCD", "CCD（片側の閉じ方つき）"


T6_WALL = "classify_t6_wall"          # the table's adapter field for a wall T6 of D's #518 78 type C (G 7456753279)
T6_WALL_LABEL = "CCD から導いた作用素:wall-T6-C"


def _t6_wall_lib(D1, D2, h):
    """D's #518 77.1: the difference-form T6 on the vertices x_j = j h (j = 0..N): Delta T6 = (15/8) Delta -
    (7h/16) M D1 + (h^2/32) Delta D2 (Delta: the fixed difference, M: the sum of neighbours; N x (N + 1))."""
    N = D1.shape[0] - 1
    Dl = np.zeros((N, N + 1))
    Ms = np.zeros((N, N + 1))
    i = np.arange(N)
    Dl[i, i], Dl[i, i + 1] = -1.0, 1.0
    Ms[i, i], Ms[i, i + 1] = 1.0, 1.0
    return (15.0 / 8.0) * Dl - (7.0 * h / 16.0) * (Ms @ D1) + (h * h / 32.0) * (Dl @ D2)


def _t6_wall_order3(Dn, Hc, Hv, K, R):
    """D #145 7456784210 (the condition of #518 77.2, the left wall; index units h = 1, moments about each point):
    rows (every row, D #572 7456859643: the interior Hc too): sum_j D_ij (j - c_i)^k = Hc_i [k = 1]; columns
    0 < j <= N/2: sum_i D_ij (c_i - j)^k = -Hv_j [k = 1];
    the wall vertex j = 0: -1, -Hv_0, 0, 0 (k = 0..3); c_i = i + 1/2; each k-th moment divided by L^k (rows: L = R + K;
    columns: max(L, j)). Returns the largest misfit."""
    N = Dn.shape[0]
    L = R + K
    c = np.arange(N) + 0.5
    j = np.arange(N + 1)
    worst = 0.0
    for k in range(4):
        rows = ((j[None, :] - c[:, None]) ** k * Dn).sum(axis=1)
        want = Hc if k == 1 else np.zeros(N)
        worst = max(worst, float(np.abs(rows - want).max()) / L ** k)
        cols = ((c[:, None] - j[None, :N // 2 + 1]) ** k * Dn[:, :N // 2 + 1]).sum(axis=0)
        want = -Hv[:N // 2 + 1] if k == 1 else np.zeros(N // 2 + 1)
        if k == 0:
            want = want.copy()
            want[0] = -1.0
        scale = np.maximum(L, j[:N // 2 + 1]).astype(float) ** k
        worst = max(worst, float((np.abs(cols - want) / scale).max()))
    return worst


def _t6_wall_inner(E, K, big):
    """Check 2: the largest |E| on the rows K .. N - K - 1 (every row but the K end rows at each wall) / big."""
    N = E.shape[0]
    return float(np.abs(E[K:N - K]).max()) / big if N > 2 * K else 0.0


def _t6_wall_span(E, D1, D2, h, K, R, big):
    """Check 3: the largest residual of the end rows of E projected on span{e_r, h D1[r], h^2 D2[r] : r <= R} (left
    rows 0 .. K - 1) and its mirror span{e_{N-r}, h D1[N-r], h^2 D2[N-r]} (right rows N - K .. N - 1); the singular
    values cut at 1e-12 x the largest (the set's rank is R + 3: G 7456753279); / big."""
    N = E.shape[0]
    I = np.eye(N + 1)
    worst = 0.0
    for side in (0, 1):
        pts = [r if side == 0 else N - r for r in range(R + 1)]
        B = np.array([v for r in pts for v in (I[r], h * D1[r], h * h * D2[r])])
        U, S, _ = np.linalg.svd(B.T, full_matrices=False)
        P = U[:, S > 1e-12 * S[0]]
        for i in (range(K) if side == 0 else range(N - K, N)):
            e = E[i]
            worst = max(worst, float(np.abs(e - P @ (P.T @ e)).max()) / big)
    return worst


def _t6_wall_weights_ok(Hc, Hv):
    """Check 5 (part): every weight positive."""
    return bool(np.all(Hv > 0) and np.all(Hc > 0))


def classify_t6_wall(result):
    """G's spec #145 7456753279 (D's #518 78.2 type C; the formulas: 77.1, 77.2, 78.2 -- not reviewed sections): the
    construction, not the coefficients' quality or the order. ``result``: a dict with "D" (N x (N + 1), = scale x
    (Delta T6 + E)), "scale" (the 1/h convention: D / scale is the dimensionless form), "h", "Hc" (N), "Hv" (N + 1),
    "G" ((N + 1) x N), "lib" (ccd_matrices(N + 1, h, lo, hi)'s return), "lo", "hi", "K", "R". Checks:
      1 the material is the library's CCD with closures (classify_ccd_closed);
      2 E = D / scale - Delta T6(material) is 0 to rounding on every row but the K rows at each wall;
      3 each of the left K rows of E lies in span{e_r, h D1[r], h^2 D2[r] : r <= R} (right: the mirror, N - r),
        least squares with the singular values cut at 1e-12 x the largest (the set's rank is R + 3, G);
      4 G = -Hv^-1 D^T (Hc, Hv diagonal);
      5 (D #145 7456784210, F) the end rows' 3rd-order condition of #518 77.2 with the returned Hc, Hv (index units),
        both walls (the right one mirrored: -J D J), and every weight positive -- the closure is DEFINED by this
        condition (a correction of the right shape but wrong values, or none at all, is not the 78 closure).
    All: ("CCD から導いた作用素", T6_WALL_LABEL); else ("未知", the reason). Recorded beside (not the class): K, R,
    the closures, the residuals of 3 and 5."""
    D = np.asarray(result["D"], float)
    h, sc = float(result["h"]), float(result["scale"])
    K, R = int(result["K"]), int(result["R"])
    N = D.shape[0]
    if D.shape != (N, N + 1) or N < 2 * K + 1:
        return "未知", "形が違う"
    lib = result["lib"]
    cls, why = classify_ccd_closed(lib, N + 1, h, result["lo"], result["hi"])
    if cls != "CCD":
        return "未知", "材料が CCD でない（%s）" % why
    D1, D2 = np.asarray(lib[0], float), np.asarray(lib[1], float)
    Dn = D / sc
    base = _t6_wall_lib(D1, D2, h)
    E = Dn - base
    big = np.abs(base).max()
    inner = _t6_wall_inner(E, K, big)
    if inner > TOL:
        return "未知", "内部の行が T₆ の作りでない（%.1e）" % inner
    worst = _t6_wall_span(E, D1, D2, h, K, R, big)
    if worst > TOL:
        return "未知", "端の行が CCD の組の端の R + 1 点で書けていない（%.1e）" % worst
    Hv = np.asarray(result["Hv"], float)
    Hc = np.asarray(result["Hc"], float)
    if Hv.ndim != 1 or Hc.ndim != 1 or Hv.shape != (N + 1,) or Hc.shape != (N,):
        return "未知", "重みが対角でない"
    G = np.asarray(result["G"], float)
    gref = -(D.T / Hv[:, None])
    gerr = float(np.abs(G - gref).max()) / max(float(np.abs(gref).max()), 1e-300)
    if G.shape != gref.shape or gerr > TOL:
        return "未知", "対が D から作られていない（%.1e）" % gerr
    if not _t6_wall_weights_ok(Hc, Hv):
        return "未知", "重みに正でない物がある"
    o3 = max(_t6_wall_order3(Dn, Hc, Hv, K, R),
             _t6_wall_order3(-Dn[::-1, ::-1], Hc[::-1], Hv[::-1], K, R))
    if o3 > TOL:
        return "未知", "端 3 次の条件（#518 77.2、返された重み）が成り立たない（%.1e）" % o3
    return "CCD から導いた作用素", "%s（K = %d・R = %d、%s・%s、端の残差 %.1e、端 3 次の外れ %.1e）" % (
        T6_WALL_LABEL, K, R, result["lo"], result["hi"], worst, o3)


def op_record(func, args, result):
    """One call: the class of what the call RETURNED (the object the run uses), probed through the table's adapter
    on the call's own size; the call's arguments; the table's verdict. Not in the table: not probed (確かめられない)."""
    name = name_of(func)
    row = TABLE.get(name)
    if row is None:
        return {"op": name, "args": list(args), "symbol": None, "match": None, "module_sha": None, "table": "表に無い"}
    try:
        if name == CCD_LIB and len(args) >= 4 and (args[2], args[3]) != ("periodic", "periodic"):
            sym, match = classify_ccd_closed(result, *args[:4])   # not periodic: interior + end rows (F, #145)
        elif row[2] == T6_WALL:
            sym, match = classify_t6_wall(result)                  # the wall T6 (G 7456753279): its construction
        else:
            adapter = row[2]
            if isinstance(adapter, str):                # "module:function" (resolved here: no import cycle)
                mod, _, fn = adapter.partition(":")
                adapter = getattr(importlib.import_module(mod), fn)
            apply, n = adapter(result)
            sym, match = classify(apply, n)
    except Exception as exc:                                  # noqa: BLE001 -- recorded: the probe failed
        sym, match = "未知", "呼べない：%s" % type(exc).__name__
    sha = _source_sha(func)
    table = "OK" if (row[1] == sha and row[0] == sym) else (
        "hash が表と違う" if row[1] != sha else "類が表と違う（表 %s、記号 %s）" % (row[0], sym))
    return {"op": name, "args": list(args), "symbol": sym, "match": match, "module_sha": sha, "table": table}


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
        self.ops = {}

    def add(self, func, args, result):
        key = (name_of(func), repr(args))                       # one record per function and arguments
        if key not in self.ops:
            self.ops[key] = op_record(func, args, result)       # probed NOW, on what the call returned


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
    """Call a spatial operator; the active traces probe what it returned (the object the run uses)."""
    if kw:
        raise TypeError("call(): positional arguments only (they are recorded)")
    result = func(*args)
    for tr in _ACTIVE:
        tr.add(func, args, result)
    return result


def space_record(tr):
    ops = list(tr.ops.values())
    return {"space_operator_class": _class_of(ops), "space_ops": ops, "space_scope": SCOPE}


def gate_space(scheme, need):
    """(status, reason): see _gate."""
    return _gate(scheme, need)[:2]


def _gate(scheme, need):
    """The run's spatial operator against the class its plan row needs: (status, reason). The recorded class is not
    read as such: it is derived again from the named functions and must agree (M1, M5)."""
    if not all(k in scheme for k in ("space_operator_class", "space_ops", "space_scope")):
        return "確かめられない", "空間の作用素の欄が無い", []
    again_ops = []
    for o in scheme["space_ops"]:
        mod, _, qual = str(o.get("op", "")).partition(":")
        try:
            obj = importlib.import_module(mod)
            for part in qual.split("."):
                obj = getattr(obj, part)
        except (ImportError, AttributeError, ValueError):
            return "確かめられない", "記録の作用素 %s が見つからない" % o.get("op"), again_ops
        try:
            args = tuple(o["args"])
            result = inspect.unwrap(obj)(*args)                 # computed afresh (no cache), the recorded arguments
        except Exception as exc:                              # noqa: BLE001
            return "確かめられない", "記録の作用素 %s を呼べない：%s" % (o.get("op"), type(exc).__name__), again_ops
        again_ops.append(op_record(obj, args, result))
    again = _class_of(again_ops)
    if again != scheme["space_operator_class"]:
        return "INVALID", "記録の類 %s と、作用素からの再導出 %s が違う" % (scheme["space_operator_class"], again), again_ops
    if again != need:
        return "INVALID", "要る類 %s、呼んだ作用素は %s" % (need, again), again_ops
    return "OK", "%s（%s）" % (again, scheme["space_scope"]), again_ops


def gate_output(scheme, need, head):
    """The gate's answer as a record (F 7449585946 3 (a); the key names as #544's merge_check reads them):
    space_operator_class (the class derived again; 確かめられない / INVALID as the status says), status, reason, need,
    gate_sha256 (SHA-256 of this file, the gate's code), head (the 40-hex commit the gate ran at), space_ops (the
    operators as the gate derived them again: op = module:qualname, args, symbol, module_sha = SHA-256 of the
    operator's source file -- for #544 to tie C's cited functions to them, E 7449625663 important 2)."""
    import re
    if not re.fullmatch(r"[0-9a-f]{40}", str(head)):
        raise ValueError("head must be the 40-hex commit the gate ran at")
    status, reason, ops = _gate(scheme, need)
    with open(__file__, "rb") as fh:
        code = hashlib.sha256(fh.read()).hexdigest()
    cls = scheme.get("space_operator_class") if status == "OK" else status
    return {"space_operator_class": cls, "status": status, "reason": reason, "need": need, "gate_sha256": code,
            "head": head, "space_ops": ops, "space_scope": SCOPE}


def dumps(out):
    """The output's bytes, fixed (F 7449821192: C regenerates and compares the SHA-256 of the bytes): sorted keys,
    indent 1, UTF-8 without escapes, one newline at the end."""
    import json
    return (json.dumps(out, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _git(cwd, *args):
    import subprocess
    return subprocess.run(["git", "-C", cwd, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def run_head(cwd="."):
    """The commit the gate runs at: HEAD of the working place, refused (RuntimeError) if the gate's code differs from
    it or any tracked file has an uncommitted change (the output's gate_sha256, head and the operators' module_sha
    must name the same code)."""
    h = _git(cwd, "rev-parse", "HEAD")
    if h.returncode != 0:
        raise RuntimeError("HEAD を読めない")
    rel = _git(cwd, "ls-files", "--full-name", "--error-unmatch", __file__)
    if rel.returncode != 0 or _git(cwd, "diff", "--quiet", "HEAD", "--", __file__).returncode != 0:
        raise RuntimeError("門のコードが HEAD のコミットと違う（未コミットの変更か、追跡されていない）")
    st = _git(cwd, "status", "--porcelain", "--untracked-files=no")
    if st.returncode != 0 or st.stdout.strip():                # E 7449978145 minor 1: the operators the gate
        raise RuntimeError("追跡しているファイルに未コミットの変更がある")   # imports (e.g. ccd.py) must be the commit's too
    return h.stdout.strip()


def main(argv=None):
    """python -m prototypes.opclass <scheme.json> <need> <out.json>: the gate's output for a run's scheme (the
    dossier's scheme with space_*), written in the fixed bytes; head = the working place's HEAD. Prints the output's
    SHA-256. The output file goes into a LATER commit (F 7449821192: merge_check compares that the PR's head descends
    from the output's head and only the output and docs/ changed between)."""
    import json
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print("使い方：python -m prototypes.opclass <scheme.json> <need> <out.json>", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as fh:
        scheme = json.load(fh)
    data = dumps(gate_output(scheme, argv[1], run_head()))
    with open(argv[2], "wb") as fh:
        fh.write(data)
    print(hashlib.sha256(data).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
