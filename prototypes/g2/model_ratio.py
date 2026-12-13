"""#482 B 7529394245 sec. 3 item 3 / 7529529290 ("A の実測"), G2: in the constrained band-translation model (D's
sections 89-99; the trial MAC / VOF grid, mass and divergence -- NOT CCD, NOT an operator derived from CCD), how
f_inf, K2 and the time error depend on the density ratio and on the number of sub-intervals q. No new scheme: D's
quantities (#482 D 7529429152, 7529743154). The spec: A 7529811620, its corrections 7529817115 and 7529895810 (the
latter REPLACES the rows it names), checked by D 7529837883 and E 7529878087 / 7529955911.

D's scripts are read at the design branch's commit DCOMMIT (not on main): the directory given by --dcode must hold the
seven files of DFILES with exactly these SHA-256 (tool row T4); D's code is not changed.

x(rho, C, q)   march(rho, C, "P") for q = 1, march(rho, C, "Ppi", q) otherwise (D's 482_129 `march`: the vector of
               sqrt(mass) coordinates / the initial norm after the band moved one cell; N = 32, m = 4, a = 0,
               the donor side, no viscosity, disturbance L)
D_pi(C)        |x(C, 1) - x(C, QREF)|            f_inf = D_pi / C on the 1st-order side (C rho >= 10 and the halving
                                                 ratio in [1.8, 2.3]); min and max over C in CF
E2(C)          |x(C, QREF) - x(C/2, QREF)|       K2 = E2 / (3/4 C^2) where E2(C)/E2(C/2) in [3.6, 4.4] (and T3)
x_ref          x(CREF, QREF)
E^q(C)         |x(C, q) - x_ref|                 (C in CE only: the reference's own error is near at C <= 2^-9)
S^q(C)         |x(C, q) - x(C/2, q)|
D^q(C)         |x(C, q) - x(C, QREF)|
Lines fixed before the run: see LINES and the readers below (each names the spec row).
Usage: python -m prototypes.g2.model_ratio --tools --dcode <dir> --dmarch <dir at 92feead> [--store <dir>]
       python -m prototypes.g2.model_ratio <runs dir> <out.json> --dcode <dir> --dmarch <dir> [--store <dir>]
       (--store: the configurations' results kept under the code key; the run reads back what --tools computed)
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

from prototypes import roundline as RL

DCOMMIT = "afc378d74341adbc4065b0568e7201b0b8740272"
MARCH_M_SOURCE = {"commit": "92feead1e08cfff021499af0b4201152c1df3ffb", "file": "482_133_band_pressure_theory.py",
                  "sha256": "c75095917a7881e527e2be7ba974d31ad7d88f5ed9cf28db38bc5e955f792259"}   # march_m written as there
DFILES = {
    "_template.py": "e885796e0f9e0beb001e69e663b11dd271ae6b98cee206650e0cdeb44a386bce",
    "482_125_source.py": "56d29313c443191251fab8d822a2417ce8c5d58e9d0a2f39dbfa738d43d0e13e",
    "482_126_fast_variable.py": "a4d1143e1dd61e036595d4d0e45492954fbd0d5f8a5c3636ce506c7791fa678a",
    "482_127_closed_form_constrained.py": "ca6cc4ec0a4208d9fee91297c83d2f772eb9dd5d96c033377ac678ab16e7ac51",
    "482_128_pressure_in_step.py": "84958cf9dab39670d7e9c8f1de774aea433b554b6bfd6efab27d9687f0953012",
    "482_129_cost_and_local.py": "24927f4589df90d05e2cd443576b0ae794cb59ae7450c14e67d3328081a2426d",
    "482_133_band_pressure_theory.py": "41ae05bbeeee1eb61f10d84560fe0d2b44c233433c587df031be6aeb3e8de629",
}
RHOS = (1e2, 1e3, 1e4, 1e5, 1e6)
NGRID = 32
CONFIGS = tuple((rho, 4) for rho in RHOS) + ((1e3, 2), (1e5, 2))   # (rho, m): m = 2 added (A 7534798983 2)
REGIONS = ("front", "back", "far")
T6_K = tuple(range(6, 11))                            # E 7534952753 1: k = 6 .. 10 (0-based columns 19 .. 23), all configs
UNIT_COLS = (4, 11, 0, 31)                            # T9: shift_back on unit vectors (E 7534952753 4)
QS = (1, 4, 16, 64, 256)
QREF, QCHK = 1024, 4096                               # F 7534844208: (b) the reference raised from 256
CS = tuple(2.0 ** -k for k in range(2, 11))          # 2^-2 .. 2^-10 (S, E2 use C/2 down to 2^-11)
CE = (0.25, 0.125, 0.0625, 0.03125)                   # the columns using x_ref (2, 3a, 4) and T1 for them
CF = tuple(2.0 ** -k for k in range(2, 9))            # f_inf / K2 readings and T1 for them: 2^-2 .. 2^-8
CK = CF                                               # K2's C range (F 7534844208 (c): narrowed only if E and D agree)
CREF = 2.0 ** -10
LINES = {"f_side": 10.0, "f_ratio": (1.8, 2.3), "k_ratio": (3.6, 4.4), "theta": 0.8, "eps_a": 0.1, "eps_b": 0.40,
         "g2": 3.3, "opposite": 4.4, "s_b": 0.1, "t1": 0.1, "t2": 0.005, "t3": 0.1, "estar": 1.1, "far_spread": 0.1,
         "t7_differ": 1e-3, "ulp_factor": 100.0,
         "c_cost": 0.125, "cp_min": 2.0 ** -8, "t6": 0.02}
T2_Q = 256                                            # the Q of D's 99.2 table (scan rows; 300 and above)
T2_TABLE = {1e3: (4.37e-03, 4.21e-03, 4.57e-03, 5.12e-03), 1e5: (1.11e-03, 1.01e-03, 9.13e-04, 8.42e-04)}  # 99.2, C in CE
WORDS = {"b_ok": "模型（この配置）の中で、√密度比の型と合う", "b_no": "合わない（傾き %.3f）", "b_undecided": "決められない（幅が線をまたぐ）",
         "unread": "読めない", "unread_ref": "読めない（参照）", "unread_fine": "読めない（細かい側に届かない）"}


# ---------------------------------------------------------------- D's code
def check_dcode(d):
    """T4 (first half): the SHA-256 of the seven files. Returns {file: (ok, sha)}."""
    out = {}
    for f, want in DFILES.items():
        p = os.path.join(d, f)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
        out[f] = (got == want, got)
    return out


def load_d(d):
    """D's 482_133 (which loads 482_129 -> 128 -> 127 -> 125, 126) from the checked directory; returns (P133, P129)."""
    bad = [f for f, (ok, _) in check_dcode(d).items() if not ok]
    if bad:
        raise RuntimeError("D の台本のファイルが commit %s の物と違う：%s" % (DCOMMIT[:7], bad))
    saved = list(sys.path)                        # D's scripts put the design checkout first on sys.path: restored
    try:                                           # after loading (else this package's own `prototypes` is shadowed,
        for p in (d, os.path.dirname(os.path.dirname(d))):          # e.g. in spawned workers)
            if p not in sys.path:
                sys.path.insert(0, p)
        spec = importlib.util.spec_from_file_location("d482_133", os.path.join(d, "482_133_band_pressure_theory.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod, mod.P129


def region_masks(n=NGRID):
    """D 7534515595 (as 482_133 measure_far at 92feead): columns j of the 4 blocks of N; the front edge column 3N/8 + 1
    and the back edge column N/8 + 1 after one cell; near = distance <= 2; far = distance >= 4 from both, outside the
    band (columns N/8 .. 3N/8)."""
    jf, jb = 3 * n // 8 + 1, n // 8 + 1
    dist = lambda j, j0: min((j - j0) % n, (j0 - j) % n)                         # noqa: E731
    out = np.array([not (n // 8 <= j < 3 * n // 8 + 1) for j in range(n)])
    return {"front": np.array([dist(j, jf) <= 2 for j in range(n)]),
            "back": np.array([dist(j, jb) <= 2 for j in range(n)]),
            "far": np.array([dist(j, jf) >= 4 and dist(j, jb) >= 4 for j in range(n)]) & out}


def regional(v, n=NGRID):
    """{region: {"all", "u", "v"}}: the root of the sum of squares over the region's columns (u: the first 2N, v: the
    last 2N of the vector of length 4N)."""
    mk = region_masks(n)
    sq = (np.asarray(v) ** 2).reshape(4, n)
    out = {}
    for name, m in mk.items():
        out[name] = {"all": math.sqrt(float(sq[:, m].sum())), "u": math.sqrt(float(sq[:2, m].sum())),
                     "v": math.sqrt(float(sq[2:, m].sum()))}
    return out


def r_poisson(m, n=NGRID):
    """The discrete Poisson factor per cell for the wave number m: the smaller root of r + 1/r = 4 - 2 cos(2 pi m / n)."""
    return math.exp(-math.acosh(2.0 - math.cos(2.0 * math.pi * m / n)))


def march_m(P129, m, n=NGRID, ic="L"):
    """As D's 482_133 march_m (92feead): P129.march with the wave number m, its own cache keyed with m (D's P129.march
    caches without m)."""
    cache = {}

    def march(rho, C, form, q=1):
        key = (rho, C, form, q)
        if key not in cache:
            B = P129.P125.get(n, rho, m, C)
            g = np.sqrt(B.mass(0)) * B.x0(ic)
            n0 = float(np.linalg.norm(g))
            for k in range(B.nc):
                g = P129.gmap(B, k, form, q, None) @ g
            cache[key] = B.Sb @ g / n0
        return cache[key]
    return march


def march_p_mass_ulp(P129, m, n=NGRID, ic="L", seeds=(0, 1, 2, 3, 4)):
    """(i'') E 7535012223: form P with every mass (D's BandF._m, all k) moved by +-1 ulp (relative, random signs), five
    seeds; returns a function (rho, C) -> the five outputs. D's files are not changed: a shallow copy of D's band object
    gets its own perturbed mass table (flux and the step read the mass through B.mass)."""
    import copy

    def run(rho, C):
        B0 = P129.P125.get(n, rho, m, C)
        outs = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            B = copy.copy(B0)
            B._m = {k: B0.mass(k) * (1.0 + np.finfo(float).eps * rng.choice((-1.0, 1.0), B0.mass(k).size))
                    for k in range(B0.nc + 1)}
            g = np.sqrt(B.mass(0)) * B.x0(ic)
            n0 = float(np.linalg.norm(g))
            for k in range(B.nc):
                g = P129.gmap(B, k, "P", 1, None) @ g
            outs.append(B.Sb @ g / n0)
        return outs
    return run


def t9(P129, n=NGRID):
    """T9 (E 7534952753 4): the march's output is Sb g (482_74 shift_back): a unit vector at index j goes to j - 1
    (periodic), in every block of N -- so the output index i is the start column i. Returns ok and the map."""
    Sb = P129.P125.get(n, 1e3, 4, 0.25).Sb
    got = {}
    ok = Sb.shape == (4 * n, 4 * n)
    for b in range(4):
        for j in UNIT_COLS:
            e = np.zeros(4 * n)
            e[b * n + j] = 1.0
            out = np.nonzero(Sb @ e)[0]
            want = b * n + (j - 1) % n
            got["%d_%d" % (b, j)] = [int(x) for x in out]
            ok = ok and list(out) == [want]
    return {"ok": bool(ok), "map": got, "reading": "戻り値の添字 i ＝ 始めの時刻の列 i ＝ 終わりの時刻の物理の列 i + 1（各塊で同じ）"}


class Model:
    """The quantities of one configuration (rho, m) over a march (rho, C, form, q)."""

    def __init__(self, march, rho, m=4, perturbed=None):
        self.march, self.rho, self.m, self.perturbed = march, rho, m, perturbed

    def x(self, C, q):
        return self.march(self.rho, C, "P") if q == 1 else self.march(self.rho, C, "Ppi", q)

    def n(self, a, b):
        return float(np.linalg.norm(a - b))

    def rows(self):
        """Every quantity the readings use (the ladder of one configuration), with the regional parts."""
        r = {"rho": self.rho, "m": self.m, "D_pi": {}, "E2": {}, "E": {}, "S": {}, "Dq": {}, "dQ": {},
             "reg": {"E": {}, "E2": {}, "S": {}, "Dq": {}}}
        xr, xr2 = self.x(CREF, QREF), self.x(CREF, QCHK)
        for C in CS:
            r["D_pi"][C] = self.n(self.x(C, 1), self.x(C, QREF))
            r["E2"][C] = self.n(self.x(C, QREF), self.x(C / 2, QREF))
            for q in QS:
                r["S"][(q, C)] = self.n(self.x(C, q), self.x(C / 2, q))
                r["Dq"][(q, C)] = self.n(self.x(C, q), self.x(C, QREF))
                r["reg"]["S"][(q, C)] = regional(self.x(C, q) - self.x(C / 2, q))
                r["reg"]["Dq"][(q, C)] = regional(self.x(C, q) - self.x(C, QREF))
        for C in CE:
            for q in QS + (QREF,):
                r["E"][(q, C)] = self.n(self.x(C, q), xr)
                r["reg"]["E"][(q, C)] = regional(self.x(C, q) - xr)
                r["reg"]["E2"][(q, C)] = regional(self.x(C, q) - xr2)
        for C in CF + (CF[-1] / 2,):                    # T1 for D_pi (C in CF) and E2 (C and C/2 in CF + 2^-9)
            r["dQ"][C] = self.n(self.x(C, QREF), self.x(C, QCHK))
        r["ref_dQ"] = self.n(xr, xr2)
        r["ref_dC"] = self.n(xr, self.x(CREF / 2, QREF))
        r["t5"] = {C: self.n(self.x(C, 1), self.march(self.rho, C, "Ppi", 1)) / float(np.linalg.norm(self.x(C, 1)))
                   for C in (0.25, 0.03125)}
        r["t5s"] = {C: 0.5 * r["D_pi"][C] / float(np.linalg.norm(self.x(C, 1))) for C in (0.25, 0.03125)}  # E 7534883908
        r["t5s_pi2"] = {C: self.n(self.x(C, 1), self.x(C, 2)) / float(np.linalg.norm(self.x(C, 1))) for C in (0.25, 0.03125)}
        if self.perturbed is not None:                  # E (i''): P's output moved by +-1 ulp of the masses (5 seeds)
            r["t5_ulp"] = {C: max(self.n(self.x(C, 1), y) for y in self.perturbed(self.rho, C)) / float(np.linalg.norm(self.x(C, 1)))
                           for C in (0.25, 0.03125)}
        r["probe"] = {(0.25, 1): self.x(0.25, 1), (0.25, 4): self.x(0.25, 4)}   # T8: two small points kept raw
        if self.rho in T2_TABLE and self.m == 4:          # T2 at the table's own Q = 256 (D's 99.2), not the new QREF
            r["t2_dpi"] = {C: self.n(self.x(C, 1), self.x(C, T2_Q)) for C in CE}
        d = self.x(0.125, 1) - self.x(0.125, QREF)
        col = np.sqrt((d ** 2).reshape(4, NGRID).sum(axis=0))
        jf = 3 * NGRID // 8 + 1
        prof = [float(col[(jf + k) % NGRID]) for k in T6_K]
        r["t6"] = {"ratios": [prof[i + 1] / prof[i] if prof[i] else None for i in range(4)], "r": r_poisson(self.m)}
        return r


# ---------------------------------------------------------------- tool rows
def t1(r):
    """T1 (7529895810 1): the reference's change (Q x 4, C_ref / 2) <= 0.1 x the least value of each column's range."""
    L = LINES["t1"]
    e_min = min(r["E"][(q, C)] for q in QS for C in CE)
    d_min = min(r["D_pi"][C] for C in CF)
    k_min = min(r["E2"][C] for C in CK)
    dq_f = max(r["dQ"][C] for C in CF)
    dq_k = max(max(r["dQ"][C], r["dQ"][C / 2]) for C in CK)
    return {"E": max(r["ref_dQ"], r["ref_dC"]) <= L * e_min, "f_inf": dq_f <= L * d_min, "K2": dq_k <= L * k_min,
            "values": {"ref_dQ": r["ref_dQ"], "ref_dC": r["ref_dC"], "E_min": e_min, "dQ_f": dq_f, "D_pi_min": d_min,
                       "dQ_k": dq_k, "E2_min": k_min}}


def t2(r):
    """T2: D's 99.2 table (D_pi / C at CE, relative <= 0.5 %); D's script reproducing itself, not a validity row."""
    tab = T2_TABLE.get(r["rho"])
    if tab is None:
        return None
    dp = r.get("t2_dpi")
    if dp is None:
        return {"ok": False, "why": "Q = 256 の D_π が無い"}
    rel = [abs(dp[C] / C / v - 1.0) for C, v in zip(CE, tab)]
    return {"ok": max(rel) <= LINES["t2"], "rel": rel}


def t6(r):
    """T6 (A 7534798983 3): the light-side column amplitude ratios (k = 4 .. 8 from the front edge) within +-2 % of r(m)."""
    t = r["t6"]
    return {"ok": all(x is not None and abs(x / t["r"] - 1.0) <= LINES["t6"] for x in t["ratios"]), **t}


def t5(r):
    """T5: P(1) vs P, the roundoff line from roundline (F 7534844208; #593), Line("matrix", ratio = rho, n = N), and the
    quantity / line <= 0.1 (roundline.precheck)."""
    line = RL.Line("matrix", ratio=r["rho"], n=NGRID)
    v = max(r["t5"].values())
    pre_ok, table = RL.precheck({"T5": (line, v)})
    sens = r.get("t5s") or {}
    seen = {"%g" % C: not RL.ok(line, d) for C, d in sens.items()}   # an artificial 0.5 D_pi difference is detected
    over = {"%g" % C: d / line.value for C, d in (r.get("t5s_pi2") or {}).items()}   # E 7534952753 3: P vs Ppi(2) / line
    ulp = r.get("t5_ulp") or {}
    in_ulp = {"%g" % C: r["t5"][C] <= LINES["ulp_factor"] * ulp[C] for C in ulp if C in r["t5"]}   # (i''): <= 100 x the motion
    words = []
    if not (sens and all(seen.values())):
        words.append("同一の証拠にならない（0.5 D_π を見ない：%s）" % [c for c, s_ in seen.items() if not s_])
    if not (ulp and all(in_ulp.values())):
        words.append("同一の証拠にならない（質量の 1 ulp の動きの 100 倍の外：%s）。「q = 1 は形 P」とは書かない" % [c for c, s_ in in_ulp.items() if not s_])
    weak = [c for c, x in over.items() if x < 10.0]
    if weak:
        words.append("同一の証拠として弱い（Pπ(2) との差 ÷ 線 < 10：%s）" % weak)
    return {"ok": RL.ok(line, v) and pre_ok and bool(sens) and all(seen.values()) and bool(ulp) and all(in_ulp.values()),
            "values": r["t5"], "line": line.to_json(), "over_line": v / line.value,
            "sensitivity": {"half_D_pi": sens, "detected": seen, "Ppi2_over_line": over}, "ulp_motion": ulp,
            "in_ulp_digit": in_ulp, "words": words}


# ---------------------------------------------------------------- readings (the spec's rows)
def read_finf(r):
    """f_inf: D_pi / C at C in CF with C rho >= 10 and D_pi(C) / D_pi(C/2) in [1.8, 2.3]: (min, max, [C]) or None."""
    lo, hi = LINES["f_ratio"]
    cs = [C for C in CF if C * r["rho"] >= LINES["f_side"] and lo <= r["D_pi"][C] / r["D_pi"][C / 2] <= hi]
    if not cs:
        return None
    v = [r["D_pi"][C] / C for C in cs]
    return {"min": min(v), "max": max(v), "C": cs}


def read_k2(r, finf_max):
    """K2: E2 / (3/4 C^2) at C in CF with E2(C) / E2(C/2) in [3.6, 4.4] and T3 (f_inf C / Q <= 0.1 E2)."""
    lo, hi = LINES["k_ratio"]
    cs, drop = [], []
    for C in CK:
        if not lo <= r["E2"][C] / r["E2"][C / 2] <= hi:
            continue
        if finf_max is not None and finf_max * C / QREF > LINES["t3"] * r["E2"][C]:
            drop.append(C)
            continue
        cs.append(C)
    if not cs:
        return None
    v = [r["E2"][C] / (0.75 * C * C) for C in cs]
    return {"min": min(v), "max": max(v), "C": cs, "t3_dropped": drop}


def slope_b(per):
    """per: {rho: (f_inf (min, max), K2 (min, max))} of the readable ratios. s_b (least squares of log(f/K) on log rho,
    geometric means), the neighbours' slopes, the range from the ends, and the word."""
    rs = sorted(per)
    if len(rs) < 3:
        return {"word": WORDS["unread"], "n": len(rs)}
    lx = np.log10(rs)

    def fit(vals):
        return float(np.polyfit(lx, np.log10(vals), 1)[0])
    mid = [math.sqrt(per[r][0][0] * per[r][0][1]) / math.sqrt(per[r][1][0] * per[r][1][1]) for r in rs]
    s = fit(mid)
    ends = [fit([per[r][0][i] / per[r][1][j] for r in rs]) for i in (0, 1) for j in (0, 1)]
    lo, hi = min(ends + [s]), max(ends + [s])
    L = LINES["s_b"]
    if hi <= L and lo >= -L:
        w = WORDS["b_ok"]
    elif lo > L or hi < -L:
        w = WORDS["b_no"] % s
    else:
        w = WORDS["b_undecided"]
    nb = [float((math.log10(mid[i + 1]) - math.log10(mid[i])) / (lx[i + 1] - lx[i])) for i in range(len(rs) - 1)]
    return {"s_b": s, "range": [lo, hi], "neighbours": nb, "word": w, "n": len(rs)}


def read_order(r, q):
    """Column 1: S(C)/S(C/2) on the fine side (C rho / q <= theta), C and C/2 both there; >= 2 such C or 'unread'."""
    rho = r["rho"]
    cs = [C for C in CS if C * rho / q <= LINES["theta"] and (q, C / 2) in r["S"]]
    ratios = {C: r["S"][(q, C)] / r["S"][(q, C / 2)] for C in cs}
    if len(ratios) < 2:
        return {"word": WORDS["unread_fine"], "ratios": ratios}
    return {"ratios": ratios, "order": {C: math.log2(v) for C, v in ratios.items()}}


def side(C, rho, q):
    v = C * rho / q
    return "i" if v >= LINES["f_side"] else ("iii" if v <= LINES["theta"] else "ii")


def read_3b(r):
    """3b: per q, the C in CE whose S ratio < 3.3 (marked 'opposite' over 4.4: not used), by side (i) / (ii) / (iii);
    the needed q = the least q with no (i) or (iii) failure."""
    rows, need = {}, None
    for q in QS:
        fails, marks = [], []
        for C in CE:
            v = r["S"][(q, C)] / r["S"][(q, C / 2)]
            if v > LINES["opposite"]:
                marks.append(C)
            elif v < LINES["g2"]:
                fails.append((C, side(C, r["rho"], q), v))
        rows[q] = {"fails": fails, "opposite": marks}
        if need is None and not any(s in ("i", "iii") for _, s, _ in fails):
            need = q
    return {"rows": rows, "need": need if need is not None else "> %d" % QS[-1], "width": 4}


def read_3a(r):
    out = {}
    for C in CE:
        lim = (1.0 + LINES["eps_a"]) * r["E"][(QS[-1], C)]        # E 7534883908: E^(Q) = the ladder's last, E^(256)
        q = next((q for q in QS if r["E"][(q, C)] <= lim), None)
        out[C] = q if q is not None else "> %d" % QS[-1]
    return out


def qstar(rho, finf, k2):
    """q* = sqrt(rho f_inf / (theta eps_b K2)) and the rho-free floor 32 f_inf / (eps_b K2) (C = 1/32)."""
    th, eb = LINES["theta"], LINES["eps_b"]
    return {"q_star": math.sqrt(rho * finf / (th * eb * k2)), "floor": 32.0 * finf / (eb * k2)}


def cost_cp(e1, estar):
    """e1: {C: E^1(C)} for C in the range (coarse -> fine). The coarsest C with e1 <= E* at it and every finer C."""
    cs = sorted(e1, reverse=True)
    for i, C in enumerate(cs):
        if all(e1[c] <= estar for c in cs[i:]):
            return C
    return None


# ---------------------------------------------------------------- jobs
def code_key(dcode):
    """The SHA-256 over this script and D's seven files: the store's key (T8, E 7534952753 5). The script's bytes carry
    Q / QCHK, the C and q ladders, the configurations and the regions' definition; the file name adds rho and m. A record
    of other code is never read."""
    h = hashlib.sha256(open(os.path.abspath(__file__), "rb").read())
    for f in sorted(DFILES):
        h.update(open(os.path.join(dcode, f), "rb").read())
    return h.hexdigest()


def ratio_job(args):
    """One configuration (rho, m) in its own process (1 thread): the ladder's quantities and the per-configuration
    tool rows. With a store (a directory), the result is kept as <key>_<rho>_m<m>.pkl and read back by a later call of
    the same code (the heavy reference Pi(4096) is computed once for --tools and the run)."""
    import pickle
    dcode, rho, m = args[:3]
    store = args[3] if len(args) > 3 else None
    path = os.path.join(store, "%s_%g_m%d.pkl" % (code_key(dcode)[:16], rho, m)) if store else None
    if path and os.path.exists(path):
        r = pickle.load(open(path, "rb"))
        _, P129 = load_d(dcode)                       # T8 (E 7534952753 5): two small points computed anew, bit for bit
        mar = P129.march if m == 4 else march_m(P129, m)
        fresh = {k: (mar(rho, k[0], "P") if k[1] == 1 else mar(rho, k[0], "Ppi", k[1])) for k in r.get("probe", {})}
        if r.get("probe") and all(np.array_equal(fresh[k], v) for k, v in r["probe"].items()):
            r["read_back"] = True
            r["t8"] = {"ok": True, "points": [list(k) for k in r["probe"]]}
            return r
        os.remove(path)                               # the store is not used (recomputed below)
    _, P129 = load_d(dcode)
    t0, c0 = time.perf_counter(), time.process_time()
    mar = P129.march if m == 4 else march_m(P129, m)          # m = 4: D's own march (T2 reproduces D's table)
    r = Model(mar, rho, m, perturbed=march_p_mass_ulp(P129, m)).rows()
    xr = mar(rho, CREF, "Ppi", QREF)
    e1 = {C: float(np.linalg.norm(mar(rho, C, "P") - xr)) for C in CS if C >= LINES["cp_min"]}
    r["E1_cost"] = e1
    r["wall_s"], r["cpu_s"] = time.perf_counter() - t0, time.process_time() - c0
    r["read_back"] = False
    if path:
        tmp = path + ".tmp"
        pickle.dump(r, open(tmp, "wb"))
        os.replace(tmp, path)
    return r


def _json_default(o):
    """For json.dump: numpy arrays (the T8 probes) as lists, numpy scalars as floats."""
    if hasattr(o, "tolist"):
        return o.tolist()
    return float(o)


def _jsonable(r):
    def k(x):
        return "%s_%g" % x if isinstance(x, tuple) else "%g" % x if isinstance(x, float) else str(x)

    def conv(v):
        if isinstance(v, dict):
            return {k(a): conv(b) for a, b in v.items()}
        return v
    return conv(r)


def tools(dcode, workers=len(CONFIGS), store=None, dmarch=None):
    """T1 .. T5 (one process per density ratio for T1 / T2 / T5; T4 in this process)."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    ok, info = {}, {}
    sh = check_dcode(dcode)
    P133, P129 = load_d(dcode)
    d_ok = {}
    for name, mod in (("482_129", P129), ("482_133", P133)):
        res = mod.tools()
        d_ok[name] = {k_: bool(v) for k_, v in res.items()}
    ok["T4"] = all(v for v, _ in sh.values()) and all(all(v.values()) for v in d_ok.values())
    info["T4"] = {"sha": {f: s for f, (_, s) in sh.items()}, "d_tools": d_ok, "commit": DCOMMIT, "march_m_source": MARCH_M_SOURCE}
    info["T9"] = t9(P129)
    ok["T9"] = info["T9"]["ok"]
    info["T7"] = t7(P129)
    info["T7"]["m2_vs_D"] = t7_m2(P129, dmarch) if dmarch else {"ok": False, "why": "--dmarch が無い"}
    ok["T7"] = info["T7"]["ok"] and info["T7"]["m2_vs_D"]["ok"]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        rs = list(ex.map(ratio_job, [(dcode, rho, m, store) for rho, m in CONFIGS]))
    info["T1"] = {ckey(r): t1(r) for r in rs}
    info["T2"] = {ckey(r): t2(r) for r in rs if r["m"] == 4 and t2(r) is not None}   # at Q = T2_Q (the table's Q)
    info["T5"] = {ckey(r): t5(r) for r in rs}
    info["T6"] = {ckey(r): t6(r) for r in rs}
    info["T8"] = {ckey(r): r.get("t8", {"ok": True, "points": None, "note": "読み直していない（新しく計算した）"}) for r in rs}
    ok["T8"] = all(v["ok"] for v in info["T8"].values())
    ok["T6"] = all(v["ok"] for v in info["T6"].values())
    ok["T1"] = all(v["E"] and v["f_inf"] and v["K2"] for v in info["T1"].values())
    ok["T2"] = all(v["ok"] for v in info["T2"].values())
    ok["T5"] = all(v["ok"] for v in info["T5"].values())
    ok["T3"] = True                                   # T3 is applied per C inside read_k2 (dropped C recorded)
    return ok, info, rs


def t7_m2(P129, dmarch):
    """T7 (E 7534883908): A's march_m at m = 2 is bit for bit D's march_m of 482_133 at MARCH_M_SOURCE (read here only,
    its SHA-256 checked; the script's body does not import it)."""
    f = os.path.join(dmarch, MARCH_M_SOURCE["file"])
    if hashlib.sha256(open(f, "rb").read()).hexdigest() != MARCH_M_SOURCE["sha256"]:
        return {"ok": False, "why": "SHA-256 が違う"}
    saved = list(sys.path)
    try:
        for p in (dmarch, os.path.dirname(os.path.dirname(dmarch))):
            sys.path.insert(0, p)
        spec = importlib.util.spec_from_file_location("d482_133b", f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    mine = march_m(P129, 2)
    same = True
    for C in (0.25, 0.03125):
        for q in (1, 16):
            form = "P" if q == 1 else "Ppi"
            same = same and bool(np.array_equal(mine(1e3, C, form, q), mod.march_m(1e3, C, form, q, None, 2)))
    return {"ok": same, "same_bits": same}


def t7(P129):
    """T7 (A 7534852125 3): A's march_m at m = 4 is bit for bit D's march (rho 1e3, C = 1/4, 1/32, q = 1, 16), and m = 2
    differs from m = 4 (|x2 - x4| / |x4| >= 1e-3): the cache is keyed with m."""
    m4, m2 = march_m(P129, 4), march_m(P129, 2)
    same, differ = True, []
    for C in (0.25, 0.03125):
        for q in (1, 16):
            form = "P" if q == 1 else "Ppi"
            a, b = m4(1e3, C, form, q), (P129.march(1e3, C, "P") if q == 1 else P129.march(1e3, C, "Ppi", q))
            same = same and bool(np.array_equal(a, b))
            differ.append(float(np.linalg.norm(m2(1e3, C, form, q) - a) / np.linalg.norm(a)))
    return {"ok": same and min(differ) >= LINES["t7_differ"], "same_bits": same, "differ": differ}


def ckey(r):
    return "%g_m%d" % (r["rho"], r["m"])


def read_regions(r):
    """The regional columns (D 7534515595): per (q, C) the region's E (two references), D^q, S and the halving ratio
    of S per region; the far region's spread between the two references (|E_QREF - E_QCHK| / E_QREF); the column-1 rule per region."""
    out = {"E": {}, "S": {}, "Dq": {}}
    for (q, C), v in r["reg"]["E"].items():
        w = r["reg"]["E2"][(q, C)]
        row = {}
        for g in REGIONS:
            sp = abs(v[g]["all"] - w[g]["all"]) / v[g]["all"] if v[g]["all"] else None
            row[g] = {"ref%d" % QREF: v[g], "ref%d" % QCHK: w[g], "spread": sp}
            if g == "far" and not (sp is not None and sp <= LINES["far_spread"]):
                row[g]["word"] = "読めない（基準に依る）"
        out["E"]["%d_%g" % (q, C)] = row
    for (q, C), v in r["reg"]["S"].items():
        nxt = r["reg"]["S"].get((q, C / 2))
        out["S"]["%d_%g" % (q, C)] = {g: {"value": v[g], "ratio": v[g]["all"] / nxt[g]["all"] if nxt and nxt[g]["all"] else None}
                                      for g in REGIONS}
    for (q, C), v in r["reg"]["Dq"].items():
        out["Dq"]["%d_%g" % (q, C)] = v
    out["order"] = {}
    for q in QS:                                     # column 1's rule, region by region (A 7534852125 1)
        for g in REGIONS:
            cs = [C for C in CS if C * r["rho"] / q <= LINES["theta"] and (q, C / 2) in r["reg"]["S"]]
            rat = {"%g" % C: r["reg"]["S"][(q, C)][g]["all"] / r["reg"]["S"][(q, C / 2)][g]["all"] for C in cs
                   if r["reg"]["S"][(q, C / 2)][g]["all"]}
            out["order"]["%d_%s" % (q, g)] = rat if len(rat) >= 2 else WORDS["unread_fine"]
    return out


def read_all(rs):
    per, out = {}, {}
    for r in rs:
        t = t1(r)
        f = read_finf(r) if t["f_inf"] else None
        k = read_k2(r, f["max"] if f else None) if t["K2"] else None
        row = {"T1": t, "f_inf": f if f else WORDS["unread_ref"] if not t["f_inf"] else WORDS["unread"],
               "K2": k if k else WORDS["unread_ref"] if not t["K2"] else WORDS["unread"],
               "order": {q: read_order(r, q) for q in QS}, "3b": read_3b(r),
               "regions": read_regions(r) if t6(r)["ok"] else "読めない（場の形）",
               "scope": "この配置（N = %d・a = 0・m = %d）・この基準（Pπ(Q)、Q = %d〔場所の欄は 1024 も〕、C_参 = 2⁻¹⁰）での観測" % (NGRID, r["m"], QREF)}
        if t["E"]:
            row["E"] = {"%d_%g" % qc: v for qc, v in r["E"].items()}
            row["3a"] = read_3a(r)
            estar = LINES["estar"] * r["E"][(QS[-1], LINES["c_cost"])]
            row["cost_choice"] = {"E_star": estar, "C_P": cost_cp(r["E1_cost"], estar),
                                  "q_eps_1_8": row["3a"][LINES["c_cost"]]}
        else:
            row["E"] = row["3a"] = row["cost_choice"] = WORDS["unread_ref"]
        if f and k:
            if r["m"] == 4:
                per[r["rho"]] = ((f["min"], f["max"]), (k["min"], k["max"]))
            row["q_star"] = qstar(r["rho"], f["max"], k["min"])
        out[ckey(r)] = row
    out["b"] = slope_b(per)                            # m = 4 (5 ratios); m = 2 has 2 ratios: no slope
    return out


def cost_rows(P129, choices):
    """Column 4's times (7529895810 6): after the ladder, one process, (i) and (ro) alternating, 3 times each; a fresh
    cache before every run so each run is computed; perf_counter / process_time; loadavg before / after. choices: keyed
    by ckey ("<rho>_m<m>")."""
    out = {}
    for key, ch in choices.items():
        if not isinstance(ch, dict) or ch["C_P"] is None or not isinstance(ch["q_eps_1_8"], int):
            out[key] = {"word": "届かない（比を作らない）", "choice": ch}
            continue
        rho, m = float(key.split("_m")[0]), int(key.split("_m")[1])
        runs = {"i": [], "ro": []}
        for _ in range(3):
            for arm, (C, form, q) in (("i", (ch["C_P"], "P", 1)), ("ro", (LINES["c_cost"], "Ppi", ch["q_eps_1_8"]))):
                P129._SOL.clear()
                mar = march_m(P129, m)                       # a fresh cache (same values as D's march at m = 4: T7)
                l0 = open("/proc/loadavg").read().split()[:3]
                t0, c0 = time.perf_counter(), time.process_time()
                mar(rho, C, form, q)
                runs[arm].append({"wall": time.perf_counter() - t0, "cpu": time.process_time() - c0,
                                  "load": [l0, open("/proc/loadavg").read().split()[:3]]})
        steps = {"i": round(1 / ch["C_P"]), "ro": round(1 / LINES["c_cost"])}
        out[key] = {"choice": ch, "runs": runs, "steps": steps, "sub_solves": {"i": steps["i"], "ro": steps["ro"] * ch["q_eps_1_8"]},
                    "wall_min": {a: min(x["wall"] for x in v) for a, v in runs.items()},
                    "cpu_min": {a: min(x["cpu"] for x in v) for a, v in runs.items()},
                    "spread": {a: max(x["wall"] for x in v) / min(x["wall"] for x in v) for a, v in runs.items()}}
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dcode = argv[argv.index("--dcode") + 1]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    store = argv[argv.index("--store") + 1] if "--store" in argv else None
    dmarch = argv[argv.index("--dmarch") + 1] if "--dmarch" in argv else None
    if store:
        os.makedirs(store, exist_ok=True)
    if argv[:1] == ["--tools"]:
        ok, info, _ = tools(dcode, store=store, dmarch=dmarch)
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(_jsonable(info), ensure_ascii=False, default=_json_default), flush=True)
        return 0 if all(ok.values()) else 1
    outdir, out = argv[0], argv[1]
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    ok, info, rs = tools(dcode, store=store, dmarch=dmarch)
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    print("READ_BACK %d of %d" % (sum(bool(r.get("read_back")) for r in rs), len(rs)), flush=True)
    for r in rs:
        json.dump(_jsonable(r), open(os.path.join(outdir, "rho_%s.json" % ckey(r)), "w"), default=_json_default)
    rec = {"tools": ok, "tools_info": _jsonable(info), "lines": LINES, "dcommit": DCOMMIT, "parallel": len(CONFIGS),
           "code_key": code_key(dcode), "read_back": sum(bool(r.get("read_back")) for r in rs),
           "spec": "#482 A 7529811620・7529817115・7529895810（D 7529429152・7529743154・7529837883、E 7529878087・7529955911）",
           "disclosure": "流す前の --tools の出力（道具の行）で、E・D_π・E₂ の最小の桁を見た（数の欄は読んでいない。E 7534855232）。"
                         "T6 の窓は、小さな設定（Q = 8・C = 1/8・密度比 1e3）の通しを見てから k = 4〜8 を k = 6〜10 に替えた（本の値は見ていない。E 7534952753 1）。"
                         "T5 の線は手の 1e-12 から roundline に替え、質量の ±1 ulp（5 通り）の動きの 100 倍と感度の行を足した（E 7534952753 2・3 と、(i') が小さな設定で外れた後の E の (i'')、#482 の改善 7534956152）",
           "note": "G2 の模型（D の 89〜99 節の時間の形 P・Pπ(q)。CCD ではなく、CCD から導いた作用素でもない）。1 つの配置"
                   "（平らで格子にそろう帯・波数 4・a = 0・N = 32）。模型の結果は、実際の二相流の性質ではない。T2 は D の台本の自己再現"}
    reads = read_all(rs)
    rec["reads"] = _jsonable(reads)
    print("stage=ladder %.0fs B=%s" % (time.time() - t0, reads["b"].get("word")), flush=True)
    _, P129 = load_d(dcode)
    rec["cost"] = _jsonable(cost_rows(P129, {k_: v.get("cost_choice") for k_, v in reads.items() if k_ != "b"}))
    rec["ladder"] = {"%g" % r["rho"]: {"wall_s": r["wall_s"], "cpu_s": r["cpu_s"]} for r in rs}
    rec["seconds"] = time.time() - t0
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=_json_default, indent=1, sort_keys=True)
    print("stage=done %.0fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
