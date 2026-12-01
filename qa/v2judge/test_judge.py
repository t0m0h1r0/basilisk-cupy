"""Injection tests of judge.py on synthetic records of the 430 planned runs.  python test_judge.py"""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import judge as J

N0 = 1e-14
rng = np.random.default_rng(0)


def seeded_series(dt, t_long, amp0, sigma, noise=N0, df=1e-12, blow_at=None):
    n = J.nsteps(t_long, dt)
    t = dt * np.arange(1, n + 1)
    x = amp0 * np.exp(sigma * t) + noise * rng.uniform(0.7, 1.0, n)
    a = np.column_stack([t, x, np.full(n, df), x, np.full(n, math.exp(sigma * dt))])
    if blow_at is not None:
        a = a[t <= blow_at]
    return {"series": a, "steps": len(a), "steps_planned": n, "blew": None if blow_at is None else "stopped", "dt": dt,
            "div_max_t8": 1e-13}


def seeded(dtn, n, t_long, sigma=-0.2, one_seed=False, s1=1e-12, **kw):
    dt = dtn / n
    S0 = seeded_series(dt, t_long, 0.0, 0.0)
    att = {"s1": s1, "S1": seeded_series(dt, t_long, s1, sigma, **kw)}
    if not one_seed:
        att["S2"] = seeded_series(dt, t_long, 10 * s1, sigma, **kw)
    return {"S0": S0, "attempts": [att], "commit": "abc1234"}


def line(t_end, n, vals, ncols):
    dt = t_end / n
    return [(dt * (i + 1),) + vals for i in range(n)]


def clean():
    R = {}
    for ident in J.planned():
        row = ident[0]
        key = "|".join([row] + [str(x) for x in ident[1:]])
        if row == "W1":
            n, tol = int(ident[1]), ident[2]
            dt = 0.25 / n
            steps = J.nsteps(1 / 0.37, dt)
            ser = [(dt * (i + 1), 1e-14, 0.0, 1e-13, 1e-13) for i in range(steps)]
            r = {"kw": dict(n=n, tol=tol), "series": ser, "steps": steps, "dev_max": 1e-14, "mass_max": 0.0, "div_max": 1e-13, "momentum_max": 1e-13}
        elif row in ("W2", "W2a"):
            if row == "W2":
                layer, U, v, n = ident[1], ident[2], ident[3], int(ident[4])
                dt, t_end = 0.25 / n, 10.0
                kw = dict(layer=layer, U=list(U), viscous=v, n=n)
            else:
                U, v, n, cfl = ident[1], ident[2], int(ident[3]), ident[4]
                dt = cfl / n / max(abs(U[0]), abs(U[1]))
                t_end = max(10.0, 600 * dt)
                kw = dict(U=list(U), viscous=v, n=n, cfl=cfl)
            steps = J.nsteps(t_end, dt)
            ser = [(dt * (i + 1), 1e-14, 0.0, 1e-13, 1e-13) for i in range(steps)]
            if row == "W2":
                ser = ser[:: max(1, steps // 2000)]
            r = {"kw": kw, "series": ser, "steps": steps, "dev_max": 1e-14, "mass_max": 0.0, "momentum_max": 1e-13, "div_max": 1e-13}
        elif row == "W3":
            kind, ratio, pos, n, shear = ident[1], ident[2], ident[3], int(ident[4]), ident[5]
            r = {"kw": dict(kind=kind, ratio=list(ratio), position=pos, n=n, shear=shear), "tau": 0.5, "steps": J.nsteps(0.5, 0.069 / n),
                 "errors": [{"max": 1.0 / n ** 2, "L2": 0.5 / n ** 2}] * 3, "div_max": 1e-13}
        elif row in ("W4", "W4r", "W4p"):
            n, ratio, visc, off, dtn = int(ident[1]), ident[2], ident[3], ident[4], ident[5]
            t_long = 16.0 if (ratio == 1000.0 and off == 0.0 and dtn in (0.098, 0.057, 0.031) and row != "W4p") else 8.0
            one = row == "W4r" and dtn in (0.29, 0.5, 1.0)
            if row == "W4p" or dtn in (0.0098, 0.031, 0.057):
                r = {"error": "not generated (kept small)"} if row == "W4p" else None
            if row != "W4p":
                r = seeded(dtn, n, t_long, one_seed=one)
            r["kw"] = {"cfg": dict(n=n, ratio=ratio, visc=visc, offset=off, dtn=dtn)}
        else:
            V, n, seed = ident[1], int(ident[2]), ident[3]
            t = np.linspace(0.01, 20, 2000)
            x = N0 * rng.uniform(0.7, 1.0, t.size) + seed * np.exp(-0.1 * t)
            r = {"kw": dict(V=V, n=n, seed=seed), "series": [(a, b, 0.0, []) for a, b in zip(t, x)], "jumps": [1e-3, 2e-3]}
        r.setdefault("blew", None)
        r.setdefault("commit", "abc1234")
        R[key] = r
    return R


def find(R, row, **match):
    for k, r in R.items():
        if k.split("|")[0] != row:
            continue
        kw = r["kw"].get("cfg", r["kw"])
        if all(kw.get(a) == b for a, b in match.items()):
            return k
    raise KeyError((row, match))


def run(R):
    out = J.judge({"runs": R})
    return out["verdict_12_5"], out["posthoc_sigma_12_14"]


def cls(post, **m):
    for e in post["table"]:
        if all(e[k] == v for k, v in m.items()):
            return e["class"], e["why"]


fails = []


def check(name, cond, info=""):
    print("%-4s %s %s" % ("ok" if cond else "FAIL", name, info))
    if not cond:
        fails.append(name)


R = clean()
v, post = run(R)
check("clean -> established", v["verdict"].startswith("V-2: ESTABLISHED"), v["verdict"] + str(v["rows"]))
check("clean planned/found", v["planned"] == 430 and v["found"] == 430, "%d %d" % (v["planned"], v["found"]))


def inject(name, key, change, want_row, want_reading, want_verdict_prefix):
    R2 = dict(R)
    if change is None:
        R2.pop(key)
    else:
        R2[key] = change(dict(R[key]))
    v, _ = run(R2)
    check(name, v["rows"][want_row] == want_reading and v["verdict"].startswith(want_verdict_prefix), "%s %s | %s" % (want_row, v["rows"][want_row], v["verdict"]))


def upd(**kw):
    def f(r):
        r.update(kw)
        return r
    return f


k1 = find(R, "W1", n=32, tol=1e-10)
kw2 = find(R, "W2", n=64)
inject("missing W1", k1, None, "W1", J.UNCONF, "V-2: not confirmed")
inject("tool error", kw2, upd(error="OSError"), "W2", J.UNCONF, "V-2: not confirmed")
inject("diverged W2", kw2, upd(blew="stopped at t"), "W2", J.FAIL, "V-2: NOT")
inject("gap in W2 steps", kw2, upd(steps=R[kw2]["steps"] - 1), "W2", J.UNCONF, "V-2: not confirmed")
inject("W2 over 1e-8", kw2, upd(dev_max=2e-8), "W2", J.WORSE, "V-2: NOT")
inject("momentum over 1e-9", kw2, upd(momentum_max=2e-9), "A-momentum", J.WORSE, "V-2: NOT")
inject("phase mass over", kw2, upd(mass_max=2e-10), "A-mass", J.WORSE, "V-2: NOT")
inject("divergence over", kw2, upd(div_max=2e-8), "A-divergence", J.WORSE, "V-2: NOT")


def grow_w2a(r):
    n = len(r["series"])
    r["series"] = [(p[0], 1e-8 * (1 + 3 * i / n), 0.0, 0.0, 0.0) for i, p in enumerate(r["series"])]
    return r


inject("W2a grows below 1e-8 floor... above", find(R, "W2a", n=64), grow_w2a, "W2a", J.WORSE, "V-2: NOT")
k3 = find(R, "W3", n=128, shear="harmonic_line")
inject("W3 not monotone", k3, upd(errors=[{"max": 1.0, "L2": 1.0}] * 3), "W3", J.WORSE, "V-2: NOT")
inject("W3 divergence absent", k3, upd(div_max=None), "A-divergence", J.UNCONF, "V-2: not confirmed")
kw4 = find(R, "W4", n=32, ratio=100.0, visc=55.0, offset=0.001)
base = dict(dtn=0.098, n=32, t_long=8.0)


def w4(**kw):
    def f(r):
        q = seeded(base["dtn"], base["n"], base["t_long"], **kw)
        q["kw"] = r["kw"]
        q["blew"] = None
        return q
    return f


def w4_grow(r):
    dt = 0.098 / 32
    q = {"S0": seeded_series(dt, 8.0, 0.0, 0.0, noise=1e-11),
         "attempts": [{"s1": 1e-9, "S1": seeded_series(dt, 8.0, 1e-9, 0.5, noise=1e-11), "S2": seeded_series(dt, 8.0, 1e-8, 0.5, noise=1e-11)}]}
    q.update(kw=r["kw"], blew=None, commit="abc1234")
    q["S0"]["series"][:, 1] = 1e-11 * rng.uniform(0.9, 1.0, len(q["S0"]["series"]))
    n0 = q["S0"]["series"][:, 1][q["S0"]["series"][:, 0] <= 1.0].max()
    q["attempts"][0]["s1"] = max(1e-12, 100 * n0)
    return q


inject("W4 grows (seed above the floor)", kw4, w4_grow, "W4", J.WORSE, "V-2: NOT")
inject("W4 grows under the 1e-9 floor -> disagreement", kw4, w4(sigma=0.5), "W4", J.UNCONF, "V-2: not confirmed")
inject("W4 abs limit (df)", kw4, w4(df=2e-6), "W4", J.WORSE, "V-2: NOT")
def invalid(r):
    dt = 0.098 / 32
    att = {"s1": 1e-12, "S1": seeded_series(dt, 8.0, 0.0, 0.0), "S2": seeded_series(dt, 8.0, 0.0, 0.0)}
    r["attempts"] = [att]
    return r


inject("W4 INVALID (the seed did not act)", kw4, invalid, "W4", J.UNCONF, "V-2: not confirmed")


def one_blows(r):
    r["attempts"] = [dict(r["attempts"][0], S2=seeded_series(0.098 / 32, 8.0, 1e-11, -0.2, blow_at=3.0))]
    return r


inject("W4 seeded run diverged", kw4, one_blows, "W4", J.FAIL, "V-2: NOT")


def cut(r):
    s = r["attempts"][0]["S1"]
    a = s["series"][:-5]
    r["attempts"] = [dict(r["attempts"][0], S1=dict(s, series=a, steps=len(a)))]
    return r


inject("W4 record gap", kw4, cut, "W4", J.UNCONF, "V-2: not confirmed")


def noisy(r):
    r["S0"] = seeded_series(0.098 / 32, 8.0, 0.0, 0.0, noise=5e-9)
    return r


inject("W4 noise above 1e-9", kw4, noisy, "W4", J.UNCONF, "V-2: not confirmed")
# W1 gate, and gate + failure
R2 = dict(R)
for tol in (1e-10, 1e-12):
    k = find(R, "W1", n=32, tol=tol)
    ser = [(t, 5e-9 if t > 0.72 / 0.37 else 1e-14, a, b, c) for t, _, a, b, c in R[k]["series"]]
    R2[k] = dict(R[k], series=ser, dev_max=5e-9)
v, _ = run(R2)
check("W1 gate", v["W1_gate"]["triggered"] and v["verdict"].startswith("V-2: not confirmed (W1 gate"), v["verdict"])
R3 = dict(R2)
R3[kw2] = dict(R[kw2], dev_max=2e-8)
v, _ = run(R3)
check("gate + stop-row failure -> fails first", v["verdict"].startswith("V-2: NOT") and "gate" in v["verdict"], v["verdict"])
# record rows never counted
k4r = find(R, "W4r", n=32, ratio=100.0, visc=55.0, offset=0.001, dtn=1.0)
v, _ = run(dict(R, **{k4r: dict(R[k4r], error="x")}))
check("record row broken not counted", v["verdict"].startswith("V-2: ESTABLISHED"), v["verdict"])


# ---- 12.14 classes on one configuration (N=32, ratio 100, visc 55, offset .001: dt N 1, .5, .29, .098)
def with_sigmas(sig, special=None):
    R2 = dict(R)
    for dtn, s in sig.items():
        row = "W4" if dtn == 0.098 else "W4r"
        k = find(R, row, n=32, ratio=100.0, visc=55.0, offset=0.001, dtn=dtn)
        q = seeded(dtn, 32, 8.0, sigma=s, one_seed=(row == "W4r"))
        q.update(kw=R[k]["kw"], blew=None)
        R2[k] = q
    for k, q in (special or {}).items():
        R2[k] = q
    return R2


def class_of(R2):
    _, post = run(R2)
    return cls(post, N=32.0, density_ratio=100.0, viscosity_ratio=55.0, offset=0.001), post


(c, why), _ = class_of(with_sigmas({1.0: -0.5, 0.5: -0.5, 0.29: -0.5, 0.098: -0.5}))
check("class A (decays into noise)", c == "A", c + " " + why)
(c, why), _ = class_of(with_sigmas({1.0: 0.6, 0.5: 0.3, 0.29: 0.02, 0.098: 0.01}))
check("class B", c == "B", c + " " + why)
(c, why), _ = class_of(with_sigmas({1.0: 0.6, 0.5: 0.55, 0.29: 0.5, 0.098: 0.45}))
check("class C", c == "C", c + " " + why)
(c, why), _ = class_of(with_sigmas({1.0: 0.2, 0.5: 0.6, 0.29: 0.1, 0.098: 0.3}))
check("class D (not monotone)", c == "D", c + " " + why)


def custom(values):
    """x-uniformity given per interval [0,8] for the dt N = 0.098 book."""
    dt = 0.098 / 32
    q = seeded(0.098, 32, 8.0, sigma=0.0, one_seed=False)
    s = q["attempts"][0]["S1"]["series"]
    idx = np.clip(np.ceil(s[:, 0]).astype(int) - 1, 0, 7)
    s[:, 1] = np.array(values)[idx]
    k = find(R, "W4", n=32, ratio=100.0, visc=55.0, offset=0.001)
    q.update(kw=R[k]["kw"], blew=None)
    return {k: q}


base_sig = {1.0: -0.5, 0.5: -0.5, 0.29: -0.5}
(c, why), _ = class_of(with_sigmas(base_sig, custom([1e-12, 5e-13, 2e-14, 5e-14, 1e-13, 1.5e-13, 2e-13, 2.5e-13])))
check("decayed then rising inside noise -> D", c == "D", c + " " + why)
(c, why), _ = class_of(with_sigmas(base_sig, custom([1e-12, 5e-13, 1e-14, 1e-14, 1e-14, 1e-12, 2e-12, 4e-12])))
check("re-exceeds after decay -> D", c == "D", c + " " + why)
(c, why), post = class_of(with_sigmas(base_sig, custom([1e-12, 5e-13, 4e-13, 1e-14, 1e-14, 1e-14, 1e-14, 1e-14])))
check("decayed k=2..3 -> not seen (A)", c == "A", c + " " + why)
check("label says post hoc and mode 8", "POST HOC" in post["label"] and "mode 8" in post["meaning_of_A"])
check("W4m peaks are lower bounds", all("LOWER BOUND" in e["peak_jumps"] for e in post["W4m"]))
v0, _ = run(R)
v1, _ = run(with_sigmas({1.0: 0.6, 0.5: 0.55, 0.29: 0.5, 0.098: -0.2}))
check("classes never change the verdict", v0["verdict"] == v1["verdict"], v1["verdict"])
print("\n%d failed" % len(fails), fails)
sys.exit(1 if fails else 0)
