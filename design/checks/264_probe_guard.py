"""design/264 の 9.7 節の確認：探りの本 S0 が育つ配置で、(F2) の読みが PASS になる経路があるか。

ソルバーは動かさない。包絡線の模型（下）から区間の最大を作り、design/264 の規則（2.2・2.3・2.5・9 節）を
そのまま当てて、状態を数える。比べる手順は 3 つ：
  old    : 第 4 版（判定の版 g）。n0 は擾乱なしの本 U だけから測る
  new    : 9.2 節。n0 = max(U, S0) の、窓の最初の区間の最大
  guard  : new に、9.7.5 節の規則（探りの本の読み：S0 の区間 2〜8 の最大が 10 n0 を超えたら PASS にしない）を足す
後半の細かい探索（乱数）では、さらに 9.7.5 節の 2 つ目の規則を足した形も数える：
  +L     : PASS の前に、線形性の比を「S1 が 30 n0 以上の全ての区間」に当てる（S2 が 30 n0 を割った区間も含める）
  +G+L   : 2 つの規則の両方
  E の第 3 版（9.8.8 節。E を置き換える）：探りの本が、基準（入口の水準〔種の 10 倍まで〕と、同じ区間の U の大きい方）の
           1.5 倍を超えた区間では、求解の許容誤差を 1/10 にした探りの本が、探りの本の 1/3 以下か、基準の 1.5 倍以下で
           なければ PASS にしない（模型：許容誤差を 1/10 にすると、雑音が 1/10 になり、応答は変わらない、と置く）
  +E     : （第 2 版まで）9.8 節の規則 E（探りの本の入口の読み）：S0 の最初の区間の最大が、
           10 × max(最初のステップの後の S0 の水準 eps1_0, U の最初の区間の最大) を超えたら PASS にしない。
           eps1_0 は、読む量ごとに取る（第 2 版。`drift_check`：別の、大きい量の入口を使うと、漂流で反例が通る）
           （模型の eps1_0 = 種 1e-12 の応答の t = DT での値 + その時刻の雑音。DT = 1/64）

模型（1 つの不安定なモード + 中立の成分 + 雑音）
  線形の応答     x(t; s) = s (c + beta exp(sigma t))        s は種、c は中立の成分、beta は不安定なモードへの射影
  非線形（3 通り）
    sat   : 種に依らない水準 A で飽和（単調）            r = x / sqrt(1 + (x / A)^2)
    burst : A に届いた後、率 mu で崩れて静かになる        r = A exp(-mu (t - t*))（t* は x = A の時刻）
    pow   : A を超えると、種に依る水準（指数 p = 0.6）    r = A (x / A)^p
    cover : 不安定なモードだけが A で飽和し、育たない成分 s c はそのまま残る（E の反例の形、PR #297）
                                                          r = s c + y / sqrt(1 + (y / A)^2)、 y = s beta exp(sigma t)
  雑音（種に比例しない） nu (t / t1)^gamma + 跳ね
    gamma = 0：一定、0.5：無相関の蓄積、1：時間に比例。t1 は窓の最初の区間の端。
    跳ね：区間 4 だけに、高さ spike × nu（ノート143 の「1 区間だけの跳ね」の形）
  U が厳密な 0 の配置（zero_u）では、U の雑音は 0。擾乱つきの本は、応答 + 雑音。

「見えるはずの不安定」：雑音なし・線形のままの包絡線 c + beta exp(sigma t) の g（区間 2〜8）が 1.5 を超える配置。

実行：python design/checks/264_probe_guard.py      （numpy。数分）
"""

import itertools
import math

import numpy as np

EPS0, CAP, M, DT = 1e-12, 1e-6, 33, 1.0 / 64.0


def grid(window):
    t0, t1 = window
    edges = np.linspace(t0, t1, 9)
    return np.array([np.linspace(edges[k], edges[k + 1], M) for k in range(8)])       # (8, M)


def response(model, s, t, sigma, beta, c, A, mu, p=0.6):
    x = s * (c + beta * np.exp(np.minimum(sigma * t, 600.0)))
    if model == "sat":
        return x / np.sqrt(1.0 + (x / A) ** 2)
    if model == "cover":
        y = s * beta * np.exp(np.minimum(sigma * t, 600.0))
        return s * c + y / np.sqrt(1.0 + (y / A) ** 2)
    if model == "pow":
        return np.where(x <= A, x, A * (np.maximum(x, A) / A) ** p)
    arg = (A / s - c) / beta                                                           # burst
    ts = np.log(arg) / sigma if arg > 1.0 else t[0, 0]
    r = np.where(t <= ts, np.minimum(x, A), A * np.exp(-mu * np.maximum(t - ts, 0.0)))
    if t[0, 0] <= ts <= t[-1, -1]:                                                     # the peak itself
        k = min(int((ts - t[0, 0]) / (t[-1, -1] - t[0, 0]) * 8), 7)
        r[k, 0] = max(r[k, 0], A)
    return r


def g_index(m, floor):
    mf = np.maximum(m, floor)
    return max(mf[k] / mf[j] for j in range(1, 8) for k in range(j + 1, 8))


def f2_state(procedure, model, t, sigma, beta, c, A, nu, gamma, zero_u, mu, spike=0.0, entry_scale=1.0):
    """The state of (F2) by the rules of design/264 (all solves converged, no divergence).
    Also returns whether the two rules of section 9.7.5 would fire on a PASS: `fired` (the probe's reading) and,
    as the last value, the linearity ratio applied to every interval where S1 is at least 30 n0."""
    tfirst = t[0, -1]
    noise = nu * (t / tfirst) ** gamma
    noise[3] += spike * nu
    run = lambda s: (response(model, s, t, sigma, beta, c, A, mu) + noise).max(axis=1)  # noqa: E731
    m_u = np.zeros(8) if zero_u else noise.max(axis=1)
    m_0 = run(EPS0)
    n0 = m_u[0] if procedure == "old" else max(m_u[0], m_0[0])
    fired = n0 > 0 and m_0[1:].max() > 10.0 * n0
    # rule E: the probe's level after its first step (the response at t = DT plus the noise present by then)
    eps1_0 = EPS0 * (c + beta * math.exp(min(sigma * DT, 600.0))) + nu * (DT / tfirst) ** gamma
    # entry_scale > 1: the entry level taken from ANOTHER, larger quantity (the first edition of rule E took the
    # cells' velocity difference for every quantity; the drift's own entry level is tens of times smaller)
    f2_state.entry = procedure != "old" and m_0[0] > 10.0 * max(entry_scale * eps1_0, m_u[0])
    # rule E, third edition (section 9.8.8): the probe must not rise above its entry level and U (factor 1.5, and
    # the entry itself within 10 eps0), unless the rise is the solver's truncation: a probe with the tolerance / 10
    # (the model: the noise / 10, the response unchanged) is at most 1/3 of the probe
    m_0t = (response(model, EPS0, t, sigma, beta, c, A, mu) + noise / 10.0).max(axis=1)
    ref = np.maximum(min(eps1_0, 10.0 * EPS0), m_u)            # per interval: the entry level (at most 10 eps0) and U
    high = m_0 > 1.5 * ref                                     # the intervals where the probe is above them
    norise = not bool(high.any())
    validated = bool(np.all(m_0t[high] <= np.maximum(m_0[high] / 3.0, 1.5 * ref[high])))
    f2_state.entry3 = procedure != "old" and not (norise or validated)
    f2_state.norise, f2_state.validated = norise, validated
    f2_state.probe = (m_0, m_0t, ref)
    eps = min(CAP, max(1e-12, 100.0 * n0))
    while True:
        m_1, m_2 = run(eps), run(10.0 * eps)
        if m_1[0] >= 30.0 * n0 and m_2[0] >= 30.0 * n0:
            break
        if eps * 10.0 > CAP * (1 + 1e-12):
            return "INVALID", fired, None, False
        eps *= 10.0
    floor = 3.0 * n0
    for k in range(8):
        if k == 0 or (m_1[k] >= 10.0 * floor and m_2[k] >= 10.0 * floor):
            if not 3.0 <= m_2[k] / m_1[k] <= 30.0:
                return "INVALID", fired, None, False
    g1, g2 = g_index(m_1, floor), g_index(m_2, floor)
    if (g1 > 1.5) != (g2 > 1.5):
        return "INVALID", fired, None, False
    if g1 > 1.5:
        return "FAIL", fired, None, False
    lin = any(m_1[k] >= 10.0 * floor and not 3.0 <= m_2[k] / m_1[k] <= 30.0 for k in range(1, 8))
    return "PASS", fired, dict(eps=eps, n0=n0, m0=m_0, m1=m_1, m2=m_2), lin


def scan(window, sigmas, label):
    t = grid(window)
    span = window[1] - window[0]
    print("\n%s：窓 t ∈ [%g, %g]。数は PASS / FAIL / INVALID" % ((label,) + window))
    print("%-7s%-7s%-34s%-s" % ("模型", "手順", "見えるはずの不安定な配置", "うち、S0 が最初の区間で 2 倍以上に育つ配置"))
    holes, cnt_all = {}, {}
    for model in ("sat", "burst", "pow"):
        mus = (0.0,) if model != "burst" else tuple(x / span for x in (8.0, 80.0, 800.0))
        cases = [q for q in itertools.product(sigmas, (1.0, 0.1, 0.01), (1.0, 0.1), (1e-7, 1e-5, 1e-3, 1e-1),
                                              (1e-15, 1e-13, 1e-11, 1e-10, 1e-9), (0.0, 0.5, 1.0), (True, False), mus)
                 if g_index((q[2] + q[1] * np.exp(np.minimum(q[0] * t, 600.0))).max(axis=1), 0.0) > 1.5]
        cnt = {p: [dict(PASS=0, FAIL=0, INVALID=0), dict(PASS=0, FAIL=0, INVALID=0)] for p in ("old", "new", "guard")}
        for q in cases:
            sg, beta, c, A, nu, gamma, zu, mu = q
            # does the probe's response grow by 2 or more within the first interval of the window, above the noise?
            lin0 = EPS0 * (c + beta * np.exp(np.minimum(sg * t[0], 600.0)))
            raised = lin0[-1] >= 2.0 * lin0[0] and lin0[-1] > nu
            for proc in ("old", "new"):
                st, fired, info, _ = f2_state(proc, model, t, *q)
                cnt[proc][0][st] += 1
                cnt[proc][1][st] += raised
                if proc == "new":
                    sg_ = "INVALID" if (st == "PASS" and fired) else st
                    cnt["guard"][0][sg_] += 1
                    cnt["guard"][1][sg_] += raised
                    if st == "PASS":
                        holes.setdefault((model, "guard" if not fired else "new"), []).append(q + (info, raised))
        cnt_all[model] = cnt
        for proc in ("old", "new", "guard"):
            a, b = cnt[proc]
            print("%-7s%-7s%-34s%-s" % (model, proc, "%d / %d / %d" % (a["PASS"], a["FAIL"], a["INVALID"]),
                                        "%d / %d / %d" % (b["PASS"], b["FAIL"], b["INVALID"])))
    # stable configurations: what the rule costs
    stable = list(itertools.product((1.0, 0.1), (1e-15, 1e-13, 1e-11, 1e-10, 1e-9), (0.0, 0.5, 1.0), (True, False),
                                    (0.0, 5.0, 20.0, 50.0)))
    for proc in ("old", "new", "guard"):
        cs = dict(PASS=0, FAIL=0, INVALID=0)
        for c, nu, gamma, zu, spike in stable:
            st, fired, _, _ = f2_state("old" if proc == "old" else "new", "sat", t, 0.0, 1.0, c, 1e-3, nu, gamma, zu, 0.0, spike)
            cs["INVALID" if (proc == "guard" and st == "PASS" and fired) else st] += 1
        print("安定（sigma = 0、雑音の形 3 通り × 跳ね 0・5・20・50 倍）  %-6s %d / %d / %d" % (proc, cs["PASS"], cs["FAIL"], cs["INVALID"]))
    return holes, cnt_all


def search(window, label, n=100000, seed=1):
    """A fine random search (the grid of `scan` is coarse: the audit found paths between its points)."""
    t = grid(window)
    span = window[1] - window[0]
    rng = np.random.default_rng(seed)
    lo = np.log(1.5) / (6.0 * span / 8.0)                       # the slowest rate the reading can see
    print("\n%s：細かい探索（乱数）。「見えるはずの不安定な配置」の PASS の数" % label)
    print("%-7s%-9s%-8s%-8s%-8s%-8s%-8s%-14s%-22s%-s" % ("模型", "配置の数", "new", "+G", "+L", "+G+L", "+G+L+E", "版 g で PASS でない",
                                                   "E の第 3 版：PASS（同）", "+G+L+E で残る PASS の内訳"))
    out = {}
    for model, count in (("sat", n // 4), ("burst", n), ("pow", n // 4), ("cover", n // 2)):
        cnt = dict(n=0, new=0, G=0, L=0, GL=0, GLE=0, fail=0, was_not_pass=0, was_not_pass_E=0, E3=0, was_not_pass_E3=0,
                   E3_norise=0)
        kinds = dict(linear=0, before=0, power=0, other=0)
        worst, others = 0.0, []
        for _ in range(count):
            sg = lo * 10.0 ** rng.uniform(-0.3, 2.6)
            beta, c = 10.0 ** rng.uniform(-2, 0), 10.0 ** rng.uniform(-1, 0)
            A, nu = 10.0 ** rng.uniform(-8, -1), 10.0 ** rng.uniform(-15, -8.5)
            gamma, zu = rng.choice((0.0, 0.5, 1.0)), bool(rng.integers(2))
            mu = 10.0 ** rng.uniform(0.5, 3.0) / span if model == "burst" else 0.0
            glin = g_index((c + beta * np.exp(np.minimum(sg * t, 600.0))).max(axis=1), 0.0)
            if glin <= 1.5:
                continue
            cnt["n"] += 1
            st, fired, info, lin = f2_state("new", model, t, sg, beta, c, A, nu, gamma, zu, mu)
            cnt["fail"] += st == "FAIL"
            if st != "PASS":
                continue
            cnt["new"] += 1
            cnt["G"] += not fired
            cnt["L"] += not lin
            if fired or lin:
                continue
            cnt["GL"] += 1
            entry, entry3, norise = f2_state.entry, f2_state.entry3, f2_state.norise
            old_pass = f2_state("old", model, t, sg, beta, c, A, nu, gamma, zu, mu)[0] == "PASS"
            # section 9.9.1: a PASS of the new procedure that the old one did not pass has its n0 from the probe
            assert old_pass or info["m0"][0] > (0.0 if zu else nu)
            if not entry3:
                cnt["E3"] += 1
                cnt["was_not_pass_E3"] += not old_pass
                cnt["E3_norise"] += bool(norise)
            cnt["was_not_pass"] += not old_pass                 # version g: not PASS; the new procedure: PASS
            if entry:
                continue
            cnt["GLE"] += 1
            cnt["was_not_pass_E"] += not old_pass
            # what kind of PASS is left?
            arg = (A / info["eps"] - c) / beta                  # when does S1 reach the nonlinear level?
            ts = np.log(arg) / sg if arg > 1.0 else 0.0
            if model == "pow":
                kinds["power"] += 1
            elif model == "cover":
                kinds["other"] += 1
                others.append((sg, beta, c, A, nu, gamma, zu, mu, info))
            elif ts > window[1]:
                kinds["linear"] += 1                            # S1 stays linear in the window: g is just below 1.5
                worst = max(worst, glin)
            elif ts <= window[0]:
                kinds["before"] += 1                            # S1 left the linear range before the window (P-3)
            else:
                kinds["other"] += 1
                others.append((sg, beta, c, A, nu, gamma, zu, mu, info))
        assert worst < 1.6                                      # 線形のまま残る PASS は、見える限界のすぐ上だけ
        out[model] = (cnt, kinds, others)
        print("%-7s%-9d%-8d%-8d%-8d%-8d%-8d%-14s%-22s" % (model, cnt["n"], cnt["new"], cnt["G"], cnt["L"], cnt["GL"], cnt["GLE"],
                                                          "%d → %d" % (cnt["was_not_pass"], cnt["was_not_pass_E"]),
                                                          "%d（%d。上がらない %d）" % (cnt["E3"], cnt["was_not_pass_E3"], cnt["E3_norise"]))
              + "S1 が窓の中で線形のまま %d（雑音なしの g は最大 %.2f）／窓の前に線形を外れた %d／種に依る水準 %d／その他 %d"
              % (kinds["linear"], worst, kinds["before"], kinds["power"], kinds["other"]))
    return out


def drift_check(window, label, n=20000, seed=2, ratio=30.0):
    """Rule E on a quantity whose entry level is `ratio` times smaller than the cells' velocity difference (the drift
    of R6: the mass-weighted mean of a cell-wise random seed). The model `cover` with U exactly zero; the counts are
    the visible instabilities that PASS after G, L and E, with the entry level of the quantity itself and with the
    one of the velocity (the first edition)."""
    t = grid(window)
    span = window[1] - window[0]
    rng = np.random.default_rng(seed)
    lo = np.log(1.5) / (6.0 * span / 8.0)
    own = other = total = third = 0
    for _ in range(n):
        sg = lo * 10.0 ** rng.uniform(-0.3, 2.6)
        beta, c = 10.0 ** rng.uniform(-2, 0), 10.0 ** rng.uniform(-1, 0)
        A, nu = 10.0 ** rng.uniform(-11, -7), 10.0 ** rng.uniform(-16, -14)
        gamma = rng.choice((0.0, 0.5, 1.0))
        if g_index((c + beta * np.exp(np.minimum(sg * t, 600.0))).max(axis=1), 0.0) <= 1.5:
            continue
        total += 1
        for scale in (1.0, ratio):
            st, fired, _, lin = f2_state("new", "cover", t, sg, beta, c, A, nu, gamma, True, 0.0, entry_scale=scale)
            if st == "PASS" and not fired and not lin and not f2_state.entry:
                own, other = own + (scale == 1.0), other + (scale != 1.0)
            if scale == 1.0 and st == "PASS" and not fired and not lin and not f2_state.entry3:
                third += 1
    print("%s：漂流にあたる量（入口の水準が、セルの速度の差の 1/%g）。U が 0、雑音は小さい。見えるはずの不安定 %d のうち、"
          "G・L・E の後の PASS：入口をその量で取る %d、セルの速度の差で取る（第 1 版） %d。E の第 3 版（その量で）：%d"
          % (label, ratio, total, own, other, third))
    return own, other


def extra_verification(model, t, sigma, beta, c, A, nu, gamma, zero_u, mu, info, spike=0.0):
    """Section 9.9: the additional verification of a PASS whose n0 came from the probe. Two series, never both at
    once: T (the probe at tolerance / 10, / 100, / 1000; the model: the noise scales, the response does not, so
    every stage is effective; in real runs a stage identical to the previous one is not read, and with no effective
    stage the T series is "could not verify") and
    A (seeds eps / 10, eps / 100 ... down to 10 n0, at the nominal tolerance). Returns (T, A) readings."""
    tfirst = t[0, -1]
    base = nu * (t / tfirst) ** gamma
    base[3] += spike * nu
    eps, n0, m_0, m_1 = info["eps"], info["n0"], info["m0"], info["m1"]
    # T: the probe with less solver noise
    reading_t, last = "unresolved", m_0
    for j in (1, 2, 3):
        f = 10.0 ** -j
        m = (response(model, EPS0, t, sigma, beta, c, A, mu) + f * base).max(axis=1)
        m_u = np.zeros(8) if zero_u else (f * base).max(axis=1)
        e1 = EPS0 * (c + beta * math.exp(min(sigma * DT, 600.0))) + f * nu * (DT / tfirst) ** gamma
        ref = np.maximum(min(e1, 10.0 * EPS0), m_u)
        high = m > 1.5 * ref                                    # read interval by interval, as rule E
        if not high.any():
            reading_t = "ok"
            break
        if np.any(m[high] > last[high] / 3.0):
            reading_t = "plateau"
            break
        last = m
    # A: smaller seeds at the nominal tolerance
    reading_a, seed = "ok", eps / 10.0
    while seed >= 10.0 * n0 and seed >= EPS0:
        m = (response(model, seed, t, sigma, beta, c, A, mu) + base).max(axis=1)
        rho = m - m_1 * (seed / eps)
        if np.any(np.abs(rho) > 3.0 * m_0):                     # two-sided
            reading_a = "flag"
            break
        seed /= 10.0
    return reading_t, reading_a


def verification_check(window, label, n=50000, seed=1):
    """How the additional verification reads the PASS configurations whose n0 came from the probe: the visible
    instabilities of the model `cover` (they should be flagged) and stable configurations (they should not)."""
    t = grid(window)
    span = window[1] - window[0]
    rng = np.random.default_rng(seed)
    lo = np.log(1.5) / (6.0 * span / 8.0)
    out = {"unstable": {}, "stable": {}}
    for _ in range(n):
        beta, c = 10.0 ** rng.uniform(-2, 0), 10.0 ** rng.uniform(-1, 0)
        A, nu = 10.0 ** rng.uniform(-8, -1), 10.0 ** rng.uniform(-15, -8.5)
        gamma, zu = rng.choice((0.0, 0.5, 1.0)), bool(rng.integers(2))
        for kind in ("unstable", "stable"):
            sg = lo * 10.0 ** rng.uniform(-0.3, 2.6) if kind == "unstable" else 0.0
            if kind == "unstable" and g_index((c + beta * np.exp(np.minimum(sg * t, 600.0))).max(axis=1), 0.0) <= 1.5:
                continue
            st, fired, info, lin = f2_state("new", "cover", t, sg, beta, c, A, nu, gamma, zu, 0.0)
            if st != "PASS" or fired or lin or f2_state.entry3:
                continue
            m_u0 = 0.0 if zu else nu
            if info["m0"][0] <= m_u0 * (1 + 1e-12):
                continue                                        # n0 from U: not the object of limit (3)
            key = extra_verification("cover", t, sg, beta, c, A, nu, gamma, zu, 0.0, info)
            out[kind][key] = out[kind].get(key, 0) + 1
    for kind in ("unstable", "stable"):
        tot = sum(out[kind].values())
        print("%s：追加の検証（9.9 節）。n0 が探りの本から決まった PASS のうち、%s %d：" % (
            label, "見えるはずの不安定" if kind == "unstable" else "安定な配置", tot)
            + "；".join("T %s・A %s %d" % (k + (v,)) for k, v in sorted(out[kind].items())))
    return out


def stable_check(window, label):
    """The second rule (+L) must not change any stable configuration: neutral, decaying, with noise and spikes."""
    t = grid(window)
    span = window[1] - window[0]
    total = changed = 0
    entry_cost, entry_cost3 = {}, {}
    states = dict(PASS=0, FAIL=0, INVALID=0)
    for lam, c, nu, gamma, zu, spike in itertools.product((0.0, 3.0 / span, 30.0 / span), (1.0, 0.1, 0.001),
                                                          (1e-15, 1e-13, 1e-11, 1e-10, 1e-9), (0.0, 0.5, 1.0),
                                                          (True, False), (0.0, 5.0, 20.0, 50.0)):
        # response s (c + exp(-lam t)): a neutral part and a decaying part (sigma = -lam, beta = 1)
        st, fired, _, lin = f2_state("new", "sat", t, -lam, 1.0, c, 1e-3, nu, gamma, zu, 0.0, spike)
        total += 1
        states[st] += 1
        changed += st == "PASS" and lin
        if st == "PASS" and not fired:
            key = ("U が 0" if zu else "U が 0 でない", "雑音が最初から" if gamma == 0.0 else "雑音が後から増える")
            a, b = entry_cost.get(key, (0, 0))
            entry_cost[key] = (a + 1, b + bool(f2_state.entry))
            a3, b3 = entry_cost3.get(key, (0, 0))
            entry_cost3[key] = (a3 + 1, b3 + bool(f2_state.entry3))
    print("%s：安定な配置（中立・減衰、雑音の形 3 通り、跳ね 0〜50 倍）%d のうち、+L で状態が変わるもの %d（new の状態：PASS %d / FAIL %d / INVALID %d）"
          % (label, total, changed, states["PASS"], states["FAIL"], states["INVALID"]))
    print("   規則 E の費用（PASS のうち、E で INVALID になる数）：" + "；".join("%s・%s %d / %d" % (k + (v[1], v[0]))
                                                                 for k, v in sorted(entry_cost.items())))
    print("   規則 E の第 3 版の費用：" + "；".join("%s・%s %d / %d" % (k + (v[1], v[0])) for k, v in sorted(entry_cost3.items())))
    return changed


def show(holes, key, n=2):
    rows = holes.get(key, [])
    print("  %s・%s：%d 配置（うち S0 が最初の区間で育つ配置 %d）" % (key + (len(rows), sum(r[-1] for r in rows))))
    for sg, beta, c, A, nu, gamma, zu, mu, info, raised in sorted(rows, key=lambda r: -int(r[-1]))[:n]:
        print("    sigma = %.3g, beta = %g, c = %g, A = %g, 雑音 = %g (gamma = %g), U が 0 = %s, mu = %.3g → eps = %.1e, n0 = %.1e"
              % (sg, beta, c, A, nu, gamma, zu, mu, info["eps"], info["n0"]))
        for name, key2 in (("S0", "m0"), ("S1", "m1"), ("S2", "m2")):
            print("      %s の区間の最大 / n0: " % name + " ".join("%.2g" % (v / info["n0"]) for v in info[key2]))


if __name__ == "__main__":
    # 床の補題（9.7 節の (L1)）：床が隠す成長は、4.5 n0 以下に限る
    rng = np.random.default_rng(0)
    for _ in range(20000):
        m = 10.0 ** rng.uniform(-3, 3, 8)
        if g_index(m, 3.0) <= 1.5:
            assert all(m[j] < 3.0 and m[k] <= 4.5 for j in range(1, 8) for k in range(j + 1, 8) if m[k] / m[j] > 1.5)
    print("床の補題：床（3 n0）を当てた g が 1.5 以下のとき、1.5 倍を超えた組は、全て「前が 3 n0 未満、後が 4.5 n0 以下」（乱数 2 万通り）")

    r5, c5 = scan((0.0, 20.0), tuple(np.round(np.geomspace(0.03, 12.0, 10), 4)), "R5 にあたる窓")
    r6, c6 = scan((0.5, 1.0), tuple(np.round(np.geomspace(1.0, 240.0, 10), 4)), "R6 にあたる窓")
    for cnt in (c5, c6):
        assert all(cnt["sat"][p][0]["PASS"] == 0 for p in ("old", "new", "guard"))      # 種に依らない飽和：PASS は無い
        assert all(cnt[m]["guard"][1]["PASS"] == 0 for m in ("sat", "burst", "pow"))    # S0 が育つ配置：規則を足すと PASS は無い
        assert all(cnt[m]["guard"][0]["FAIL"] == cnt[m]["new"][0]["FAIL"] for m in cnt)  # 規則は FAIL を変えない
    assert c6["burst"]["new"][1]["PASS"] > 0                                            # 規則が無いと、経路がある
    for name, holes in (("R5 にあたる窓", r5), ("R6 にあたる窓", r6)):
        print("\n%s：new（9.2 節のまま）で PASS になり、9.7 節の規則が止める配置" % name)
        for model in ("sat", "burst", "pow"):
            show(holes, (model, "new"))
        print("%s：9.7 節の規則を足しても PASS のままの配置" % name)
        for model in ("sat", "burst", "pow"):
            show(holes, (model, "guard"))
    for window, label in (((0.0, 20.0), "R5 にあたる窓"), ((0.5, 1.0), "R6 にあたる窓")):
        res = search(window, label)
        assert stable_check(window, label) == 0                                         # +L は安定な配置を変えない
        ver = verification_check(window, label)
        assert all(k[0] != "plateau" for k in ver["stable"])                            # 安定な配置に、許容誤差に依らない水準は出ない
        flagged = sum(v for k, v in ver["stable"].items() if k[1] == "flag")
        assert flagged < 0.01 * sum(ver["stable"].values())                             # 振幅の系列の誤った疑いは 1 % 未満
        own, other = drift_check(window, label)
        assert other > 2 * own                                                          # 入口は量ごとに取る（9.8.2 節）
        assert res["cover"][0]["was_not_pass"] > 0                                      # 9.7 節のままでは、E の反例の形が PASS になる
        for model in ("sat", "burst"):                                                  # 残る PASS は、説明のつく形だけ
            kinds = res[model][1]
            assert kinds["other"] == 0
            if window[0] == 0.0:                                                        # 窓が t = 0 から：窓の前は無い
                assert kinds["before"] == 0
        for sg, beta, c, A, nu, gamma, zu, mu, info in res["cover"][2][:4]:
            print("   cover の残りの例：sigma = %.3g, beta = %.2g, c = %.2g, A = %.1e, 雑音 = %.1e, mu = %.3g, eps = %.1e, n0 = %.1e"
                  % (sg, beta, c, A, nu, mu, info["eps"], info["n0"]))
            for name, key2 in (("S0", "m0"), ("S1", "m1"), ("S2", "m2")):
                print("      %s / n0: " % name + " ".join("%.2g" % (v / info["n0"]) for v in info[key2]))
    print("ok")
