"""design/319 の 11 節：V-1 の「時間の次数の評価の方法」そのものの検証（ユーザーの判断その 13）。
10.6 節の読み方の参照の実装と、次数が分かっている対照に当てた結果。ソルバーは動かさない。

読み方（10.6 節。場の差 d_k = u(Δt_k) − u(Δt_k / 2)、Δt_k = Δt_1 / 2^(k−1)、k = 1, 2, 3。同じ格子）
  r_1 = |d_1| / |d_2|、r_2 = |d_2| / |d_3|（領域ごとのノルム）。q = 同じ Δt の組の、格子 N と 2N の比。
  止める          ：r のどれかが 2.5 以下
  予測の内        ：r が全て 3.3〜4.7 で、q が全て 0.8 以上
  確かめられない  ：それ以外
場の上の当てはめ（この節で足す案）：点ごとに d_k(x) = α(x) Δt_k / 2 + (3/4) β(x) Δt_k² を最小二乗で当て、
  φ = max|α| Δt_3 / 2 ÷ ( max|β| (3/4) Δt_3² )   （最も小さい Δt の差の中の、Δt に比例する部分 ÷ Δt² の部分。領域の最大）
  ノルムの当てはめ（10.4 節の C2 の形）は、3 つのノルムに同じ式を当てたもの。

予測（実行の前に固定）
  (R1) 合成の誤差：Δt²（内部）と、壁の帯の h Δt²（壁で 0）は「予測の内」。Δt、h Δt、h² Δt、Δt^0.6 は「止める」。
       Δt^1.5、Δt²/h は「確かめられない」。
  (R2) Δt² に Δt の成分を混ぜる（最も小さい Δt の差の中の割合 f）：r の規則は、f が 0.5 以下を「予測の内」に通し、
       「止める」になるのは f が 3 以上（その間は「確かめられない」）。場の上の当てはめは f を 5 % 以内で復元する。
  (R3) Δt の成分が、Δt² の成分と別の場所にあって小さい場合（f = 0.2・0.5・0.9）：ノルムの当てはめは Δt の成分を
       見落とす（φ が 0.05 以下）。場の上の当てはめは f を復元する。
  (R4) 雑音（最も小さい Δt の差の 1/30 の大きさ）を足した Δt² の誤差：場の上の当てはめの φ が 0.1 を超える（誤って
       「Δt の成分がある」と読む）可能性がある。予測しない：値を出して、当てはめを読むための雑音の条件を決める。
  (R5) 線形の模型（319_mac_v1_model.py の箱、N = 32）：連成の SDIRK2 は「予測の内」で φ が 0.1 以下。後退 Euler は「止める」。
       2 つを割合 ε で混ぜた形（時間 1 次の成分が ε の大きさ）：φ による検出は、r の規則による検出（止める）より
       小さい ε で起きる（少なくとも 3 倍小さい ε）。
  (R6) 壁の分離の誤差を持つ形（SDIRK2 の各段を 1 回の分割で、圧力を持ち越さない）：帯も内部も「止める」。

実行の後に足したもの（予測は固定していない。記録は 11 節）
  場の上の当てはめを 3 項（Δt・Δt²・Δt³。3 つの差から厳密に解く）にした φ3：2 項の当てはめは、正しい 2 次の方式でも、
  Δt³ の項を Δt の成分と読んで φ が 0.04〜0.06 になった（閾値 0.1 に近い）。3 項では 0.002〜0.004。代わりに雑音に約 3 倍敏感。
  混ぜる割合 ε = 0.0003・0.001 と、ν = 0.18 を足した。

  (R7)（品質保証の判定の後に足した。予測は固定していない）移流のある場合：1 次元の非線形の移流拡散（輸送と同じ再構成：
  上流側の値 + 中心差分の勾配 × h/2、周期、滑らかな外力）を、時間 2 次の Heun 法で解き、陽の Euler を割合 ε で混ぜる。
  Δt は 5 点（場の差 4 つ）。φ3 を、粗い 3 つの差と、細かい 3 つの差で出し、比を見る：Δt に比例する成分なら約 2 倍、
  高次の項の漏れなら減る。関数 advection_table。

実行：python design/checks/319_v1_reading.py        （numpy。約 3 分）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("v1_model", pathlib.Path(__file__).with_name("319_mac_v1_model.py"))
_vm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vm)


def verdict(rs, qs):
    """The rule of section 10.6 for one group."""
    if min(rs) <= 2.5:
        return "止める"
    if all(3.3 <= r <= 4.7 for r in rs) and all(q >= 0.8 for q in qs):
        return "予測の内"
    return "確かめられない"


def fit_fields(d, dt3):
    """Point-wise least squares d_k = alpha dt_k / 2 + 0.75 beta dt_k^2 (dt_k = 4, 2, 1 times dt3). Returns phi."""
    dts = dt3 * np.array([4.0, 2.0, 1.0])
    X = np.stack([dts / 2, 0.75 * dts**2], axis=1)
    coef = np.linalg.lstsq(X, np.stack(d), rcond=None)[0]
    alpha, beta = coef[0], coef[1]
    return float(np.abs(alpha).max() * dt3 / 2 / (np.abs(beta).max() * 0.75 * dt3**2))


def fit_fields3(d, dt3):
    """Three terms, solved exactly from the three differences: d_k = alpha dt_k / 2 + 0.75 beta dt_k^2 + 0.875 gamma dt_k^3."""
    dts = dt3 * np.array([4.0, 2.0, 1.0])
    X = np.stack([dts / 2, 0.75 * dts**2, 0.875 * dts**3], axis=1)
    c = np.linalg.solve(X, np.stack(d))
    den = np.abs(c[1]).max() * 0.75 * dt3**2
    return float(np.abs(c[0]).max() * dt3 / 2 / den) if den > 0 else float("inf")


def fit_norms(d, dt3, norm):
    dts = dt3 * np.array([4.0, 2.0, 1.0])
    X = np.stack([dts / 2, 0.75 * dts**2], axis=1)
    a, b = np.linalg.lstsq(X, np.array([norm(x) for x in d]), rcond=None)[0]
    return float(abs(a) * dt3 / 2 / (b * 0.75 * dt3**2)) if b > 0 else float("nan")


MAX = lambda x: float(np.abs(x).max())      # noqa: E731


def synthetic(form, n, dt3, f=0.0, noise=0.0, rng=None):
    """Three difference fields on a 1-D grid of n points (h = 1 / n) for an error e(x; dt, h) of a known form."""
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    smooth = 1.0 + 0.5 * np.sin(2 * np.pi * x)
    band = np.minimum(x, 1 - x) / h                               # distance to the wall in cells (in the band: 0.5, 1.5)
    quad = {"dt2": smooth, "h_dt2_band": h * band * (band <= 2), "dt2_over_h": smooth / (64 * h)}
    lin = {"dt": smooth, "h_dt": h * 64 * smooth, "h2_dt": (h * 64) ** 2 * smooth}

    def err(dt):
        if form in quad:
            return quad[form] * dt**2
        if form in lin:
            return lin[form] * dt
        if form == "dt0.6":
            return smooth * dt**0.6
        if form == "dt1.5":
            return smooth * dt**1.5
        if form == "mix":                                         # dt^2 everywhere + a dt part, share f of d_3 (max)
            return smooth * dt**2 + (1.5 * f * dt3) * smooth * dt
        if form == "mix_apart":                                   # the dt part lives where the dt^2 part is absent
            left, right = (x < 0.5), (x >= 0.5)
            return left * smooth * dt**2 + right * (1.5 * f * dt3) * 1.5 * dt
        raise ValueError(form)
    out = []
    for kk in (4.0, 2.0, 1.0):
        d = err(kk * dt3) - err(kk * dt3 / 2)
        out.append(d)
    if noise:
        size = noise * MAX(out[2])
        out = [d + size * rng.standard_normal(n) for d in out]
    return out, (band <= 2)


def read(form, **kw):
    dt3 = 1.0 / 2048
    d64, band64 = synthetic(form, 64, dt3, **kw)
    d128, band128 = synthetic(form, 128, dt3, **kw)
    use = (lambda d, b: d[b]) if "band" in form else (lambda d, b: d)
    n64 = [MAX(use(d, band64)) for d in d64]
    n128 = [MAX(use(d, band128)) for d in d128]
    rs = [n128[0] / n128[1], n128[1] / n128[2], n64[0] / n64[1], n64[1] / n64[2]]
    qs = [a / b for a, b in zip(n64, n128)]
    dd = [use(d, band128) for d in d128]
    return verdict(rs, qs), min(rs), max(rs), min(qs), fit_fields(dd, dt3), fit_norms(dd, dt3, MAX), fit_fields3(dd, dt3)


def phi_rule(phi_coarse, phi_fine):
    """The rule of section 11.2 (second edition) for the field fit: phi3 on the coarse and on the fine triple."""
    if phi_fine <= 0.1:
        return "通す"
    return "止める" if 1.5 * phi_coarse <= phi_fine <= 3.0 * phi_coarse else "確かめられない"


def advection_run(n, dt, T, nu, U, amp, eps):
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h

    def rhs(u, t):
        uf = u + 0.25 * (np.roll(u, -1) - np.roll(u, 1))           # upwind-side value + centred slope * h / 2 (u > 0)
        flux = 0.5 * uf * uf
        return (-(flux - np.roll(flux, 1)) / h + nu * (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / h**2
                + 0.5 * np.sin(2 * np.pi * x) * np.cos(4.0 * t))
    u = U + amp * np.sin(2 * np.pi * x)
    for s in range(int(round(T / dt))):
        t = s * dt
        k1 = rhs(u, t)
        u = (1 - eps) * (u + 0.5 * dt * (k1 + rhs(u + dt * k1, t + dt))) + eps * (u + dt * k1)
    return u


def advection_table():
    for amp, U, T in ((0.3, 1.5, 0.25), (1.0, 1.5, 0.25), (1.0, 1.5, 0.5)):
        for eps in (0.0, 0.001, 0.003, 0.01):
            cells = []
            for n in (64, 128):
                dts = [1.0 / 512 / 2**k for k in range(5)]
                us = [advection_run(n, dt, T, 0.005, U, amp, eps) for dt in dts]
                d = [us[k] - us[k + 1] for k in range(4)]
                nm = [MAX(x) for x in d]
                rs = [nm[k] / nm[k + 1] for k in range(3)]
                pc, pf = fit_fields3(d[0:3], dts[2]), fit_fields3(d[1:4], dts[3])
                cells.append("N = %d：r %s、φ3 %.3f → %.3f（%.2f 倍）%s、表は「%s」"
                             % (n, "・".join("%.2f" % r for r in rs), pc, pf, pf / pc if pc > 0 else float("nan"),
                                phi_rule(pc, pf), verdict(rs, [1.0])))
            print("   振幅 %.1f、T = %.2f、ε = %-6g %s" % (amp, T, eps, " ｜ ".join(cells)))


def model_run(n, nu, steps, scheme, eps=0.0, T=0.5, omega=6.0):
    """The box model of 319_mac_v1_model.py. scheme: 'sdirk', 'euler', 'blend' (eps), 'split0' (no pressure carried)."""
    g, K, m, D, F, band = _vm.setup(n, nu)
    nf = g.nf
    dt = T / steps
    G = _vm.GAMMA
    gt = lambda t: np.sin(omega * t) + 0.5 * t                    # noqa: E731

    def solver(tau, coupled=True):
        Ainv = np.linalg.inv(np.diag(m) / tau + K)
        if coupled:
            P = Ainv @ D.T
            S = D @ P
        else:                                                    # projection alone: metric M
            P = D.T / m[:, None]
            S = D @ P
        S[0, :] = 0.0
        S[0, 0] = 1.0
        Sinv = np.linalg.inv(S)

        def stage(base, t):
            w = Ainv @ (m * base / tau + F * gt(t))
            r = D @ w
            r[0] = 0.0
            return w - P @ (Sinv @ r)
        return stage
    st_s = solver(G * dt, scheme != "split0")
    st_e = solver(dt) if scheme in ("euler", "blend") else None
    q = np.zeros(nf)
    for s in range(steps):
        t = s * dt
        if scheme == "euler":
            q = st_e(q, t + dt)
            continue
        U1 = st_s(q, t + G * dt)
        q2 = st_s(q + (1.0 - G) * dt * (U1 - q) / (G * dt), t + dt)
        q = (1.0 - eps) * q2 + eps * st_e(q, t + dt) if scheme == "blend" else q2
    dist = None
    return q, band


def model_read(scheme, eps=0.0, nu=0.05):
    out = {}
    T = 0.5
    steps = (16, 32, 64, 128)
    dt3 = T / 64
    res = {}
    for n in (16, 32):
        qs = [model_run(n, nu, s, scheme, eps) for s in steps]
        res[n] = ([qs[k][0] - qs[k + 1][0] for k in range(3)], qs[0][1])
    for name in ("帯", "内部"):
        sel = {n: (res[n][1] if name == "帯" else ~res[n][1]) for n in res}
        nn = {n: [MAX(d[sel[n]]) for d in res[n][0]] for n in res}
        rs = [nn[32][0] / nn[32][1], nn[32][1] / nn[32][2], nn[16][0] / nn[16][1], nn[16][1] / nn[16][2]]
        qv = [a / b for a, b in zip(nn[16], nn[32])]
        dd = [d[sel[32]] for d in res[32][0]]
        out[name] = (verdict(rs, qv), min(rs), max(rs), min(qv), fit_fields(dd, dt3), fit_norms(dd, dt3, MAX), fit_fields3(dd, dt3))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    fmt = "%-10s r %.2f〜%.2f  q の最小 %.2f  φ（場・2 項）%.3g  φ（ノルム）%.3g  φ3（場・3 項）%.3g"
    print("(R1) 合成の誤差の形と読み")
    for form, label in (("dt2", "Δt²"), ("h_dt2_band", "帯の h Δt²"), ("dt", "Δt"), ("h_dt", "h Δt"), ("h2_dt", "h² Δt"),
                        ("dt0.6", "Δt^0.6"), ("dt1.5", "Δt^1.5"), ("dt2_over_h", "Δt²/h")):
        v = read(form)
        print("   %-12s " % label + fmt % v)
    print("(R2) Δt² + Δt の成分（最も小さい Δt の差の中の割合 f）")
    for f in (0.05, 0.1, 0.2, 0.54, 1.0, 2.0, 3.0, 4.0):
        v = read("mix", f=f)
        print("   f = %-5g " % f + fmt % v)
    print("(R3) Δt の成分が別の場所にある場合")
    for f in (0.2, 0.5, 0.9):
        v = read("mix_apart", f=f)
        print("   f = %-5g " % f + fmt % v)
    print("(R4) Δt² に雑音を足す（雑音の大きさ ÷ 最も小さい Δt の差。20 回の最大）")
    for noise in (1 / 30, 1 / 100, 1 / 300, 1 / 1000):
        got = [read("dt2", noise=noise, rng=rng) for _ in range(20)]
        print("   1/%-5d φ（場・2 項）の最大 %.3f   φ3（場・3 項）の最大 %.3f" % (round(1 / noise), max(x[4] for x in got), max(x[6] for x in got)))
    print("(R5)・(R6) 線形の模型（箱、N = 16・32、ν = 0.05、Δt = T/16〜T/128）")
    for scheme, eps, label in (("sdirk", 0, "連成の SDIRK2"), ("euler", 0, "連成の後退 Euler"), ("blend", 0.0003, "混ぜる ε = 0.0003"),
                               ("blend", 0.001, "混ぜる ε = 0.001"), ("blend", 0.003, "混ぜる ε = 0.003"),
                               ("blend", 0.01, "混ぜる ε = 0.01"), ("blend", 0.03, "混ぜる ε = 0.03"), ("blend", 0.1, "混ぜる ε = 0.1"),
                               ("split0", 0, "分割・圧力を持ち越さない")):
        for nu in (0.05, 0.18):
            r = model_read(scheme, eps, nu)
            for name in ("帯", "内部"):
                print("   %-22s ν = %-5g %-3s " % (label, nu, name) + fmt % r[name])
    print("(R7) 移流のある場合（1 次元、Heun 法 + 陽の Euler を ε 混ぜる。最大のクーラン数は N = 128 で 0.45〜0.63）")
    advection_table()
    print("ok（予測との照合は 11 節）")
