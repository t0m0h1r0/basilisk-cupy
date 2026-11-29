"""design/180 の 2 本目（流束の組）の確認：輸送の土台を S1（`design/240`）の形に替えたときの、法線方向の再構成の項。

一次元・周期・一定の速度の輸送 q_t + c q_x = 0（セル平均、C = c Δt / h）。
  sweep   現行の保存形の掃過の形：面の値 = 上流のセル平均 + (1 − C)/2 × 勾配（掃過の区間の平均。時間について厳密）
  s1      S1 の形：半ステップの予測 q^h = q − (C/2) δ(面の値(q))、面の値は空間の再構成だけ（上流のセル平均 + 勾配/2）、
          輸送 q ← q − C δ(面の値(q^h))（特性の追跡なしの中点則）
勾配は中心差分（Fromm）。放物線（3 次）の面の値も並べる：sweep は (1 − C)(1 − 2C)/12 h² q″ の項つき、s1 は h²/12 q″。
T = 1（1 周）の L2 の誤差と、格子の比。ソルバーは動かさない。

実行：python design/checks/180_s1_transport.py     （numpy。数秒）
"""

import numpy as np


def run(n, C, scheme, parabola=False, T=1.0):
    h = 1.0 / n
    steps = int(round(T / (C * h)))
    C = T / (steps * h)
    x = (np.arange(n) + 0.5) * h
    k = 2 * np.pi
    exact = lambda t: (np.cos(k * (x - h / 2 - t)) - np.cos(k * (x + h / 2 - t))) / (k * h)  # noqa: E731  cell averages of sin
    q = exact(0.0)

    def face(v, a):          # value on the right face of each cell (upwind = the cell), a = tracing fraction
        g = (np.roll(v, -1) - np.roll(v, 1)) / 2.0
        out = v + (1.0 - a) / 2.0 * g
        if parabola:
            out = out + (1.0 - a) * (1.0 - 2.0 * a) / 12.0 * (np.roll(v, -1) - 2 * v + np.roll(v, 1))
        return out

    for _ in range(steps):
        if scheme == "sweep":
            f = face(q, C)
            q = q - C * (f - np.roll(f, 1))
        else:
            f = face(q, 0.0)
            qh = q - 0.5 * C * (f - np.roll(f, 1))
            f = face(qh, 0.0)
            q = q - C * (f - np.roll(f, 1))
    return float(np.sqrt(np.mean((q - exact(T)) ** 2)))


def face_symbol(theta, C, parabola, traced):
    """Fourier symbol of the face value (upwind cell + slope [+ parabola term]); traced: the sweep's (1 - C) factors."""
    a = C if traced else 0.0
    f = 1.0 + (1.0 - a) / 2.0 * (np.exp(1j * theta) - np.exp(-1j * theta)) / 2.0
    if parabola:
        f = f + (1.0 - a) * (1.0 - 2.0 * a) / 12.0 * (np.exp(1j * theta) - 2.0 + np.exp(-1j * theta))
    return f


def gain(C, parabola, scheme, oblique):
    """Largest |amplification factor| over the wavenumbers, uniform velocity; oblique: Cx = Cy = C in two dimensions.
    sweep: the product of the one-dimensional sweeps; s1: unsplit midpoint, G = 1 - z + z^2 / 2."""
    th = np.linspace(-np.pi, np.pi, 241)
    if oblique:
        tx, ty = np.meshgrid(th, th, indexing="ij")
    else:
        tx, ty = th, None
    lam = lambda t: C * (1.0 - np.exp(-1j * t)) * face_symbol(t, C, parabola, scheme == "sweep")  # noqa: E731
    if scheme == "sweep":
        g = 1.0 - lam(tx)
        if oblique:
            g = g * (1.0 - lam(ty))
    else:
        z = lam(tx) + (lam(ty) if oblique else 0.0)
        g = 1.0 - z + z * z / 2.0
    return float(np.abs(g).max())


def limit(parabola, scheme, oblique):
    cs = np.arange(0.02, 1.2001, 0.005)
    ok = [c for c in cs if gain(c, parabola, scheme, oblique) <= 1.0 + 1e-9]
    stable = 0.0
    for c in cs:                      # the largest C below which every C is stable
        if c in ok:
            stable = c
        else:
            break
    return stable


def stability_table():
    print("B. 線形の安定限界（一定の速度、制限なし。von Neumann）：1 次元 / 2 次元の斜め（Cx = Cy）、C = 0.5 の斜めの最大の増幅")
    out = {}
    for scheme in ("sweep", "s1"):
        for parabola in (False, True):
            out[scheme, parabola] = (limit(parabola, scheme, False), limit(parabola, scheme, True), gain(0.5, parabola, scheme, True))
            print("  %-5s %-8s %.3f / %.3f   %.4f" % ((scheme, "放物線" if parabola else "Fromm") + out[scheme, parabola]))
    assert abs(out["s1", False][1] - 0.5) < 0.011 and 0.42 < out["s1", True][1] < 0.45 and out["s1", True][2] > 1.005
    assert out["sweep", True][1] > 0.99


if __name__ == "__main__":
    stability_table()
    grids = (64, 128, 256, 512)
    out = {}
    for parabola in (False, True):
        print("面の値：%s" % ("放物線（3 次）" if parabola else "中心差分の勾配（Fromm）"))
        for scheme in ("sweep", "s1"):
            for C in (0.5, 0.25, 0.125):
                e = [run(n, C, scheme, parabola) for n in grids]
                out[parabola, scheme, C] = e
                print("  %-5s C = %-5g " % (scheme, C) + " / ".join("%.2e" % v for v in e) + "   比 " + " ".join("%.2f" % (a / b) for a, b in zip(e, e[1:])))
    e = out
    r = lambda key: e[key][2] / e[key][3]  # noqa: E731   the ratio 256 -> 512
    assert r((False, "sweep", 0.5)) > 7.5                    # the sweep's leading term vanishes at C = 1/2
    assert 3.8 < r((False, "s1", 0.5)) < 4.2                 # s1 with Fromm: second order at every C
    assert r((True, "sweep", 0.25)) > 7.5                    # the sweep with the parabola: third order (exact in time)
    assert 3.8 < r((True, "s1", 0.5)) < 4.2                  # s1 with the parabola: second order again (the time error C^2 h^2)
    print("N = 512 の誤差の比（s1 / sweep）：Fromm で C = 0.5 / 0.25 / 0.125 → %.0f / %.1f / %.1f、放物線で %.0f / %.1f / %.1f" % tuple(
        e[pb, "s1", C][3] / e[pb, "sweep", C][3] for pb in (False, True) for C in (0.5, 0.25, 0.125)))
    print("ok")
