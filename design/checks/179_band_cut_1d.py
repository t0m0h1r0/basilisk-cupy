"""design/179 の 14 節の確認：面の値の半ステップの源の項を、流れとともに動く帯の中で切ると、何が起きるか。

一次元の模型： u_t + c u_x = g(x - c t)、u(0) = 0。厳密解は u = t g(x - c t)（g は流れとともに動く。boost つきの
渦の圧力の加速度にあたる）。方式は、保存形の輸送 + 力の形：
    面の値  u_f = u_i + (1 - C)/2 (中心差分の勾配) + (dt/2) (w s) の両隣のセルの平均
    更新    u_i <- u_i - C (u_f(i+1/2) - u_f(i-1/2)) + dt g^{n+1/2}_i
w は源の項の重み：1（切らない）／流れとともに動く点から b セル以内で 0（帯で切る。ノート117 の形）／
m セルかけて 0 から 1 へ上げる／0（源の項なし）。

粘性を足した場合（nu > 0。拡散は Fourier で厳密に、輸送の前後の半ステップで掛ける）も測る：帯の両端の跳びは
逆符号で数セルしか離れていないので、拡散が打ち消す。

実行：python design/checks/179_band_cut_1d.py     （numpy。数秒）
"""

import numpy as np


def run(n, mode, C=0.5, T=0.5, c=1.0, band=1, m=4, nu=0.0):
    """nu > 0: u_t + c u_x = nu u_xx + g~, with the same exact solution (g~ = g (1 + nu k^2 t)). The diffusion is
    applied exactly (Fourier) in two half steps around the transport step, so that the scheme without the cut stays
    second order and only the effect of the cut is seen."""
    h = 1.0 / n
    dt = C * h / c
    steps = int(round(T / dt))
    x = (np.arange(n) + 0.5) * h
    k2 = (2 * np.pi) ** 2
    g = lambda xx, t: np.sin(2 * np.pi * (xx - c * t)) * (1.0 + nu * k2 * t)  # noqa: E731
    damp = np.exp(-nu * (2 * np.pi * np.fft.rfftfreq(n, h)) ** 2 * dt / 2.0)
    half = (lambda v: np.fft.irfft(np.fft.rfft(v) * damp, n)) if nu > 0 else (lambda v: v)  # noqa: E731
    u, t = np.zeros(n), 0.0
    for _ in range(steps):
        u = half(u)
        d = np.abs(((x - (0.3 + c * t) + 0.5) % 1.0) - 0.5) / h      # cells from the moving point
        w = {"full": 1.0, "cut": np.where(d <= band + 0.5, 0.0, 1.0), "taper": np.clip((d - band - 0.5) / m, 0.0, 1.0),
             "none": 0.0}[mode]
        s = w * g(x, t)
        slope = (np.roll(u, -1) - np.roll(u, 1)) / 2.0
        uf = u + (1.0 - C) / 2.0 * slope + 0.25 * dt * (s + np.roll(s, -1))
        u = half(u - C * (uf - np.roll(uf, 1)) + dt * g(x, t + dt / 2.0))
        t += dt
    e = np.abs(u - t * np.sin(2 * np.pi * (x - c * t)))
    return float(e.max()), float(e.mean())


if __name__ == "__main__":
    grids = (64, 128, 256, 512)
    rows = (("切らない", dict(mode="full")), ("帯で切る（1 セル）", dict(mode="cut")),
            ("4 セルかけて上げる", dict(mode="taper", m=4)), ("16 セルかけて上げる", dict(mode="taper", m=16)),
            ("源の項なし", dict(mode="none")))
    print("%-22s" % "源の項" + "最大誤差（N = 64 / 128 / 256 / 512）と 256→512 の比        L1 と 256→512 の比")
    out = {}
    for name, kw in rows:
        r = [run(n, **kw) for n in grids]
        out[name] = r
        print("%-22s" % name + " / ".join("%.2e" % a for a, _ in r) + "  比 %.2f      " % (r[2][0] / r[3][0])
              + " / ".join("%.2e" % b for _, b in r) + "  比 %.2f" % (r[2][1] / r[3][1]))
    assert out["切らない"][2][0] / out["切らない"][3][0] > 3.8                       # second order
    assert out["帯で切る（1 セル）"][2][0] / out["帯で切る（1 セル）"][3][0] < 1.5     # the maximum hardly converges
    assert 1.8 < out["源の項なし"][2][0] / out["源の項なし"][3][0] < 2.2            # first order, consistent
    # with viscosity: the two edges of the band inject errors of opposite signs, a few cells apart; diffusion cancels them
    print("粘性あり（帯で切る、1 セル）：最大誤差（N = 64 / 128 / 256 / 512）と 256→512 の比。括弧は切らない場合の N = 512")
    for nu in (0.0, 0.001, 0.01, 0.05):
        r = [run(n, "cut", nu=nu)[0] for n in grids]
        print("  nu = %-6g" % nu + " / ".join("%.2e" % a for a in r) + "  比 %.2f   （%.1e）" % (r[2] / r[3], run(512, "full", nu=nu)[0]))
    r = [run(n, "cut", nu=0.01)[0] for n in grids]
    assert r[2] / r[3] > 2.5                                                         # converges again with viscosity
    print("ok")
