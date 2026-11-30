"""design/319 の 2 節の確認：セルの相の質量（VOF の質量の流束）と、固定の双対の制御体積の質量・運動量の輸送の整合。
周期の n × n の格子で、等式を数値で確かめる（半離散：時間の微分の形。ソルバーは動かさない）。

  セルの質量        dm_i/dt = -(セルの面の質量の流束の和)          （VOF の流束。ここでは、発散なしの乱数の面の速度と、
                                                                    面ごとの乱数の相の割合 c_F から作る）
  双対の質量        m_F = (m_L + m_R) / 2
  双対の面の流束    面の法線の方向：両隣のセルの面の流束の平均。接線の方向：両側のセルの、同じ向きの面の流束の平均
  運動量の流束      (双対の面の質量の流束) × (運ばれる速度 û：ここでは両隣の面の速度の平均)

確かめる等式：(T1) 双対の質量の式が、セルの質量の式から厳密に出る。(T2) 一様な速度は、密度と流束に依らず保たれる。
(T3) 運動量の総和は変わらない。(T4) 中心の û なら、運動エネルギーの総和は輸送で変わらない（半離散）。

壁（x は周期、y = 0・1 が壁。関数 walls）：壁の面は速度 0 で未知数に入れない。壁に接するセルの壁の側の半分は、壁の面の双対の
制御体積で、質量は持つが、法線の方向の運動量は 0 と数える。総運動量 = 未知数の面の m_F u_F の和。確かめる等式：
(W1) 未知数の双対の質量の和 + 壁の半分の質量の和 = セルの質量の和（時間変化も）。(W2) 壁に平行な成分の総運動量は、輸送で変わらない。
(W3) 壁に垂直な成分の総運動量の変化は、壁の半分との間の双対の面の流束（𝓜_1/2 × u_1/2）の和に等しい。
(W4) 中心の û（壁の速度 0 を含む）なら、運動エネルギーの総和は、壁があっても輸送で変わらない。

小さい質量の側（関数 small_mass。1 次元、一様な速度で動く重い相の帯、VOF の質量の流束は厳密、運ばれる速度の成分 w）：
  セルの形（接線の成分にあたる：質量はセル、流束はセルの面）と、双対の形（法線の成分：質量は両側のセルの平均、流束は両側の面の平均）
  面の値：上流（提供側の値）、傾きつき（w + (1 − C)/2 × 中心の傾き。一様密度では安定な Fromm の形）、傾きつき + 制限
  （提供側に残る質量に対して、出ていく質量 × (1 − C)/2 が θ 倍を超える面で傾きを切る：現行の D2 の限定の適用と同じ型）
(T5) 上流なら、新しい値は古い値の凸結合（最大値の原理）で、運動エネルギーの総和 Σ m w² も増えない（凸性）。(T6) 傾きつきは、密度比が大きいと成長する。

実行：python design/checks/319_mac_transport.py        （numpy。1 秒）
"""

import numpy as np

R = lambda a, di, dj: np.roll(np.roll(a, -di, axis=0), -dj, axis=1)   # noqa: E731  a[i + di, j + dj]


def setup(n, rng, ratio=1000.0, uniform=None):
    h = 1.0 / n
    if uniform is None:
        psi = rng.standard_normal((n, n))                    # at the nodes (i, j) = lower-left corner of cell (i, j)
        ux = (R(psi, 0, 1) - psi) / h                         # x-face on the left of cell (i, j)
        uy = -(R(psi, 1, 0) - psi) / h                        # y-face below cell (i, j)
    else:
        ux, uy = np.full((n, n), uniform[0]), np.full((n, n), uniform[1])
    div = (R(ux, 1, 0) - ux + R(uy, 0, 1) - uy) / h
    assert np.abs(div).max() < 1e-9
    cx, cy = rng.random((n, n)), rng.random((n, n))           # the share of phase 1 in each face's volume flux
    Mx = (cx + (1 - cx) / ratio) * ux * h                     # mass flux through the x-faces (per unit time)
    My = (cy + (1 - cy) / ratio) * uy * h
    m = np.where(rng.random((n, n)) < 0.5, 1.0, 1.0 / ratio) * h * h
    return h, ux, uy, Mx, My, m


def rates(ux, uy, Mx, My, m, upwind=False):
    """dm (cells), dmx / dmy (dual masses from the dual fluxes), dpx / dpy (dual momenta)."""
    dm = -(R(Mx, 1, 0) - Mx + R(My, 0, 1) - My)
    out = {"dm": dm}
    for comp in ("x", "y"):
        if comp == "x":
            u, Mn, Mt, sh = ux, Mx, My, (1, 0)
        else:
            u, Mn, Mt, sh = uy, My, Mx, (0, 1)
        tr = (sh[1], sh[0])                                   # the transverse direction
        mF = 0.5 * (R(m, -sh[0], -sh[1]) + m)
        ME = 0.5 * (Mn + R(Mn, *sh))                          # dual face at the centre of cell (i, j)
        MW = R(ME, -sh[0], -sh[1])
        MN = 0.5 * (R(Mt, -sh[0] + tr[0], -sh[1] + tr[1]) + R(Mt, *tr))   # the two cells' transverse faces
        MS = R(MN, -tr[0], -tr[1])
        if upwind:
            uE = np.where(ME > 0, u, R(u, *sh))
            uN = np.where(MN > 0, u, R(u, *tr))
        else:
            uE, uN = 0.5 * (u + R(u, *sh)), 0.5 * (u + R(u, *tr))
        uW, uS = R(uE, -sh[0], -sh[1]), R(uN, -tr[0], -tr[1])
        out["m" + comp] = mF
        out["dm" + comp] = -(ME - MW + MN - MS)
        out["dm" + comp + "_from_cells"] = 0.5 * (R(dm, -sh[0], -sh[1]) + dm)
        out["dp" + comp] = -(ME * uE - MW * uW + MN * uN - MS * uS)
    return out


def walls(n, rng, ratio=1000.0):
    """x periodic, walls at y = 0 and 1. Returns the relative sizes of the four identities (W1)-(W4)."""
    h = 1.0 / n
    X = lambda a, d: np.roll(a, -d, axis=0)                   # noqa: E731  a[i + d, :]
    psi = rng.standard_normal((n, n + 1))
    psi[:, 0] = psi[:, n] = 0.0                               # no flow through the walls
    ux = (psi[:, 1:] - psi[:, :-1]) / h                       # (n, n): x-face on the left of cell (i, j)
    uy = -(X(psi, 1) - psi) / h                               # (n, n + 1): y-face below cell (i, j); rows 0 and n are the walls
    assert np.abs(uy[:, 0]).max() == 0 and np.abs(uy[:, n]).max() == 0
    assert np.abs(X(ux, 1) - ux + uy[:, 1:] - uy[:, :-1]).max() / h < 1e-9
    cx, cy = rng.random((n, n)), rng.random((n, n + 1))
    Mx = (cx + (1 - cx) / ratio) * ux * h
    My = (cy + (1 - cy) / ratio) * uy * h
    m = np.where(rng.random((n, n)) < 0.5, 1.0, 1.0 / ratio) * h * h
    dm = -(X(Mx, 1) - Mx + My[:, 1:] - My[:, :-1])
    # x-component (parallel to the walls): all the x-faces are unknowns, their dual volumes are full
    ME = 0.5 * (Mx + X(Mx, 1))                                # at the centre of cell (i, j)
    MN = 0.5 * (X(My, -1) + My)                               # (n, n + 1): below the dual volume of x-face (i, j); 0 on the walls
    uE = 0.5 * (ux + X(ux, 1))
    uN = np.zeros((n, n + 1))
    uN[:, 1:n] = 0.5 * (ux[:, :-1] + ux[:, 1:])
    dmx = -(ME - X(ME, -1) + MN[:, 1:] - MN[:, :-1])
    dpx = -(ME * uE - X(ME * uE, -1) + (MN * uN)[:, 1:] - (MN * uN)[:, :-1])
    # y-component (normal to the walls): unknowns are the faces j = 1 .. n - 1
    v = uy[:, 1:n]
    mv = 0.5 * (m[:, :-1] + m[:, 1:])
    MC = 0.5 * (My[:, :-1] + My[:, 1:])                       # (n, n): at the centre of cell (i, j)
    vC = 0.5 * (uy[:, :-1] + uy[:, 1:])                       # includes the wall value 0
    MT = 0.5 * (Mx[:, :-1] + Mx[:, 1:])                       # (n, n - 1): on the left of the dual volume of y-face (i, j)
    vT = 0.5 * (X(v, -1) + v)
    dmv = -(MC[:, 1:] - MC[:, :-1] + X(MT, 1) - MT)
    dpv = -((MC * vC)[:, 1:] - (MC * vC)[:, :-1] + X(MT * vT, 1) - MT * vT)
    half = 0.5 * (m[:, 0] + m[:, -1])                         # the wall halves' masses
    dhalf = 0.5 * (dm[:, 0] + dm[:, -1])
    w1 = max(abs(mv.sum() + half.sum() - m.sum()) / m.sum(), abs(dmv.sum() + dhalf.sum() - dm.sum()) / np.abs(dm).sum(),
             np.abs(dmv - 0.5 * (dm[:, :-1] + dm[:, 1:])).max() / np.abs(dm).max())
    w2 = abs(dpx.sum()) / np.abs(dpx).sum()
    wall_flux = (MC * vC)[:, 0].sum() - (MC * vC)[:, -1].sum()          # = sum of (M_1 / 2)(v_1 / 2) at the two walls
    assert abs(wall_flux - (0.25 * My[:, 1] * uy[:, 1]).sum() + (0.25 * My[:, n - 1] * uy[:, n - 1]).sum()) < 1e-12 * np.abs(dpv).sum()
    w3 = abs(dpv.sum() - wall_flux) / np.abs(dpv).sum()
    ke = (ux * dpx - 0.5 * ux ** 2 * dmx).sum() + (v * dpv - 0.5 * v ** 2 * dmv).sum()
    w4 = abs(ke) / (np.abs(ux * dpx).sum() + np.abs(v * dpv).sum())
    return w1, w2, w3, w4, abs(wall_flux) / np.abs(dpv).sum()


def wall_loss_order(power):
    """The size of the wall-normal momentum flux into the wall halves for a smooth field, uniform density:
    the sum over the wall faces of (rho h v_1 / 2)(v_1 / 2), with v = sin(2 pi x) sin(pi y)^power near the wall
    (power 1: a slip wall, v ~ y; power 2: a no-slip wall, v ~ y^2). Returns the observed orders in h."""
    out = []
    for n in (16, 32, 64, 128):
        h = 1.0 / n
        x = (np.arange(n) + 0.5) * h
        v1 = np.sin(2 * np.pi * x) * np.sin(np.pi * h) ** power
        out.append(float((0.25 * h * v1 * v1).sum()))
    return [np.log2(out[i] / out[i + 1]) for i in range(len(out) - 1)]


def small_mass(ratio, C, form, face, theta=None, offset=0.0, n=64, travel=30):
    """max |w| over the run / max |w| at the start. The slab's edges start on grid faces (offset 0) or inside cells."""
    h = 1.0 / n
    rho1, rho2 = 1.0, 1.0 / ratio
    xf = np.arange(n + 1) * h
    overlap = lambda lo, hi, a, b: np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0.0, None)   # noqa: E731
    a, b = (8 + offset) * h, (24 + offset) * h
    x = (np.arange(n) + 0.5) * h
    w = np.sin(2 * np.pi * (x if form == "cell" else x + 0.5 * h)) + 1e-3 * np.random.default_rng(0).standard_normal(n)
    w0 = peak = np.abs(w).max()
    for _ in range(int(travel / C)):
        m = h * (rho2 + (rho1 - rho2) * overlap(xf[:-1], xf[1:], a, b) / h)
        phi1 = overlap(xf[1:] - C * h, xf[1:], a, b)             # the volume of phase 1 through the right face of cell i
        Mr = rho1 * phi1 + rho2 * (C * h - phi1)
        a, b = a + C * h, b + C * h
        m1 = h * (rho2 + (rho1 - rho2) * overlap(xf[:-1], xf[1:], a, b) / h)
        assert np.abs(m1 - (m - Mr + np.roll(Mr, 1))).max() < 1e-13 * h
        if form == "cell":
            mm, mm1, out = m, m1, Mr
        else:
            mm, mm1 = 0.5 * (m + np.roll(m, -1)), 0.5 * (m1 + np.roll(m1, -1))
            out = 0.5 * (Mr + np.roll(Mr, -1))                   # through the centre of cell i + 1
        assert (mm - out).min() > -1e-15 * h                     # the outflow never exceeds the donor's mass
        slope = np.zeros(n) if face == "donor" else 0.5 * (np.roll(w, -1) - np.roll(w, 1))
        if theta is not None:
            slope = np.where(out * (1 - C) / 2 > theta * np.maximum(mm - out, 0.0), 0.0, slope)
        wh = w + 0.5 * (1 - C) * slope
        e0 = (mm * w * w).sum()
        w = (mm * w - out * wh + np.roll(out * wh, 1)) / mm1
        if face == "donor":
            assert (mm1 * w * w).sum() <= e0 * (1 + 1e-12)       # the energy never grows with the donor value
        peak = max(peak, np.abs(w).max())
    return peak / w0


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    worst = dict(T1=0.0, T2=0.0, T3=0.0, T4=0.0, T4up=-np.inf)
    for n in (6, 8, 12):
        for _ in range(5):
            h, ux, uy, Mx, My, m = setup(n, rng)
            r = rates(ux, uy, Mx, My, m)
            scale = np.abs(r["dm"]).max()
            worst["T1"] = max(worst["T1"], np.abs(r["dmx"] - r["dmx_from_cells"]).max() / scale,
                              np.abs(r["dmy"] - r["dmy_from_cells"]).max() / scale)
            worst["T3"] = max(worst["T3"], abs(r["dpx"].sum()) / np.abs(r["dpx"]).sum(), abs(r["dpy"].sum()) / np.abs(r["dpy"]).sum())
            ke = (ux * r["dpx"] - 0.5 * ux ** 2 * r["dmx"]).sum() + (uy * r["dpy"] - 0.5 * uy ** 2 * r["dmy"]).sum()
            worst["T4"] = max(worst["T4"], abs(ke) / np.abs(ux * r["dpx"]).sum())
            ru = rates(ux, uy, Mx, My, m, upwind=True)
            keu = (ux * ru["dpx"] - 0.5 * ux ** 2 * ru["dmx"]).sum() + (uy * ru["dpy"] - 0.5 * uy ** 2 * ru["dmy"]).sum()
            worst["T4up"] = max(worst["T4up"], keu / np.abs(ux * ru["dpx"]).sum())
            # free stream: a uniform velocity, any densities and phase shares; d(u)/dt = (dp - u dm) / m
            U = (1.0, 0.37)
            h, ux, uy, Mx, My, m = setup(n, rng, uniform=U)
            for up in (False, True):
                r = rates(ux, uy, Mx, My, m, upwind=up)
                worst["T2"] = max(worst["T2"], np.abs((r["dpx"] - U[0] * r["dmx"]) / r["mx"]).max() * h,
                                  np.abs((r["dpy"] - U[1] * r["dmy"]) / r["my"]).max() * h)
    print("(T1) 双対の質量の式（双対の流束から）と、セルの質量の式の平均との差（相対）：%.1e" % worst["T1"])
    print("(T2) 一様な速度 (1, 0.37)、密度比 1000、乱数の相の割合：速度の時間変化 × h：%.1e（中心・上流とも）" % worst["T2"])
    print("(T3) 運動量の総和の時間変化（相対）：%.1e" % worst["T3"])
    print("(T4) 運動エネルギーの総和の、輸送による時間変化（相対）：中心 %.1e、上流 %.2f（負：散逸）" % (worst["T4"], worst["T4up"]))
    assert worst["T1"] < 1e-12 and worst["T2"] < 1e-10 and worst["T3"] < 1e-12 and worst["T4"] < 1e-12 and worst["T4up"] < 0
    ww = np.max([walls(n, rng) for n in (6, 8, 12) for _ in range(5)], axis=0)
    print("壁（x 周期、y 壁）：(W1) 質量の和 %.1e、(W2) 壁に平行な総運動量の変化 %.1e、(W3) 壁に垂直な総運動量の変化 − 壁の半分への流束 %.1e、"
          "(W4) 運動エネルギー %.1e" % tuple(ww[:4]))
    print("  壁の半分への流束の大きさ（乱数の速度、相対）：%.2f。滑らかな場での次数：すべる壁（v ~ y）%s、粘着の壁（v ~ y^2）%s"
          % (ww[4], ", ".join("%.2f" % o for o in wall_loss_order(1)), ", ".join("%.2f" % o for o in wall_loss_order(2))))
    assert ww[:4].max() < 1e-12
    print("小さい質量の側（1 次元の帯。最大の |w| ÷ 初めの最大。CFL 0.5・0.3、帯の端が面の上・0.3 セルずれ、の 4 通りの最大）")
    print("  %-8s %-6s %-10s %-12s %-14s %-14s" % ("形", "密度比", "上流", "傾きつき", "+ 制限 θ = 1", "+ 制限 θ = 3"))
    for form in ("cell", "dual"):
        for ratio in (1.0, 10.0, 100.0, 1000.0):
            r = [max(small_mass(ratio, C, form, fc, th, off) for C in (0.5, 0.3) for off in (0.0, 0.3))
                 for fc, th in (("donor", None), ("slope", None), ("slope", 1.0), ("slope", 3.0))]
            print("  %-8s %-6g %-10.3f %-12.2e %-14.3f %-14.3f" % (({"cell": "セル", "dual": "双対"}[form], ratio) + tuple(r)))
            assert r[0] <= 1.0 + 1e-12 and r[2] < 1.01                       # (T5); the limited form stays bounded
            assert r[1] < 1.01 if ratio == 1.0 else (r[1] > 1e3 if ratio >= 100.0 else True)   # (T6)
    print("ok")
