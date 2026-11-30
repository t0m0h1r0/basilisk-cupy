"""design/319 の 2 節の確認：セルの相の質量（VOF の質量の流束）と、固定の双対の制御体積の質量・運動量の輸送の整合。
周期の n × n の格子で、等式を数値で確かめる（半離散：時間の微分の形。ソルバーは動かさない）。

  セルの質量        dm_i/dt = -(セルの面の質量の流束の和)          （VOF の流束。ここでは、発散なしの乱数の面の速度と、
                                                                    面ごとの乱数の相の割合 c_F から作る）
  双対の質量        m_F = (m_L + m_R) / 2
  双対の面の流束    面の法線の方向：両隣のセルの面の流束の平均。接線の方向：両側のセルの、同じ向きの面の流束の平均
  運動量の流束      (双対の面の質量の流束) × (運ばれる速度 û：ここでは両隣の面の速度の平均)

確かめる等式：(T1) 双対の質量の式が、セルの質量の式から厳密に出る。(T2) 一様な速度は、密度と流束に依らず保たれる。
(T3) 運動量の総和は変わらない。(T4) 中心の û なら、運動エネルギーの総和は輸送で変わらない（半離散）。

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
    print("ok")
