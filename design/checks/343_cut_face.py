"""design/343 の確認：界面に切られた行（接線の成分の面を界面が切る）の、体積の流束の作り方。
層の二相の、密度で加重した Helmholtz 射影の厳密解（design/checks/319_mac_layered.py と同じ問題）で比べる。
ソルバーは動かさない。旧い方式のコードも使わない。

  体積の流束（切られた行の x の面）  u_x = −∂_x [ s p^下/ρ_下 + (1 − s) p^上/ρ_上 ]
      s：行の中の下の相の割合。 p^下・p^上：行の中の、それぞれの相の部分の圧力
  法線の面（y の面）                 u_y = w_y − (p_j − p_{j−1}) / (h ρ_θ)、ρ_θ は行の中心を結ぶ線分の上の相の割合での算術平均
  発散 0：  ∂_x u_x + (u_y^上 − u_y^下)/h = 0   → 圧力の連立（対称とは限らない）

p^下・p^上 の作り方（3 通り）
  node      ：どちらも、その行の圧力 p_j（何も延長しない。319 の「調和」の変種と同じ）
  jump      ：行の中心のある相 X の側の片側の勾配と、界面の条件（p 連続、(1/ρ) ∂_n p 連続）で、もう一方の相の部分へ延長
  phase     ：それぞれの相の部分の圧力を、**同じ相の最も近い行**から、その相の側の片側の勾配で延長（界面の条件を使わない）

予測（実行の前に固定）
  (P1) node：界面の位置によって（行の中心が重い相にある場合）、接線の流束の誤差が O(1)（0.3 以上）で、格子とともに減らない。
  (P2) jump：密度比 1e3 では収束する（N = 64 → 256 の次数 1.5 以上）が、誤差が密度比に比例して増える
       （同じ N で、密度比 1e6 の誤差が 1e3 の 100 倍以上）。理由：重い相の側の 2 次の誤差が、軽い相の移動度 1/ρ_L で流束になる。
  (P3) phase：法線の速度と、切られた行の接線の流束（面の平均）の最大の誤差が、次数 1.5 以上で収束し、
       密度比 1e3 と 1e6 で 2 倍以内。
  (P4) phase の圧力の行列は対称でない（非対称の部分の相対の大きさ 1e-3 以上）。

実行：python design/checks/343_cut_face.py        （numpy。数秒）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("mac_layered", pathlib.Path(__file__).with_name("319_mac_layered.py"))
_ly = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ly)


def run(n, a, b, ratio, variant, m=1):
    fields, k = _ly.exact(a, b, ratio, m)
    h = 1.0 / n
    th = k * h
    wrap = lambda y: a + np.mod(y - a, 1.0)                   # noqa: E731
    xq, wq = np.polynomial.legendre.leggauss(12)
    rH, rL = 1.0, 1.0 / ratio
    heavy = lambda y: (np.mod(y - a, 1.0) < (b - a))          # noqa: E731
    # rows: lower share s, densities of the lower / upper phase (pure rows: s = 1, both the same)
    s = np.ones(n)
    rlo = np.zeros(n)
    rup = np.zeros(n)
    ux_exact = np.zeros(n, complex)
    for j in range(n):
        lo, hi = j * h, (j + 1) * h
        edges = [e for e in (a, b, a + 1.0, b + 1.0, a - 1.0, b - 1.0) if lo < e < hi]
        assert len(edges) <= 1
        rlo[j] = rH if heavy(lo + 1e-9) else rL
        rup[j] = rH if heavy(hi - 1e-9) else rL
        cuts = [lo] + edges + [hi]
        if edges:
            s[j] = (edges[0] - lo) / h
        for l, r in zip(cuts[:-1], cuts[1:]):
            y = 0.5 * (l + r) + 0.5 * (r - l) * xq
            p, dp, rho = fields(wrap(y))
            ux_exact[j] += (-1j * k * p / rho * wq).sum() * 0.5 * (r - l) / h
    cut = s < 1.0 - 1e-12
    yf = np.arange(n) * h
    pf, dpf, rhof = fields(wrap(yf + 1e-12))
    sinc = np.sin(th / 2) / (th / 2)
    wy = np.cos(2 * np.pi * yf) * sinc
    uy_exact = (np.cos(2 * np.pi * yf) - dpf / rhof) * sinc
    # normal faces: the density of the segment between the row centres
    rho_th = np.zeros(n)
    for j in range(n):
        y = (j - 0.5 + (np.arange(400) + 0.5) / 400) * h
        rho_th[j] = np.where(heavy(y), rH, rL).mean()
    # P[j] : row vector giving  s p_lo / rho_lo + (1 - s) p_up / rho_up  as a combination of the row pressures
    P = np.zeros((n, n))
    for j in range(n):
        jm, jp, jmm, jpp = (j - 1) % n, (j + 1) % n, (j - 2) % n, (j + 2) % n
        if not cut[j]:
            P[j, j] = 1.0 / rlo[j]
            continue
        sj = s[j]
        wlo, wup = sj / rlo[j], (1.0 - sj) / rup[j]
        lower_is_centre = sj > 0.5
        if variant == "node":
            P[j, j] = wlo + wup
        elif variant == "jump":
            if lower_is_centre:                               # g = (p_j - p_jm) / h in the lower phase
                o_lo, d_int, o_up = sj / 2 - 0.5, sj - 0.5, (1 - sj) / 2
                c_g = wlo * o_lo + wup * (d_int + rup[j] / rlo[j] * o_up)
                P[j, j] += wlo + wup + c_g
                P[j, jm] -= c_g
            else:                                             # g = (p_jp - p_j) / h in the upper phase
                o_up, d_int, o_lo = sj / 2, sj - 0.5, -sj / 2
                c_g = wup * o_up + wlo * (d_int + rlo[j] / rup[j] * o_lo)
                P[j, j] += wlo + wup - c_g
                P[j, jp] += c_g
        elif variant == "phase":
            if lower_is_centre:
                o_lo = sj / 2 - 0.5                           # lower part from the row's own node
                P[j, j] += wlo * (1 + o_lo)
                P[j, jm] -= wlo * o_lo
                dist = 1.0 - sj / 2                           # upper part from row j + 1 (same phase), downwards
                P[j, jp] += wup * (1 + dist)
                P[j, jpp] -= wup * dist
            else:
                o_up = sj / 2
                P[j, j] += wup * (1 - o_up)
                P[j, jp] += wup * o_up
                dist = 0.5 + sj / 2                           # lower part from row j - 1, upwards
                P[j, jm] += wlo * (1 + dist)
                P[j, jmm] -= wlo * dist
    dx2 = -(2 * np.sin(th / 2) / h) ** 2                      # d_x d_x for the mode
    A = dx2 * (-P)                                            # d_x u_x = -d_x d_x (P p)
    rhs = np.zeros(n, complex)
    for j in range(n):
        jp, jm = (j + 1) % n, (j - 1) % n
        # (u_y[j+1] - u_y[j]) / h with u_y[j] = w_y[j] - (p_j - p_{j-1}) / (h rho_th[j])
        A[j, jp] -= 1.0 / (h * h * rho_th[jp])
        A[j, j] += 1.0 / (h * h * rho_th[jp]) + 1.0 / (h * h * rho_th[j])
        A[j, jm] -= 1.0 / (h * h * rho_th[j])
        rhs[j] = -(wy[jp] - wy[j]) / h
    p = np.linalg.solve(A, rhs)
    dxm = 2j * np.sin(th / 2) / h
    ux = -dxm * (P @ p)
    uy = wy - (p - np.roll(p, 1)) / (h * rho_th)
    en, et = np.abs(uy - uy_exact), np.abs(ux - ux_exact)
    sym = np.abs(A - A.conj().T).max() / np.abs(A).max()
    ev = np.linalg.eigvals(A)
    return dict(n=float(en.max()), t_cut=float(et[cut].max()), t_pure=float(et[~cut].max()), sym=float(sym),
                ev_min_real=float(ev.real.min()), ev_imag=float(np.abs(ev.imag).max() / np.abs(ev).max()))


NS = (32, 64, 128, 256)
POS = ((0.2137, 0.7411), (0.2531, 0.7453), (0.3183, 0.6817))

if __name__ == "__main__":
    for variant in ("node", "jump", "phase"):
        for ratio in (1e3, 1e6):
            rr = [[run(n, a, b, ratio, variant) for a, b in POS] for n in NS]
            w = lambda key: [max(x[key] for x in row) for row in rr]   # noqa: E731
            o = lambda v: np.log(v[1] / v[-1]) / np.log(NS[-1] / NS[1])   # noqa: E731
            print("%-6s 密度比 %-6g 法線 %s（%.2f） 切られた行の接線 %s（%.2f） ほかの行の接線 %s（%.2f）"
                  % (variant, ratio, " ".join("%.1e" % x for x in w("n")), o(w("n")), " ".join("%.1e" % x for x in w("t_cut")), o(w("t_cut")),
                     " ".join("%.1e" % x for x in w("t_pure")), o(w("t_pure"))))
            print("       行列：非対称の部分 %.1e、固有値の実部の最小 %.2e、虚部の最大 / 絶対値の最大 %.1e"
                  % (max(x["sym"] for row in rr for x in row), min(x["ev_min_real"] for row in rr for x in row), max(x["ev_imag"] for row in rr for x in row)))
    print("界面の位置の走査（実行の後に足した。phase。行の中の位置 23 通り：薄い部分 0.001・0.01・0.99・0.999 を含む）")
    for n in (64, 128):
        h = 1.0 / n
        for ratio in (1e3, 1e6):
            res = []
            for fr in [kk / 20.0 for kk in range(1, 20)] + [0.001, 0.01, 0.99, 0.999]:
                res.append(run(n, (int(0.21 * n) + 0.37) * h, (int(0.74 * n) + fr) * h, ratio, "phase"))
            print("   N = %-3d 密度比 %-6g 法線 %.1e  切られた行の接線 %.1e  ほかの行の接線 %.1e  非対称の部分 %.1e  固有値の虚部 %.1e"
                  % (n, ratio, max(x["n"] for x in res), max(x["t_cut"] for x in res), max(x["t_pure"] for x in res),
                     max(x["sym"] for x in res), max(x["ev_imag"] for x in res)))
    print("ok（予測との照合は design/343）")
