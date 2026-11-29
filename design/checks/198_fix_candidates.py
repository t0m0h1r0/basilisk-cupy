"""design/198 の 6 節（最小の修正の候補）の確認。ソルバーは動かさない。

  OMP_NUM_THREADS=1 python -u design/checks/198_fix_candidates.py     （空いた計算機で約 3 分）
  OMP_NUM_THREADS=1 python -u design/checks/198_fix_candidates.py F   （8.8 節の表 F1・F2。約 8 分）

A. 敏感な範囲の幅：線形の模型（198_linear_mode.py）で、界面の上の行の基底の体積率 f_int を 0 から増やしたときの
   1 ステップの倍率。界面が面からどれだけ離れると増幅が消えるか。
B. 候補 (a)（全ての面で、法線の速度をセルの密度で加重して補間）を同じ模型に入れた倍率。
C. 候補 (a) と変形 (a2)（密度の違う面で、両側の片側の線形の再構成を密度で加重）の精度：滑らかな発散 0 の速度場をセルに与え、面に補間して射影した後の、界面の近くの面の法線の速度の
   誤差（算術平均と比べる）。周期（x）・壁（y）の N x N の小さい格子で、射影を直接解く。
"""
import importlib.util
import os

import numpy as np
import scipy.sparse as sps
import scipy.sparse.linalg as spla

_spec = importlib.util.spec_from_file_location("lm", os.path.join(os.path.dirname(__file__), "198_linear_mode.py"))
lm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lm)


def window(n=32):
    print("A・B. 1 ステップの倍率（x のモードの最大、N = %d、密度比 1000）。f_int：界面の上の行の基底の体積率" % n)
    print("   %-10s" % "f_int" + "".join("%-26s" % ("dt N = %g：現行 / 候補 (a)" % d) for d in (0.29, 0.1, 0.02)))
    for fi in (0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3):
        row = []
        for dtn in (0.29, 0.1, 0.02):
            r0, m0 = lm.worst(n, dtn, f_int=fi)
            r1, m1 = lm.worst(n, dtn, f_int=fi, mass_faces=True)
            row.append("%-26s" % ("%.3f / %.3f" % (r0, r1)))
        print("   %-10g" % fi + "".join(row))
    print("   候補 (a)、dt N = 0.5：", ", ".join("f_int %g: %.3f" % (fi, lm.worst(n, 0.5, f_int=fi, mass_faces=True)[0])
                                              for fi in (0.0, 1e-3, 1e-2, 0.1)))
    print("   密度比 100・300、f_int = 0、dt N = 0.29：現行 / 候補 (a)  ",
          ", ".join("%g: %.3f / %.3f" % (r, lm.worst(n, 0.29, ratio=r)[0], lm.worst(n, 0.29, ratio=r, mass_faces=True)[0])
                    for r in (100.0, 300.0)))


# --- C. accuracy of the projected face velocity ------------------------------------------------------------------
def projected_error(n, waves, offset, ratio=1000.0, weighted=False):
    """Cells: point values of u = psi_y, v = -psi_x, psi = sin(kx) g(y) / k. Faces: interpolate (arithmetic or
    density-weighted), project with alpha = 2 / (rho_a + rho_b). Returns the max errors of the normal velocity on the
    y-faces j0 and j0 + 1 (the faces of the row that holds the interface) before and after the projection, against
    the exact face averages (which are discretely divergence-free)."""
    h = 1.0 / n
    k = 2.0 * np.pi * waves
    g = lambda y: np.sin(np.pi * y) * (1.0 + y)
    dg = lambda y: np.pi * np.cos(np.pi * y) * (1.0 + y) + np.sin(np.pi * y)
    xc = (np.arange(n) + 0.5) * h
    yc = (np.arange(n) + 0.5) * h
    j0 = n // 2
    yI = (j0 + offset) * h                                   # the flat interface
    f = np.clip((yI - (yc - 0.5 * h)) / h, 0.0, 1.0)         # by row
    rho = (1.0 / ratio + (1.0 - 1.0 / ratio) * f)[None, :] * np.ones((n, 1))   # [i, j]
    X, Y = np.meshgrid(xc, yc, indexing="ij")
    u = np.sin(k * X) * dg(Y) / k
    v = -np.cos(k * X) * g(Y)
    # exact face averages: x-face at (x_i - h/2, y_j) averaged over y; y-face at (x_i, y_j - h/2) averaged over x
    xf = xc - 0.5 * h
    yf = np.arange(n + 1) * h
    ux_ex = np.sin(k * xf)[:, None] * ((g(yc + 0.5 * h) - g(yc - 0.5 * h)) / h)[None, :] / k
    vy_ex = -((np.sin(k * (xc + 0.5 * h)) - np.sin(k * (xc - 0.5 * h))) / (k * h))[:, None] * g(yf)[None, :]
    w = rho if weighted else np.ones_like(rho)
    ux = (w * u + np.roll(w * u, 1, axis=0)) / (w + np.roll(w, 1, axis=0))          # face i - 1/2
    vy = np.zeros((n, n + 1))
    vy[:, 1:n] = (w[:, :-1] * v[:, :-1] + w[:, 1:] * v[:, 1:]) / (w[:, :-1] + w[:, 1:])
    if weighted == "one-sided":
        # (a2): where the two densities differ, the density-weighted mean of the two one-sided linear
        # reconstructions (v_a + (v_a - v_aa)/2 from below, v_b - (v_bb - v_b)/2 from above); arithmetic elsewhere
        for j in range(2, n - 1):
            if rho[0, j - 1] != rho[0, j]:
                lo = 1.5 * v[:, j - 1] - 0.5 * v[:, j - 2]
                hi = 1.5 * v[:, j] - 0.5 * v[:, j + 1]
                vy[:, j] = (rho[:, j - 1] * lo + rho[:, j] * hi) / (rho[:, j - 1] + rho[:, j])
    if weighted == "continuous":
        # (a2), continuous in the densities: (1 - |w|) arithmetic mean + |w| one-sided extrapolation from the heavy side
        vy[:, 1:n] = 0.5 * (v[:, :-1] + v[:, 1:])
        for j in range(2, n - 1):
            w = (rho[0, j - 1] - rho[0, j]) / (rho[0, j - 1] + rho[0, j])
            ext = (1.5 * v[:, j - 1] - 0.5 * v[:, j - 2]) if w >= 0 else (1.5 * v[:, j] - 0.5 * v[:, j + 1])
            vy[:, j] = (1.0 - abs(w)) * 0.5 * (v[:, j - 1] + v[:, j]) + abs(w) * ext
    ax = 2.0 / (rho + np.roll(rho, 1, axis=0))
    ay = np.zeros((n, n + 1))
    ay[:, 1:n] = 2.0 / (rho[:, :-1] + rho[:, 1:])
    idx = lambda i, j: (i % n) * n + j
    rows, cols, vals = [], [], []
    div = (np.roll(ux, -1, axis=0) - ux) / h + (vy[:, 1:] - vy[:, :-1]) / h
    for i in range(n):
        for j in range(n):
            c = idx(i, j)
            for (ii, jj, a) in ((i - 1, j, ax[i, j]), (i + 1, j, ax[(i + 1) % n, j]),
                                (i, j - 1, ay[i, j]), (i, j + 1, ay[i, j + 1])):
                if 0 <= jj < n:
                    rows += [c, c]
                    cols += [idx(ii, jj), c]
                    vals += [a / h**2, -a / h**2]
    A = sps.csr_matrix((vals, (rows, cols)), shape=(n * n, n * n)).tolil()
    b = div.reshape(-1).copy()
    A[0, :] = 0.0
    A[0, 0] = 1.0
    b[0] = 0.0
    p = spla.spsolve(A.tocsr(), b).reshape(n, n)
    vy2 = vy.copy()
    vy2[:, 1:n] -= ay[:, 1:n] * (p[:, 1:] - p[:, :-1]) / h
    faces = (j0, j0 + 1)
    scale = np.abs(vy_ex[:, j0]).max()
    return tuple(np.abs(q[:, faces] - vy_ex[:, faces]).max() / scale for q in (vy, vy2))


def accuracy():
    print("C. 界面の行の上下の面の法線の速度の誤差（最大、厳密な値の最大で割った値）：射影の前 → 後")
    for waves in (1, 4):
        for off in (0.0, 0.3, 0.7):
            print("   波数 %d、界面の位置 面 + %.1f セル" % (waves, off))
            for name, wgt in (("算術平均", False), ("候補 (a)", True), ("変形 (a2)", "one-sided"), ("(a2) 連続", "continuous")):
                row = []
                for n in (16, 32, 64, 128):
                    e0, e1 = projected_error(n, waves, off, weighted=wgt)
                    row.append("%.1e → %.1e" % (e0, e1))
                print("      %-8s N = 16 / 32 / 64 / 128： %s" % (name, "   ".join(row)))


def a2_table(n=32):
    print("D. 候補 (a2)（片側の再構成 + 密度の加重）の 1 ステップの倍率（線形の模型、N = %d）：現行 / (a) / (a2)" % n)
    for ratio in (1000.0, 100.0):
        for fi in (0.0, 1e-3, 1e-2, 0.3):
            row = []
            for dtn in (0.29, 0.1, 0.02):
                r = [lm.worst(n, dtn, ratio=ratio, f_int=fi, **kw)[0]
                     for kw in ({}, {"mass_faces": True}, {"mass_faces": "one-sided"})]
                row.append("%.3f / %.3f / %.3f" % tuple(r))
            print("   密度比 %-5g f_int %-6g  dt N = 0.29: %s   0.1: %s   0.02: %s" % (ratio, fi, row[0], row[1], row[2]))


def pi_table():
    """The range of the time step in which the growth disappears: Pi = (F / rho_L) dt^2 / h (the distance the light
    phase is moved by the driving force in one step, in cells). One-step gain of the linear model, interface on a face,
    for (a) and the continuous (a2), at different N, F and density ratios but the same Pi."""
    print("E. 候補 (a)・(a2 連続) の 1 ステップの倍率と、Pi = (F/rho_L) dt^2 / h（線形の模型、面の上）")
    print("   %-28s" % "N, F, 密度比" + "".join("Pi = %-14g" % x for x in (0.3, 1.0, 2.0, 4.0, 8.0)))
    for n, F, ratio in ((32, 1.0, 1000.0), (16, 1.0, 1000.0), (64, 1.0, 1000.0), (32, 4.0, 1000.0), (32, 1.0, 300.0), (32, 1.0, 100.0)):
        row = []
        for Pi in (0.3, 1.0, 2.0, 4.0, 8.0):
            dt = np.sqrt(Pi * (1.0 / n) / (F * ratio))           # rho_L = 1 / ratio
            dtn = dt * n
            r = [lm.worst(n, dtn, ratio=ratio, F=F, **kw)[0] for kw in ({"mass_faces": True}, {"mass_faces": "continuous"})]
            row.append("%.3f / %-8.3f" % tuple(r))
        print("   %-28s" % ("%d, %g, %g" % (n, F, ratio)) + "".join("%-19s" % x for x in row))


def restriction_table():
    """8.8 節（B の判断による追記）：(1) 現行の補間は、時間刻みの制限（Pi <= 0.3）だけで増幅が消えるか。
    (2) (a2) の「Pi <= 0.3 で増幅なし」が、粘性の規模にどう依るか（mu = s (1, 1/55)。kappa_L = 軽い相の nu dt / h^2）。"""
    def gain(n, Pi, F=1.0, ratio=1000.0, **kw):
        dt = np.sqrt(Pi * (1.0 / n) / (F * ratio))
        return lm.worst(n, dt * n, ratio=ratio, F=F, **kw)[0], dt
    print("F1. 現行の補間（算術平均）、面の上：1 ステップの倍率と Pi")
    for n in (32, 64):
        print("   N = %-3d " % n + "  ".join("Pi = %g: %.3f" % (P, gain(n, P)[0]) for P in (0.3, 0.1, 0.03, 0.01, 0.003, 0.001)))
    for fi in (0.001, 0.01):
        print("   N = 32、f_int = %g " % fi + "  ".join("Pi = %g: %.3f" % (P, gain(32, P, f_int=fi)[0]) for P in (0.3, 0.1, 0.03, 0.01)))
    print("F2. (a2 連続)、N = 32：倍率 − 1 の最大（f_int = 0・0.001・0.01）と、粘性の規模 s（括弧は kappa_L と、1 時間あたりの成長率）")
    for s_ in (1.0, 0.3, 0.1, 0.01):
        row = []
        for P in (0.03, 0.1, 0.3):
            g = [gain(32, P, mass_faces="continuous", f_int=fi, mu=(s_, s_ / 55.0)) for fi in (0.0, 0.001, 0.01)]
            m, dt = max(x[0] for x in g) - 1.0, g[0][1]
            row.append("Pi = %g: %.1e（%.2g、%.2g）" % (P, m, 18.0 * s_ * dt * 32 * 32, np.log1p(m) / dt))
        print("   s = %-5g " % s_ + "  ".join(row))
    print("F3. (a2 連続)、Pi = 0.3、mu = (1, 1/55)：駆動 F と N（倍率 − 1 の最大、f_int = 0・0.001・0.01・0.1・0.5。括弧は kappa_L）")
    for n, F in ((32, 1.0), (32, 4.0), (32, 16.0), (64, 4.0)):
        g = [gain(n, 0.3, F=F, mass_faces="continuous", f_int=fi) for fi in (0.0, 0.001, 0.01, 0.1, 0.5)]
        print("   N = %-3d F = %-3g  %.1e（%.2g）" % (n, F, max(x[0] for x in g) - 1.0, 18.0 * g[0][1] * n * n))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "F":       # 約 8 分
        restriction_table()
        sys.exit(0)
    accuracy()
    window()
    a2_table()
    pi_table()
