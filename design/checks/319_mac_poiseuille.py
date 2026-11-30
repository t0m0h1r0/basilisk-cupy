"""design/319 の 8 節の確認：#198（二層 Poiseuille、界面が格子の面の上で増幅する）の線形の模型を、固定 MAC（T = I）に替えたもの。
`design/checks/198_linear_mode.py` と同じ省略（基底の流れによる擾乱の移流なし、粘性の係数の擾乱なし、VOF の上流の切り替えなし）、
同じ記号（x は Fourier のモード、y は N 行、界面は行 j0 − 1 と j0 の間の面）。ソルバーは動かさない。

固定 MAC の 1 ステップ（擾乱について）。状態は (δf, 面の速度 u〔x の面、行ごと〕, v〔y の面〕) だけ：
  1. VOF：界面の面の速度 v_I（状態そのもの）で、δf_{j0} += dt v_I/h、δf_{j0−1} −= dt v_I/h
  2. 粘性（陰的、基底の質量）：行ごとの u と、面ごとの v
  3. 力：x の面の加速度の擾乱 δa = −F δρ_x/ρ0²（δρ_x = (ρ_H − ρ_L) cos(kh/2) δf：両隣のセルの平均の質量）
  4. 射影：面の速度の発散を、質量の計量（x の面は行の密度、y の面は上下の行の密度の平均）で厳密に除く
現行の模型との違いは、「セルの速度から面の速度を補間で作る」「面の圧力勾配をセルに平均する」が無いこと（面の速度が状態）。

予測（実行の前に固定）
  界面が面の上・密度比 1000 で、1 ステップの写像のスペクトル半径は 1 + 1e-6 以下（dt N = 0.5・0.29・0.1・0.02、粘性あり・なし）。
  現行の模型（同じ条件）は 1 を超える（`198_linear_mode.py` の値を、同じ実行で並べる）。
  理由：帰還の材料 (ii)（界面の面の速度を、両側のセルの速度の算術平均で作ること）が、固定 MAC には無い。材料 (i)（力の加速度の、
  体積率への感度）は残る。

実行の後に足したもの（予測は外れた：固定 MAC の模型でも、半径は 1 を超える。原因を確かめるための切り替え。予測は固定していない）
  sens = "arithmetic"  力の加速度を、行の算術の質量で作る（候補 1。上の 3.）
  sens = "harmonic"    行の調和平均（並列の移動度）で作る：δa = F (1/ρ_H − 1/ρ_L) cos(kh/2) δf
  sens = "sharp"       面の中心の相の密度で作る：δa = 0（体積率が 1/2 を越えるまで変わらない）
  材料 (i)（力の加速度の、体積率への感度）だけで帰還が閉じているなら、harmonic で大きく下がり、sharp で消えるはず。
  one_sided = "heavy"  VOF の段で、重い行（j0 − 1）の体積率だけを動かす（界面が下がる向き。監修が足した変種：PR #334）
  one_sided = True     VOF の段で、軽い行（j0）の体積率だけを動かす（重い相が上に入る向きだけ。模型の「上流の切り替えなし」は、
                       重い行にも同じ大きさの逆符号の体積率の擾乱を入れている。harmonic では、その重い行の項が同じ大きさの力の擾乱を作る）

実行：python design/checks/319_mac_poiseuille.py        （numpy。約 1 分）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("lin198", pathlib.Path(__file__).with_name("198_linear_mode.py"))
_old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_old)


def mac_step_matrix(n, m, dtn, ratio=1000.0, mu=(1.0, 1.0 / 55.0), F=1.0, viscous=True, sens="arithmetic", one_sided=False):
    h = 1.0 / n
    dt = dtn / n
    k = 2.0 * np.pi * m
    cx = np.cos(k * h / 2.0)
    dx = 2j * np.sin(k * h / 2.0) / h
    rho1, rho2 = 1.0, 1.0 / ratio
    drho = rho1 - rho2
    j0 = n // 2
    f0 = np.where(np.arange(n) < j0, 1.0, 0.0)
    rho0 = rho2 + drho * f0                                  # rows (the x-faces' density)
    mu0 = mu[1] + (mu[0] - mu[1]) * f0
    rhoy = np.empty(n + 1)                                   # y-faces 0 .. n (walls at 0 and n)
    rhoy[1:n] = 0.5 * (rho0[:-1] + rho0[1:])
    rhoy[0], rhoy[n] = rho0[0], rho0[-1]
    fy = np.empty(n + 1)
    fy[1:n] = 0.5 * (f0[:-1] + f0[1:])
    fy[0], fy[n] = f0[0], f0[-1]
    muy = mu[1] + (mu[0] - mu[1]) * fy
    ax, ay = 1.0 / rho0, 1.0 / rhoy
    k2 = -(dx * dx).real                                     # 4 sin^2(kh/2) / h^2
    # pressure operator D M^-1 D^T for the mode (cells = rows)
    A = np.zeros((n, n))
    for j in range(n):
        A[j, j] -= ax[j] * k2
        if j > 0:
            A[j, j] -= ay[j] / h**2
            A[j, j - 1] += ay[j] / h**2
        if j < n - 1:
            A[j, j] -= ay[j + 1] / h**2
            A[j, j + 1] += ay[j + 1] / h**2
    Ainv = np.linalg.inv(A)
    # implicit viscosity: u on the rows (no-slip walls by reflection), v on the y-faces 1 .. n-1 (zero on the walls)
    Vu = np.zeros((n, n))
    for j in range(n):
        lo, hi = muy[j] / h**2, muy[j + 1] / h**2
        Vu[j, j] = rho0[j] / dt + mu0[j] * k2 + lo + hi
        if j > 0:
            Vu[j, j - 1] -= lo
        else:
            Vu[j, j] += lo
        if j < n - 1:
            Vu[j, j + 1] -= hi
        else:
            Vu[j, j] += hi
    Vv = np.zeros((n - 1, n - 1))
    for a_ in range(n - 1):
        j = a_ + 1                                           # face j between rows j - 1 and j
        lo, hi = mu0[j - 1] / h**2, mu0[j] / h**2
        Vv[a_, a_] = rhoy[j] / dt + muy[j] * k2 + lo + hi
        if a_ > 0:
            Vv[a_, a_ - 1] -= lo
        if a_ < n - 2:
            Vv[a_, a_ + 1] -= hi
    Vu_inv, Vv_inv = np.linalg.inv(Vu), np.linalg.inv(Vv)
    size = n + n + (n - 1)

    def step(s):
        df, u, v = s[:n].copy(), s[n:2 * n].copy(), np.zeros(n + 1, dtype=complex)
        v[1:n] = s[2 * n:]
        df[j0] += dt * v[j0] / h
        if one_sided == "heavy":                             # only the heavy row loses heavy fluid (the interface moves down)
            df[j0] -= dt * v[j0] / h
        if one_sided in (False, "heavy"):                    # one_sided True / "light": only the light row gains heavy fluid
            df[j0 - 1] -= dt * v[j0] / h
        if viscous:
            u = Vu_inv @ (rho0 * u / dt)
            v[1:n] = Vv_inv @ (rhoy[1:n] * v[1:n] / dt)
        if sens == "arithmetic":
            u = u + dt * (-F * drho * cx * df / rho0**2)
        elif sens == "harmonic":
            u = u + dt * (F * (1.0 / rho1 - 1.0 / rho2) * cx * df)
        div = dx * u + (v[1:] - v[:-1]) / h
        p = Ainv @ (div / dt)
        u = u - dt * ax * dx * p
        v[1:n] = v[1:n] - dt * ay[1:n] * (p[1:] - p[:-1]) / h
        return np.concatenate([df, u, v[1:n]])

    M = np.zeros((size, size), dtype=complex)
    for i in range(size):
        e = np.zeros(size, dtype=complex)
        e[i] = 1.0
        M[:, i] = step(e)
    return M


def worst(n, dtn, **kw):
    return max((float(max(abs(np.linalg.eigvals(mac_step_matrix(n, m, dtn, **kw))))), m)
               for m in sorted({1, 2, 3, 4, 6, 8, n // 4 + n // 8, n // 2}))


if __name__ == "__main__":
    n = 32
    dts = (0.5, 0.29, 0.1, 0.02)
    print("1 ステップの写像のスペクトル半径の最大（x のモード 1〜N/2、N = %d、界面が面の上）。括弧はそのモード" % n)
    print("%-40s" % "" + "".join("dt N = %-9g" % d for d in dts))
    rows = [("密度比 1000、粘度比 55", dict()), ("同、粘性なし", dict(viscous=False)), ("密度比 100", dict(ratio=100.0)),
            ("密度比 1000、粘度比 1", dict(mu=(1.0, 1.0)))]
    top = 0.0
    for name, kw in rows:
        new = [worst(n, d, **kw) for d in dts]
        old = [_old.worst(n, d, **kw) for d in dts]
        top = max(top, max(x[0] for x in new))
        print("%-40s" % ("固定 MAC：" + name) + "".join("%-14s" % ("%.6f (%d)" % v) for v in new))
        print("%-40s" % ("現行の模型：" + name) + "".join("%-14s" % ("%.3f (%d)" % v) for v in old))
    print("固定 MAC の半径の最大 − 1 = %.1e" % (top - 1.0))
    label = {False: "両方の行", True: "軽い行だけ", "heavy": "重い行だけ"}
    for sens in ("arithmetic", "harmonic", "sharp"):
        for one in (False, True, "heavy"):                   # "heavy": the variant added by the reviewer (PR #334)
            new = [worst(n, d, sens=sens, one_sided=one) for d in dts]
            print("%-40s" % ("固定 MAC、%s、%s：" % (sens, label[one])) + "".join("%-14s" % ("%.6f (%d)" % v) for v in new))
    print("ok（予測との照合は 8 節）")
