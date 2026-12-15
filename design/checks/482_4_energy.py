"""#482 順 4（離散のエネルギーの評価）の自己点検：design/482_4_discrete_energy.md の恒等式を、乱数の場で確かめる（丸めまで）。
小さい行列だけ（数秒）。**確かめる式と線は、流す前に、このコミットに固定して push する。**

(S) 単相・2 次元（x 周期：コンパクトな 6 次の `D_0 T`。y 壁：G1 のコンパクトな閉じ方 S-acc、補間の対は端 2 次）。nx = ny = 16。
  S1  移流の歪対称の形（design/482_3 の 2.1 節）：|u^T M N(u)| / (||u||_M^3 / h) <= 1e-12（発散 0 でない乱数の場で）
  S2  発散 0 の場（射影した乱数の場）で、x の運動量の和 |Σ M_u N_u| / (||u||_M^2 / h) <= 1e-11
  S3  圧力の仕事：発散 0 の場で |u^T M G p| <= 1e-11 × ||u||_M ||G p||_M。粘性（粘着壁）：u^T M L u = −(散逸) で、差が丸め、値は負
(T) 二相・1 次元・周期（質量と運動量を同じ流束で運ぶ形。乱数の質量・質量の流束・速度）
  T1  半離散のエネルギーの変化 = Σ_f 𝓜_f (u_R − u_L)(ĉ_f − (u_L + u_R)/2)（直に計算した値との差が丸め）
  T2  提供側の値：全ての面で生成 <= 0。算術平均：0。3 点の上流寄りの形（N3 の C → 0）：面ごとの符号が両方ある。一様な 𝓜 では和が <= 0
  T3  1 ステップの形（掃過の質量、提供側の値、𝓜 <= m）：Σ m' u'^2 <= Σ m u^2
  T4  質量の流束つきの歪対称の形 `M φ_t + ½ M_t φ = −H N(𝓜; φ)`（2 点の作用素と、6 点の補間 + 4 次の差分）：φ^T H N = 0（丸め）。
      運動量の和の変化 = ½ Σ φ (H div 𝓜 + M_t)（直の値との差が丸め）
最初の実行の記録（消さない）  (S1)〜(S3)・(T2)〜(T4) は当たり。(T1) は「外れ（inf）」：確かめの作りの誤り（相対の差の分母を Σ|面ごとの値| にしたので、
    面ごとの値が全て 0 の算術平均の形で 0 割りになった）。分母を Σ|𝓜||Δu| × max|u| に直した。式と線は変えていない。
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


IP = _load("ip", "482_3_interp_pair.py")
CS = IP.CS
OK = [True]


def expect(name, good, text):
    OK[0] = OK[0] and bool(good)
    print("%s %s  %s" % (name, "当たり" if good else "外れ", text), flush=True)


def periodic_ops(n):
    h = 1.0 / n
    E = np.roll(np.eye(n), 1, axis=1)                          # (E f)_j = f_{j+1}
    A = sum(c * np.linalg.matrix_power(E, k) for c, k in zip(CS.INNER, (-2, -1, 0, 1, 2)))
    T = np.linalg.inv(A)
    Dvc = (E - np.eye(n)) @ T / h                              # vertex j, j+1 -> centre j
    Dcv = -Dvc.T
    Ic = sum(c * np.linalg.matrix_power(E, k) for c, k in zip(IP.INNER, (-2, -1, 0, 1, 2, 3)))
    return Dvc, Dcv, Ic, Ic.T


def wall_ops(n):
    hc = CS.C6.hc_block(5)
    sol = CS.select(hc, "acc")
    O = CS.build(n, sol)
    s2 = IP.solve(hc, sol["hv"], 6, kmax=2)
    Ic, Iv = IP.build(n, hc, sol["hv"], s2)
    return O, Ic, Iv


def single_phase(nx=16, ny=16, seed=0):
    rng = np.random.default_rng(seed)
    hx = 1.0 / nx
    Dxvc, Dxcv, Ixc, Ixv = periodic_ops(nx)
    O, Iyc, Iyv = wall_ops(ny)
    Dyvc, Dycv, Hc, Hv = O["D"], O["G"], O["Hc"], O["Hv"]     # Dyvc: (ny, ny+1); Dycv: (ny+1, ny)
    ax = lambda Mx, f: Mx @ f                                  # noqa: E731  (acts on the x index, axis 0)
    ay = lambda My, f: f @ My.T                                # noqa: E731  (acts on the y index, axis 1)

    def N(u, v):
        """u: (nx, ny) at (x_v, y_c); v: (nx, ny+1) at (x_c, y_v), wall rows 0."""
        uc = ax(Ixc, u)
        Nu = 0.5 * (ax(Dxcv, uc * uc) + ax(Ixv, uc * ax(Dxvc, u)))
        F = ax(Ixv, v)                                         # (x_v, y_v)
        Nu += 0.5 * (ay(Dyvc, F * ay(Iyv, u)) + ay(Iyc, F * ay(Dycv, u)))
        vc = ay(Iyc, v)                                        # (x_c, y_c)
        Nv = 0.5 * (ay(Dycv, vc * vc) + ay(Iyv, vc * ay(Dyvc, v)))
        Fx = ay(Iyv, u)                                        # (x_v, y_v)
        Nv += 0.5 * (ax(Dxvc, Fx * ax(Ixv, v)) + ax(Ixc, Fx * ax(Dxcv, v)))
        Nv[:, 0] = Nv[:, -1] = 0.0
        return Nu, Nv
    Mu, Mv = hx * Hc[None, :] * np.ones((nx, 1)), hx * Hv[None, :] * np.ones((nx, 1))
    nrm = lambda u, v: np.sqrt((Mu * u * u).sum() + (Mv * v * v).sum())      # noqa: E731
    u, v = rng.standard_normal((nx, ny)), rng.standard_normal((nx, ny + 1))
    v[:, 0] = v[:, -1] = 0.0
    Nu, Nv = N(u, v)
    s1 = abs((Mu * u * Nu).sum() + (Mv * v * Nv).sum()) / (nrm(u, v) ** 3 / hx)
    expect("(S1)", s1 <= 1e-12, "|u^T M N(u)| の相対の大きさ %.1e" % s1)
    # dense divergence / gradient for the projection (unknowns: u (nx*ny), v interior (nx*(ny-1)))
    Iy, Ix = np.eye(ny), np.eye(nx)
    Du = np.kron(Dxvc, Iy)
    Dv = np.kron(Ix, Dyvc[:, 1:ny])
    D = np.hstack([Du, Dv])
    M = np.concatenate([Mu.ravel(), Mv[:, 1:ny].ravel()])
    Hp = (hx * Hc[None, :] * np.ones((nx, 1))).ravel()
    G = -(D.T * Hp) / M[:, None]
    w = np.concatenate([u.ravel(), v[:, 1:ny].ravel()])
    p = np.linalg.lstsq(D @ G, D @ w, rcond=None)[0]
    w = w - G @ p
    u, v = w[:nx * ny].reshape(nx, ny), np.zeros((nx, ny + 1))
    v[:, 1:ny] = w[nx * ny:].reshape(nx, ny - 1)
    div = float(np.abs(D @ w).max())
    Nu, Nv = N(u, v)
    s2 = abs((Mu * Nu).sum()) / (nrm(u, v) ** 2 / hx)
    e2 = abs((Mu * u * Nu).sum() + (Mv * v * Nv).sum()) / (nrm(u, v) ** 3 / hx)
    expect("(S2)", s2 <= 1e-11 and div <= 1e-10, "発散の最大 %.1e、x の運動量の和 %.1e（エネルギーの寄与 %.1e）" % (div, s2, e2))
    q = rng.standard_normal(nx * ny)
    work = abs(float((M * w) @ (G @ q))) / (np.sqrt(float(M @ w ** 2)) * np.sqrt(float(M @ (G @ q) ** 2)))
    # viscosity (no-slip walls in y): L_u = Dxcv Dxvc (x) + Lu^y, L_v = Dxvc Dxcv (x) + Lv^y; dissipation identities
    Lu_y, Lv_y = O["Lu"], O["Lv"]
    lap_u = ax(Dxcv @ Dxvc, u) + ay(Lu_y, u)
    lap_v = np.zeros_like(v)
    lap_v[:, 1:ny] = ax(Dxvc @ Dxcv, v[:, 1:ny]) + ay(Lv_y, v[:, 1:ny])
    val = float((Mu * u * lap_u).sum() + (Mv * v * lap_v).sum())
    tau = ay(Dycv, u)                                          # the stress of u at all y-vertices (walls: the adjoint rows)
    dis = float((hx * Hc[None, :] * ax(Dxvc, u) ** 2).sum() + (hx * Hv[None, :] * tau ** 2).sum()
                + (hx * Hv[None, 1:ny] * ax(Dxcv, v[:, 1:ny]) ** 2).sum() + (hx * Hc[None, :] * ay(Dyvc, v) ** 2).sum())
    expect("(S3)", work <= 1e-11 and abs(val + dis) <= 1e-10 * dis and val < 0,
           "圧力の仕事（相対）%.1e。粘性：u^T M L u = %.6e、−散逸 = %.6e（相対の差 %.1e）" % (work, val, -dis, abs(val + dis) / dis))


def two_phase(n=64, seed=1):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(n)
    m = np.exp(rng.uniform(0, np.log(1e3), n))
    Mf = np.exp(rng.uniform(0, np.log(1e3), n)) * rng.choice([-1.0, 1.0], n)     # flux through face f (between i = f and f + 1)
    uL, uR = u, np.roll(u, -1)
    forms = {"提供側": np.where(Mf > 0, uL, uR), "算術平均": 0.5 * (uL + uR)}
    a_, b_ = uR - uL, uL - np.roll(u, 1)                       # for Mf > 0: N3 limit c = uL + a/3 + b/6
    aR, bR = uL - uR, uR - np.roll(u, -2)
    forms["N3（C → 0）"] = np.where(Mf > 0, uL + a_ / 3 + b_ / 6, uR + aR / 3 + bR / 6)
    worst = 0.0
    prod = {}
    for name, c in forms.items():
        dmu = -(Mf * c - np.roll(Mf * c, 1))                   # d(m u)/dt
        dm = -(Mf - np.roll(Mf, 1))
        direct = float((u * dmu - 0.5 * u * u * dm).sum())
        face = Mf * (uR - uL) * (c - 0.5 * (uL + uR))
        worst = max(worst, abs(direct - face.sum()) / float((np.abs(Mf) * np.abs(uR - uL)).sum() * np.abs(u).max()))   # 直し：最初の版は Σ|面ごとの値| で割り、算術平均（全て 0）で 0 割りになった
        prod[name] = face
    expect("(T1)", worst <= 1e-12, "面ごとの式と直の値の相対の差 %.1e" % worst)
    Mu_ = np.full(n, 2.0)                                      # uniform positive flux: N3 is dissipative in the sum
    cu = uL + a_ / 3 + b_ / 6
    uni = float((Mu_ * (uR - uL) * (cu - 0.5 * (uL + uR))).sum())
    t2 = prod["提供側"].max() <= 1e-14 and np.abs(prod["算術平均"]).max() <= 1e-12 and prod["N3（C → 0）"].max() > 0 > prod["N3（C → 0）"].min() and uni <= 0
    expect("(T2)", t2, "提供側の最大 %.1e、算術平均の最大 %.1e、N3 の面ごとの最大・最小 %.2e・%.2e、一様な 𝓜 での N3 の和 %.3e" % (
        prod["提供側"].max(), np.abs(prod["算術平均"]).max(), prod["N3（C → 0）"].max(), prod["N3（C → 0）"].min(), uni))
    out = rng.uniform(0.0, 1.0, n) * m                          # swept mass leaving i to the right, <= m
    m1 = m - out + np.roll(out, 1)
    u1 = ((m - out) * u + np.roll(out * u, 1)) / m1
    expect("(T3)", (m1 * u1 * u1).sum() <= (m * u * u).sum() * (1 + 1e-14), "Σ m' u'² ÷ Σ m u² = %.6f" % ((m1 * u1 * u1).sum() / (m * u * u).sum()))
    # T4: the mass-flux skew form, periodic, H = h
    h = 1.0 / n
    E = np.roll(np.eye(n), 1, axis=1)
    worst4 = wm = 0.0
    for name, (Dvc, Ic) in {"2 点": ((E - np.eye(n)) / h, 0.5 * (E + np.eye(n))),
                            "高次": (((E - np.eye(n)) * 9 / 8 - (E @ E - np.linalg.inv(E)) / 24) / h,
                                   sum(c * np.linalg.matrix_power(E, k) for c, k in zip(IP.INNER, (-2, -1, 0, 1, 2, 3))))}.items():
        Dcv, Iv = -Dvc.T, Ic.T
        phi = rng.standard_normal(n)
        Fm = np.exp(rng.uniform(0, np.log(1e3), n)) * rng.choice([-1.0, 1.0], n)     # mass flux at the centres
        Nsk = 0.5 * (Dcv @ (Fm * (Ic @ phi)) + Iv @ (Fm * (Dvc @ phi)))
        worst4 = max(worst4, abs(float(phi @ Nsk)) / (np.abs(phi).max() ** 2 * np.abs(Fm).max() / h))
        Mt = rng.standard_normal(n)                              # any mass change rate (per unit H)
        # momentum: d(M phi)/dt = M phi_t + M_t phi = -N + 1/2 M_t phi  (H = h dropped on both sides)
        direct = float((-Nsk + 0.5 * Mt * phi).sum())
        formula = 0.5 * float((phi * (Dcv @ Fm + Mt)).sum())
        wm = max(wm, abs(direct - formula) / (np.abs(phi).max() * np.abs(Fm).max() / h))
    expect("(T4)", worst4 <= 1e-12 and wm <= 1e-12, "φ^T H N の相対の大きさ %.1e、運動量の式との差 %.1e" % (worst4, wm))


if __name__ == "__main__":
    single_phase()
    two_phase()
    print("全て当たり" if OK[0] else "外れあり")
