"""design/319 の 15 節（V-1b：壁で 2 階の法線の微分が 0 でない製造解）の、予測の数値の根拠。ソルバーは動かさない：
壁のある箱の非定常の Stokes の問題（移流なし）を、固定 MAC（T = I、一様密度、5 点のラプラシアン、壁の接線は鏡像、
厳密な拘束）の離散で解く小さい線形の模型（`319_mac_v1_model.py` と同じ離散。N ≤ 64）。

製造解   psi = S(x) S(y) A(t),  S(s) = sin^p(pi s),  A = 1 + 0.5 sin(3 t),  圧力 0,  f = u_t − nu lap u
  p = 2：E-6（いまの解）。壁に平行な成分は壁について奇関数（鏡像は厳密）、法線の成分は偶関数。
  p = 3：E-7（この節の案）。壁に平行な成分は壁について**偶関数**（壁の上で d²u_t/dn² = 6 pi³ S(x) A ≠ 0：鏡像の打ち切りを励起）、
         法線の成分は**奇関数**（セル中心の方式の、法線の鏡像は厳密）。E-6 の逆の組み合わせ。
表し方   外力：面の中心の点の値（pt。V-1 の入れ方）か、面の上の平均（avg。Gauss 4 点）。
         基準：面の中心の点の値（pt）か、面の平均（avg。psi の差：離散の発散が厳密に 0）。初期値は、面の平均。

見込み（実行の前に書く。この模型の結果を、15 節の予測の数値にする）
  (m1) E-7 の厳密解（点の値）を離散のラプラシアンに代入した、壁に接する行の打ち切り誤差：−(1/4) d²u_t/dn² = −(3/2) pi³ S(x) A
       （最大 46.5 A。格子に依らない）。E-6 では 0（h² で小さくなる）。
  (m2) E-7 の壁の帯（壁から 2 セル以内）の最大の誤差：(h²/8)|d²u_t/dn²| = 23.3 A h² の 0.6〜1.2 倍（外力・基準とも pt）。
       格子の比（16→32、32→64）は 3.5〜4.5。E-6 の同じ量の格子の比は 6〜9（帯が縮む：V-1 の D4）。
  (m3) E-7 の内部（壁から 0.125 以上）の最大の格子の比：3.5〜4.5。E-6 の内部の比は**見込みを置かない**（試作の本番は 2.8〜3.8。
       この線形の模型で 4 を下回るかどうかを記録する：下回れば、移流でなく、粘性・外力・壁の側）。
  (m4) 表し方（外力 2 通り × 基準 2 通り）で、E-7 の壁の帯の格子の比は 0.3 を超えて変わらない。内部の最大は 5 割まで変わりうる。
  (m5) 時間：E-7 の場の差の比 r は、帯でも内部でも 3.9〜4.4。帯の q は 1.2〜2.5、内部は 0.9〜1.1（E-6 の模型と同じ）。
  前提：空間の誤差を読む本は、Δt を半分にした本との差が、誤差の 1 % 以下（満たさない組は、読まない）。

実行：python design/checks/319_v1b_model.py        （numpy・scipy・sympy。数分）

(m6)（(m1)〜(m5) の結果を見た後に足した。理由：(m5) で、E-7 の壁の帯の r が、粗い Δt〔T/16〜T/64。壁の行の硬さ 3νΔt/h² が 5〜70〕で
     4 から外れた〔ν = 0.18：N = 16・32・64 で 4.2・5.4・10.0。ν = 0.05：3.9・3.8・3.8〕。(m5) の見込み「3.9〜4.4」は外れ。
     本番の Δt の一覧〔1/1024〜1/16384。N = 64・128。壁の行の硬さ 0.03〜8.6〕での値を、読みを固定する前に知る必要がある）
  計算：E-6・E-7、ν = 0.05・0.18、N = 32・64・128、T = 0.5、Δt = 1/1024・1/2048・1/4096・1/8192・1/16384（N = 32・64 は、粗い側
        1/32〜1/512 も）。場の差の比 r（帯・内部。最大と二乗平均）。陽性の対照（後退 Euler）は E-7・N = 64。
  見込み（実行の前）：内部の r は全て 3.9〜4.1。E-7 の帯の r は、壁の行の硬さ 3νΔt/h² が 1 以下の組で 3.7〜4.3、1 を超える組では
        4 から外れうる（(m5) からは、向きも大きさも決められない：**見込みを置けない**）。E-6 の帯は全て 3.9〜4.1。後退 Euler は 1.9〜2.1。
  実行：python design/checks/319_v1b_model.py --planned   （並列 8。N = 128 を含み、数十分）
"""

import importlib.util
import pathlib

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

_spec = importlib.util.spec_from_file_location("mac_viscous", pathlib.Path(__file__).with_name("319_mac_viscous.py"))
_vs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vs)

GAMMA = 1.0 - 1.0 / np.sqrt(2.0)
PI = np.pi
OMEGA = 3.0


def amp(t):
    return 1.0 + 0.5 * np.sin(OMEGA * t), 0.5 * OMEGA * np.cos(OMEGA * t)


def shape(p):
    """S = sin^p(pi s) and its first three derivatives, as functions."""
    import sympy as sy
    s = sy.symbols("s")
    S = sy.sin(sy.pi * s) ** p
    return [sy.lambdify(s, sy.diff(S, s, k), "numpy") for k in range(4)]


def sparse_ops(g):
    """The same 5-point Laplacian and divergence as Grid.laplacian / Grid.div, assembled sparse (for N = 128)."""
    n, h = g.n, g.h
    r, c, v = [], [], []
    for comp, table, look in ((0, g.iu, g.u), (1, g.iv, g.v)):
        for (i, j), k in table.items():
            diag = 0.0
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                diag -= 1 / h**2
                tang = (j + dj) if comp == 0 else (i + di)
                if not 0 <= tang < n:
                    diag -= 1 / h**2                             # ghost = -u
                    continue
                idx = look(i + di, j + dj)
                if idx is not None:
                    r.append(k), c.append(idx), v.append(1 / h**2)
            r.append(k), c.append(k), v.append(diag)
    L = sp.csr_matrix((v, (r, c)), shape=(g.nf, g.nf))
    r, c, v = [], [], []
    for i in range(n):
        for j in range(n):
            for idx, co in ((g.u(i + 1, j), 1 / h), (g.u(i, j), -1 / h), (g.v(i, j + 1), 1 / h), (g.v(i, j), -1 / h)):
                if idx is not None:
                    r.append(i * n + j), c.append(idx), v.append(co)
    return L, sp.csr_matrix((v, (r, c)), shape=(n * n, g.nf))


class Flow:
    def __init__(self, n, p):
        self.g = g = _vs.Grid(n, False)
        self.L, self.D = sparse_ops(g)
        self.n, self.h, self.S = n, g.h, shape(p)
        h = g.h
        self.nu_ = len(g.iu)
        pos = np.zeros((g.nf, 2))
        for (i, j), k in g.iu.items():
            pos[k] = (i * h, (j + 0.5) * h)
        for (i, j), k in g.iv.items():
            pos[k] = ((i + 0.5) * h, j * h)
        self.x, self.y = pos[:, 0], pos[:, 1]
        self.dist = np.minimum(np.minimum(self.x, 1 - self.x), np.minimum(self.y, 1 - self.y))
        gq, wq = np.polynomial.legendre.leggauss(4)
        self.gq, self.wq = 0.5 * gq * h, 0.5 * wq

    def _split(self, fu, fv):
        """fu(x, y), fv(x, y) evaluated at the u faces and the v faces."""
        out = np.zeros(self.g.nf)
        nu_ = self.nu_
        out[:nu_] = fu(self.x[:nu_], self.y[:nu_])
        out[nu_:] = fv(self.x[nu_:], self.y[nu_:])
        return out

    def _avg(self, fu, fv):
        """Face averages: u faces are averaged along y, v faces along x."""
        out = np.zeros(self.g.nf)
        nu_ = self.nu_
        for a, w in zip(self.gq, self.wq):
            out[:nu_] += w * fu(self.x[:nu_], self.y[:nu_] + a)
            out[nu_:] += w * fv(self.x[nu_:] + a, self.y[nu_:])
        return out

    def vel(self, t, kind):
        S0, S1 = self.S[0], self.S[1]
        A, _ = amp(t)
        fu = lambda x, y: S0(x) * S1(y) * A                    # noqa: E731
        fv = lambda x, y: -S1(x) * S0(y) * A                   # noqa: E731
        return self._split(fu, fv) if kind == "pt" else self._avg(fu, fv)

    def force(self, t, nu, kind):
        S0, S1, S2, S3 = self.S
        A, dA = amp(t)
        fu = lambda x, y: S0(x) * S1(y) * dA - nu * A * (S2(x) * S1(y) + S0(x) * S3(y))            # noqa: E731
        fv = lambda x, y: -S1(x) * S0(y) * dA + nu * A * (S3(x) * S0(y) + S1(x) * S2(y))           # noqa: E731
        return self._split(fu, fv) if kind == "pt" else self._avg(fu, fv)

    def lap_exact(self, t):
        S0, S1, S2, S3 = self.S
        A, _ = amp(t)
        return self._split(lambda x, y: A * (S2(x) * S1(y) + S0(x) * S3(y)), lambda x, y: -A * (S3(x) * S0(y) + S1(x) * S2(y)))


class Stepper:
    """Coupled SDIRK2 stages (viscosity and the constraint together), by a sparse LU of the saddle system."""

    def __init__(self, flow, nu, dt, euler=False):
        g, h = flow.g, flow.h
        nf, nc = g.nf, flow.n ** 2
        self.flow, self.nu, self.dt, self.euler = flow, nu, dt, euler
        self.tau = tau = dt if euler else GAMMA * dt
        K = -flow.L * nu
        D = flow.D
        pin = sp.csr_matrix(([1.0], ([0], [0])), shape=(nc, 1))
        big = sp.bmat([[sp.identity(nf) / tau + K, D.T, None], [D, None, pin], [None, pin.T, None]], format="csc")
        self.lu = spl.splu(big)
        self.nf, self.nc = nf, nc

    def stage(self, base, t, fkind):
        rhs = np.zeros(self.nf + self.nc + 1)
        rhs[:self.nf] = base / self.tau + self.flow.force(t, self.nu, fkind)
        return self.lu.solve(rhs)[:self.nf]

    def run(self, T, fkind):
        steps = int(round(T / self.dt))
        q = self.flow.vel(0.0, "avg")
        for s in range(steps):
            t = s * self.dt
            if self.euler:
                q = self.stage(q, t + self.dt, fkind)
            else:
                U1 = self.stage(q, t + self.tau, fkind)
                q = self.stage(q + (1.0 - GAMMA) * self.dt * (U1 - q) / self.tau, t + self.dt, fkind)
        return q


def truncation(n, p, t=0.5):
    """The exact point values in the discrete Laplacian, minus the exact Laplacian: the rows touching a wall, and the rest."""
    f = Flow(n, p)
    e = f.L @ f.vel(t, "pt") - f.lap_exact(t)
    wall = f.dist < 0.75 * f.h
    return np.abs(e[wall]).max(), np.abs(e[~wall]).max()


def spatial(n, p, nu, T=0.5, steps=256):
    """Errors at time T for the 2 x 2 representations; the time-step check (the difference to the run with dt / 2)."""
    f = Flow(n, p)
    band, inner = f.dist <= 2.0 * f.h + 1e-12, f.dist >= 0.125 - 1e-12
    out = {}
    for fk in ("pt", "avg"):
        q1 = Stepper(f, nu, T / steps).run(T, fk)
        q2 = Stepper(f, nu, T / (2 * steps)).run(T, fk)
        for rk in ("pt", "avg"):
            e = q2 - f.vel(T, rk)
            out[(fk, rk)] = (np.abs(e[band]).max(), np.abs(e[inner]).max(), np.sqrt((e[inner] ** 2).mean()),
                             np.abs(q1 - q2).max() / np.abs(e).max())
    return out


def temporal(p, nu, T=0.5, euler=False):
    vals = {}
    for n in (16, 32, 64):
        f = Flow(n, p)
        band, inner = f.dist <= 2.0 * f.h + 1e-12, f.dist >= 0.125 - 1e-12
        qs = [Stepper(f, nu, T / s, euler).run(T, "pt") for s in (16, 32, 64)]
        for k in range(2):
            d = qs[k] - qs[k + 1]
            for mask, name in ((band, "帯"), (inner, "内部")):
                vals[(n, k, name)] = (np.sqrt((d[mask] ** 2).mean()), np.abs(d[mask]).max())
    for name in ("帯", "内部"):
        r = ["%.2f / %.2f" % tuple(vals[(n, 0, name)][i] / vals[(n, 1, name)][i] for i in (0, 1)) for n in (16, 32, 64)]
        q = ["%.2f / %.2f" % tuple(vals[(n, 0, name)][i] / vals[(2 * n, 0, name)][i] for i in (0, 1)) for n in (16, 32)]
        print("   p = %d ν = %-5g %-3s r（N = 16・32・64。二乗平均 / 最大）%s   q（16→32・32→64）%s" % (p, nu, name, "  ".join(r), "  ".join(q)), flush=True)


def planned_one(args):
    p, nu, n, euler = args
    T = 0.5
    f = Flow(n, p)
    band, inner = f.dist <= 2.0 * f.h + 1e-12, f.dist >= 0.125 - 1e-12
    steps = ([16, 32, 64, 128, 256] if n <= 64 else []) + [512, 1024, 2048, 4096, 8192]
    qs = [Stepper(f, nu, T / s, euler).run(T, "pt") for s in steps]
    d = [qs[k] - qs[k + 1] for k in range(len(steps) - 1)]
    out = []
    for mask in (band, inner):
        mx = [np.abs(x[mask]).max() for x in d]
        rms = [np.sqrt((x[mask] ** 2).mean()) for x in d]
        out.append((mx, rms))
    return args, steps, out


def planned():
    import multiprocessing as mp
    jobs = [(p, nu, n, False) for n in (128, 64, 32) for p in (3, 2) for nu in (0.05, 0.18)] + [(3, nu, 64, True) for nu in (0.05, 0.18)]
    print("(m6) 場の差の比 r（T = 0.5。Δt = T/steps。差 d_k = q(steps_k) − q(steps_{k+1})、r_k = |d_k|/|d_{k+1}|）。壁の行の硬さ = 3νΔt/h²")
    with mp.Pool(8) as pool:
        for (p, nu, n, euler), steps, out in pool.imap(planned_one, jobs):
            for (mx, rms), name in zip(out, ("帯", "内部")):
                print("   p = %d ν = %-5g N = %-3d %s %-3s 最大の差 %s ｜ r（最大）%s ｜ r（二乗平均）%s"
                      % (p, nu, n, "後退Euler" if euler else "SDIRK2", name, " ".join("%.2e" % x for x in mx),
                         " ".join("%.2f" % (mx[k] / mx[k + 1]) for k in range(len(mx) - 1)),
                         " ".join("%.2f" % (rms[k] / rms[k + 1]) for k in range(len(rms) - 1))), flush=True)
            print("      steps %s、硬さ（最初と最後の Δt）%.2f〜%.2f" % (steps, 3 * nu * 0.5 / steps[0] * n * n, 3 * nu * 0.5 / steps[-1] * n * n), flush=True)
    print("ok")


if __name__ == "__main__":
    import sys
    if "--planned" in sys.argv:
        planned()
        sys.exit(0)
    A05 = amp(0.5)[0]
    print("(m1) 厳密解（点の値）を離散のラプラシアンに代入した打ち切り誤差の最大（t = 0.5、A = %.4f）：壁に接する行 / ほか" % A05)
    for p in (2, 3):
        print("   p = %d  " % p + "   ".join("N = %d：%.3f / %.4f" % ((n,) + truncation(n, p)) for n in (16, 32, 64)) + ("   式 (3/2)π³A = %.3f" % (1.5 * PI ** 3 * A05) if p == 3 else ""), flush=True)
    print("(m2)〜(m4) 時刻 0.5 の誤差（外力 / 基準 の表し方ごと）。帯の最大（÷ h²A）、内部の最大、内部の二乗平均、時間幅の確かめ（Δt と Δt/2 の差 ÷ 誤差）")
    for p in (2, 3):
        for nu in (0.05, 0.18):
            res = {n: spatial(n, p, nu) for n in (16, 32, 64)}
            for key in (("pt", "pt"), ("pt", "avg"), ("avg", "pt"), ("avg", "avg")):
                v = [res[n][key] for n in (16, 32, 64)]
                print("   p = %d ν = %-5g 外力 %-3s 基準 %-3s 帯 %s（÷h²A %s）比 %s ｜ 内部の最大 %s 比 %s ｜ 二乗平均の比 %s ｜ 時間 %s"
                      % (p, nu, key[0], key[1], " ".join("%.2e" % x[0] for x in v),
                         " ".join("%.1f" % (x[0] * n * n / A05) for x, n in zip(v, (16, 32, 64))),
                         " ".join("%.2f" % (v[i][0] / v[i + 1][0]) for i in range(2)),
                         " ".join("%.2e" % x[1] for x in v), " ".join("%.2f" % (v[i][1] / v[i + 1][1]) for i in range(2)),
                         " ".join("%.2f" % (v[i][2] / v[i + 1][2]) for i in range(2)),
                         " ".join("%.1e" % x[3] for x in v)), flush=True)
    print("(m5) 時間：場の差の比 r と q（Δt = T/16・T/32・T/64、外力 pt）。連成の SDIRK2")
    for p in (2, 3):
        for nu in (0.05, 0.18):
            temporal(p, nu)
    print("     陽性の対照（連成の後退 Euler）：p = 3")
    for nu in (0.05, 0.18):
        temporal(3, nu, euler=True)
    print("ok")
