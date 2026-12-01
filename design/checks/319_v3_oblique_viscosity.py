"""design/319 17.2 節：斜めの界面での粘性（応力の形）の、節点・セルの粘度の作り方の比べ。定常の Stokes、周期、小さい疎行列だけ
（ソルバーは動かさない）。#319 の A の問い (2)（節点の粘度の「線分の上の真の割合」を、斜めの界面でどう作るか）への答えの材料。

配置（`319_mac_viscous.py` と同じ。周期、格子幅 h = 1/N）
  u[i, j]：x の面 (i h, (j + 1/2) h)。v[i, j]：y の面 ((i + 1/2) h, j h)。伸びのひずみはセル、ずりのひずみ γ は節点 (i h, j h)
  K = E^T W E（W：セルは 2 μ_c h²、節点は μ_n h²）。解く式：K u + h² G p = h² f、D u = 0（平均 0 の拘束つき）

製造解（界面に平行なずり流れ。圧力 0）
  z = n·x − δ h（n は整数のベクトル。δ は界面の、格子に対するずらし）。相 1：z mod 1 ∈ [1/4, 3/4)。μ₁ = 1、μ₂ = 1/55
  応力 τ(z) = μ dU/dz = sin(2π z)（界面 z = 1/4・3/4 で ±1：速度の勾配が跳ぶ）。u = t U(z)、t = (n_y, −n_x)/|n|
  外力 f = −τ'(z) |n|² t（滑らか）。厳密な面の平均は、流れ関数 ψ = Ψ(z)/|n|（Ψ' = U）の節点の値の差から（離散の発散が 0）

粘度の作り方（界面は平面なので、割合は幾何から厳密に出す）
  セル   "arith"：セルの面積の割合 f の算術平均（V-2 の主の形）
         "hseg" ：診断だけ（案ではない）。e_xx には、セルの中心を通る横の線分の割合での調和、e_yy には縦の線分での調和
  節点   "N"：節点を中心とする幅 h の制御体積の、面積の割合での調和
         "A"：縦の線分（2 つの u の点の間）と横の線分（2 つの v の点の間）の割合の平均での調和（#319 の A の案）
         "V"：縦の線分だけ（V-2 のコードの字義どおり）

誤差：離散の解 − 厳密な値（基準は 2 通り：面の中心の点の値、面の平均）。max|U| で割る。δ = 0・0.3・0.5 の最大。
  領域：全体、界面の帯（面の中心が界面から 1.5 h 以内）、内部（界面から 1/16 以上）。傾きは、隣り合う格子の比の log₂

期待（**実行の前に、このコミットに固定して push する**。D の式からの読み：#319 の D のコメント）
  (E0) 道具：粘度が一様（μ₂ = 1）、n = (1, 2)：全体の L2（点の値）の傾きが、32 → 64・64 → 128 とも 1.8〜2.2。3 つの節点の形は同じ値
  (E1) n = (0, 1)（格子にそろう）、"arith" + "N"：全体の L2（点の値）の傾き（64 → 128）が 1.8 以上。帯の最大（面の平均）の傾きは 0.8〜1.2
  (E2) n = (0, 1)、"arith" + "A"：全体の L2（点の値）の傾き（64 → 128）が 0.8〜1.3 で、N = 128 の誤差が "N" の 5 倍以上
       （外れ〔傾き 1.8 以上〕なら、A の案は 0° でも V-2 と同じ精度：D の読みが誤り）
  (E3) n = (0, 1)："V" は "N" と同じ値（相対 1e-10）
  (E4) n = (1, 1)・(1, 2)、"arith" + "N"・"A"・"V"：内部の L2（点の値）の傾き（64 → 128）が、6 つの全てで 0.8〜1.3
       （D の読み：斜めでは、格子の向きの伸びのひずみが界面で跳ぶので、セルの算術平均が、切られたセルの応力を O(1) 誤る。
         外れ〔"N" で 1.5 以上〕なら、D の読みが誤りで、17.4 節の Y5 の予測〔内部の L2 の傾き 1.5〜2.1〕の根拠は、そのまま）
  (E5) 診断：n = (1, 1)、"hseg" + "N"：内部の L2（点の値）の傾き（64 → 128）が 1.7 以上（(E4) の原因が、セルの粘度の作り方であることの確かめ）

結果（期待のコミット 420116e の後に流した）：(E0)〜(E5) は全て当たり。全体の L2（点の値）：(0, 1)・"N" 6.7e-3 → 1.0e-4（傾き 2.00）、
  "A" 1.7e-2 → 2.0e-3（1.01、N = 128 で "N" の 19.3 倍）。(1, 1)：2.2e-2（N = 128。傾き 0.99。3 つの形は同じ値）。(1, 2)：2.7e-2（0.98）。
  (1, 1) の診断（"hseg"）：1.0e-4（2.00）。読みは design/319 の 17.2a 節。

実行：python design/checks/319_v3_oblique_viscosity.py [--workers 3]   （numpy + scipy）
  **必要な資源（品質保証の軽微、PR #409）**：鞍点の形を疎な直接解法で解くので、N = 128 の 1 本が、約 300 秒・約 5 GB（n = (1, 2)）。
  並列の数 × 5 GB のメモリーが要る（既定は 3。8 では、64 GB の計算機で、ほかの仕事があると子のプロセスが落ちた：監修・品質保証の両方）。
  同じ拘束つきの問題を、流れ関数の形で解く台本（`319_v3_laminate_viscosity.py`：1 本 1 秒・0.1 GB）が、続きの確かめにある。
"""

from __future__ import annotations

import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

PI = math.pi
MU1 = 1.0


class Layer:
    def __init__(self, nvec, N, delta, mu2):
        self.nx, self.ny = nvec
        self.N, self.h = N, 1.0 / N
        self.z0 = delta * self.h
        self.mu1, self.mu2 = MU1, mu2
        self.nn = math.hypot(self.nx, self.ny)
        self.c = (1.0 / mu2 - 1.0 / MU1) / (2.0 * PI * PI)
        self.tx, self.ty = self.ny / self.nn, -self.nx / self.nn

    def z(self, x, y):
        return self.nx * x + self.ny * y - self.z0

    def U(self, z):
        zf = z - np.floor(z)
        mu = np.where((zf >= 0.25) & (zf < 0.75), self.mu1, self.mu2)
        return -np.cos(2 * PI * z) / (2 * PI * mu) + self.c

    def Psi(self, z):
        zf = z - np.floor(z)
        one = (zf >= 0.25) & (zf < 0.75)
        mu = np.where(one, self.mu1, self.mu2)
        shift = np.where(one, -0.5 * self.c, np.where(zf >= 0.75, -self.c, 0.0))
        return -np.sin(2 * PI * zf) / (4 * PI * PI * mu) + self.c * zf + shift

    def gate(self, zc):
        """For points with z = zc: (z of the nearest interface, sign s) with phase 1 where s (z - z_I) > 0."""
        zf = zc - np.floor(zc)
        cand = np.array([-0.25, 0.25, 0.75, 1.25])
        k = np.abs(zf[..., None] - cand).argmin(-1)
        zi = cand[k]
        s = np.where((k == 1) | (k == 3), 1.0, -1.0)               # 0.25 (mod 1): phase 1 above; 0.75: phase 1 below
        return zc - zf + zi, s

    def segment(self, x0, y0, x1, y1):
        """The fraction of the segment in phase 1 (arrays of end points)."""
        zi, s = self.gate(self.z(0.5 * (x0 + x1), 0.5 * (y0 + y1)))
        g0, g1 = s * (self.z(x0, y0) - zi), s * (self.z(x1, y1) - zi)
        den = np.abs(g0) + np.abs(g1)
        mixed = (g0 > 0) != (g1 > 0)
        part = np.where(g0 > 0, np.abs(g0), np.abs(g1)) / np.where(den > 0, den, 1.0)
        return np.where(mixed, part, np.where((g0 > 0) & (g1 > 0), 1.0, np.where((g0 <= 0) & (g1 <= 0) & (den > 0), 0.0, 0.5)))

    def box(self, xc, yc):
        """The area fraction of phase 1 in the h x h boxes centred at (xc, yc)."""
        h = self.h
        zi, s = self.gate(self.z(xc, yc))
        out = np.empty(xc.shape)
        a, b = s * self.nx, s * self.ny                              # phase 1 where a x + b y > cc
        cc = s * (zi + self.z0)
        it = np.nditer(xc, flags=["multi_index"])
        for _ in it:
            m = it.multi_index
            x0, y0 = xc[m] - h / 2, yc[m] - h / 2
            pts = [(x0, y0), (x0 + h, y0), (x0 + h, y0 + h), (x0, y0 + h)]
            g = [a[m] * px + b[m] * py - cc[m] for px, py in pts]
            if min(g) >= 0:
                out[m] = 1.0
            elif max(g) <= 0:
                out[m] = 0.0
            else:
                poly = []
                for q in range(4):
                    p, r, gp, gr = pts[q], pts[(q + 1) % 4], g[q], g[(q + 1) % 4]
                    if gp > 0:
                        poly.append(p)
                    if (gp > 0) != (gr > 0):
                        w = gp / (gp - gr)
                        poly.append((p[0] + w * (r[0] - p[0]), p[1] + w * (r[1] - p[1])))
                ar = 0.0
                for q in range(len(poly)):
                    ar += poly[q][0] * poly[(q + 1) % len(poly)][1] - poly[(q + 1) % len(poly)][0] * poly[q][1]
                out[m] = abs(ar) / (2 * h * h)
        return out


def harmonic(th, mu1, mu2):
    return 1.0 / (th / mu1 + (1.0 - th) / mu2)


def solve(nvec, N, delta, mu2, cell, node):
    L = Layer(nvec, N, delta, mu2)
    h = L.h
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    xn, yn = I * h, J * h                                            # nodes
    xc, yc = (I + 0.5) * h, (J + 0.5) * h                            # cell centres
    # viscosities
    if cell == "arith":
        f = L.box(xc, yc)
        mxx = myy = f * L.mu1 + (1 - f) * L.mu2
    else:
        mxx = harmonic(L.segment(xc - h / 2, yc, xc + h / 2, yc), L.mu1, L.mu2)
        myy = harmonic(L.segment(xc, yc - h / 2, xc, yc + h / 2), L.mu1, L.mu2)
    tv = L.segment(xn, yn - h / 2, xn, yn + h / 2)
    if node == "N":
        th = L.box(xn, yn)
    elif node == "A":
        th = 0.5 * (tv + L.segment(xn - h / 2, yn, xn + h / 2, yn))
    else:
        th = tv
    mn = harmonic(th, L.mu1, L.mu2)
    # operators (periodic). unknowns: u (i * N + j), v (N^2 + i * N + j)
    n2 = N * N
    idx = (I * N + J).ravel()

    def shift(di, dj):
        return (((I + di) % N) * N + (J + dj) % N).ravel()

    one = np.ones(n2)

    def mat(cols_vals):
        r = np.concatenate([np.arange(n2)] * len(cols_vals))
        c = np.concatenate([cv[0] for cv in cols_vals])
        v = np.concatenate([cv[1] for cv in cols_vals])
        return sp.csr_matrix((v, (r, c)), shape=(n2, 2 * n2))

    Exx = mat([(shift(1, 0), one / h), (idx, -one / h)])
    Eyy = mat([(n2 + shift(0, 1), one / h), (n2 + idx, -one / h)])
    Gam = mat([(idx, one / h), (shift(0, -1), -one / h), (n2 + idx, one / h), (n2 + shift(-1, 0), -one / h)])
    D = Exx + Eyy
    K = (Exx.T @ sp.diags(2 * mxx.ravel() * h * h) @ Exx + Eyy.T @ sp.diags(2 * myy.ravel() * h * h) @ Eyy
         + Gam.T @ sp.diags(mn.ravel() * h * h) @ Gam)
    # exact values
    psi = L.Psi(L.z(xn, yn)) / L.nn
    ua = (np.roll(psi, -1, 1) - psi) / h                              # face averages
    va = -(np.roll(psi, -1, 0) - psi) / h
    zu, zv = L.z(xn, yn + h / 2), L.z(xn + h / 2, yn)
    up, vp = L.tx * L.U(zu), L.ty * L.U(zv)
    amp = 2 * PI * L.nn**2
    fu, fv = -amp * np.cos(2 * PI * zu) * L.tx, -amp * np.cos(2 * PI * zv) * L.ty
    # the saddle-point system with the mean constraints (u, v, p)
    cu = sp.csr_matrix(np.concatenate([one, 0 * one])[:, None])
    cv = sp.csr_matrix(np.concatenate([0 * one, one])[:, None])
    cp = sp.csr_matrix(one[:, None])
    Z = None
    A = sp.bmat([[K, h * h * D.T, cu, cv, Z], [h * h * D, Z, Z, Z, cp], [cu.T, Z, Z, Z, Z], [cv.T, Z, Z, Z, Z],
                 [Z, cp.T, Z, Z, Z]], format="csc")
    rhs = np.concatenate([h * h * fu.ravel(), h * h * fv.ravel(), np.zeros(n2 + 3)])
    rhs[2 * n2 + n2] = ua.sum()
    rhs[2 * n2 + n2 + 1] = va.sum()
    x = spl.spsolve(A, rhs)
    u, v = x[:n2].reshape(N, N), x[n2:2 * n2].reshape(N, N)
    # the point values have a different mean from the face averages by O(h^2): compare each with its own mean removed? No:
    # the discrete solution is pinned to the mean of the face averages (the conserved momentum); both references are compared as is.
    scale = np.abs(L.U(np.linspace(0, 1, 4001))).max()
    out = {}
    dist = []
    for zz in (zu, zv):
        zf = zz - np.floor(zz)
        dist.append(np.minimum(np.abs(zf - 0.25), np.abs(zf - 0.75)) / L.nn)
    d = np.concatenate([dist[0].ravel(), dist[1].ravel()])
    for ref, (ru, rv) in (("point", (up, vp)), ("average", (ua, va))):
        e = np.concatenate([(u - ru).ravel(), (v - rv).ravel()]) / scale
        for name, sel in (("all", d >= 0), ("band", d <= 1.5 * h), ("interior", d >= 1.0 / 16)):
            out[ref + "|" + name + "|max"] = float(np.abs(e[sel]).max())
            out[ref + "|" + name + "|L2"] = float(np.sqrt((e[sel] ** 2).mean()))
    out["divergence"] = float(np.abs(D @ x[:2 * n2]).max())
    return out


DELTAS = (0.0, 0.3, 0.5)
GRIDS = (16, 32, 64, 128)


def _job(a):
    nvec, N, delta, mu2, cell, node = a
    return a, solve(nvec, N, delta, mu2, cell, node)


def table(cases, workers=3):
    jobs = [(nv, N, dl, mu2, cell, node) for nv, mu2, cell, node in cases for N in GRIDS for dl in DELTAS]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(_job, jobs))
    tab = {}
    for nv, mu2, cell, node in cases:
        row = {}
        for key in res[(nv, GRIDS[0], DELTAS[0], mu2, cell, node)]:
            row[key] = [max(res[(nv, N, dl, mu2, cell, node)][key] for dl in DELTAS) for N in GRIDS]
        tab[(nv, mu2, cell, node)] = row
    return tab


def slopes(v):
    return [math.log2(a / b) if b > 0 else float("nan") for a, b in zip(v[:-1], v[1:])]


def main(workers=3):
    mu2 = 1.0 / 55.0
    cases = [((1, 2), 1.0, "arith", nd) for nd in "NAV"]
    cases += [(nv, mu2, "arith", nd) for nv in ((0, 1), (1, 1), (1, 2)) for nd in "NAV"]
    cases += [((1, 1), mu2, "hseg", "N")]
    tab = table(cases, workers)
    keys = ("point|all|L2", "point|interior|L2", "point|band|max", "average|band|max", "average|all|L2")
    for c, row in tab.items():
        print("n = %s  μ₂ = %.4f  セル %-5s 節点 %s   発散の最大 %.1e" % (c[0], c[1], c[2], c[3], max(row["divergence"])))
        for k in keys:
            print("    %-18s %s   傾き %s" % (k, " ".join("%.3e" % x for x in row[k]), " ".join("%.2f" % s for s in slopes(row[k]))))

    def fine(c, k):
        return slopes(tab[c][k])[-1]

    ok = True

    def check(name, cond, text):
        nonlocal ok
        ok = ok and bool(cond)
        print("%s %s  %s" % (name, "当たり" if cond else "外れ", text))

    s0 = slopes(tab[((1, 2), 1.0, "arith", "N")]["point|all|L2"])
    same = max(abs(tab[((1, 2), 1.0, "arith", nd)]["point|all|L2"][-1] / tab[((1, 2), 1.0, "arith", "N")]["point|all|L2"][-1] - 1) for nd in "AV")
    check("(E0)", all(1.8 <= s <= 2.2 for s in s0[1:]) and same < 1e-8, "傾き %s、形の差 %.1e" % (" ".join("%.2f" % s for s in s0), same))
    a = (0, 1)
    e1 = fine((a, mu2, "arith", "N"), "point|all|L2")
    e1b = fine((a, mu2, "arith", "N"), "average|band|max")
    check("(E1)", e1 >= 1.8 and 0.8 <= e1b <= 1.2, "全体の L2（点）%.2f、帯の最大（平均）%.2f" % (e1, e1b))
    e2 = fine((a, mu2, "arith", "A"), "point|all|L2")
    r2 = tab[(a, mu2, "arith", "A")]["point|all|L2"][-1] / tab[(a, mu2, "arith", "N")]["point|all|L2"][-1]
    check("(E2)", 0.8 <= e2 <= 1.3 and r2 >= 5, "\"A\" の傾き %.2f、N = 128 の誤差は \"N\" の %.1f 倍" % (e2, r2))
    r3 = max(abs(x / y - 1) for x, y in zip(tab[(a, mu2, "arith", "V")]["point|all|L2"], tab[(a, mu2, "arith", "N")]["point|all|L2"]))
    check("(E3)", r3 < 1e-10, "\"V\" と \"N\" の相対の差 %.1e" % r3)
    e4 = {(nv, nd): fine((nv, mu2, "arith", nd), "point|interior|L2") for nv in ((1, 1), (1, 2)) for nd in "NAV"}
    check("(E4)", all(0.8 <= s <= 1.3 for s in e4.values()), "内部の L2（点）の傾き " + "、".join("%s %s：%.2f" % (k[0], k[1], s) for k, s in e4.items()))
    e5 = fine(((1, 1), mu2, "hseg", "N"), "point|interior|L2")
    check("(E5)", e5 >= 1.7, "診断（セルを線分の調和に）：%.2f" % e5)
    print("全て当たり" if ok else "外れあり（上の行）")


if __name__ == "__main__":
    if "--one" in sys.argv:
        print(solve((1, 2), 16, 0.3, 1.0 / 55.0, "arith", "N"))
        sys.exit(0)
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3)
