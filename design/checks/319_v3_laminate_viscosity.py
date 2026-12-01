"""design/319 18 節：斜めの界面での粘性の応力（ずりと伸長の両方）。界面にそろえた形（層の重ね合わせの有効な粘度のテンソル）と、
V-2 の主の形の比べ。定常の Stokes、周期、小さい疎行列だけ（ソルバーは動かさない）。#367 の 12（ユーザーの指示その 17 の 1）。

形（配置・記号は `319_v3_oblique_viscosity.py` と同じ。f_c：セルの面積の割合、θ_n：節点の制御体積の面積の割合。
    μ_A(θ) = θ μ₁ + (1 − θ) μ₂、μ_H(θ) = 1/(θ/μ₁ + (1 − θ)/μ₂)、c₂ = cos 2φ、s₂ = sin 2φ、界面の法線 (cos φ, sin φ)）
  "V2"    V-2 の主の形：Φ = Σ_セル 2 μ_A(f_c) h² (e_xx² + e_yy²) + Σ_節点 μ_H(θ_n) h² γ²
  "LAM"   界面にそろえた形：Φ = Σ_セル 2 μ_H(f_c) h² (e_xx² + e_yy²) + Σ_節点 μ_H(θ_n) h² γ²
                              + Σ_セル (μ_A − μ_H)(f_c) h² c₂² g_c² + Σ_節点 (μ_A − μ_H)(θ_n) h² s₂² g_n²
          g = (e_xx − e_yy) c₂ + γ s₂（= e_nn − e_tt。セルでは γ を 4 つの節点の平均、節点では e_xx − e_yy を 4 つのセルの平均）
  "LAMc"  同じ式で、補正を全てセルに置く（重み c₂²・s₂² を使わない）：+ Σ_セル (μ_A − μ_H)(f_c) h² g_c²
  どれも K = (2 次形式 Φ の行列) で、力は −K u。

製造解（どちらも、速度と、界面の応力ベクトルが連続）
  "S"  界面に平行なずり流れ（`319_v3_oblique_viscosity.py` の解。界面で速度の勾配が跳ぶ。圧力 0）
  "E"  界面に沿う伸長：ψ = cos 2πz cos 2πw（w = m·x、m = (−n_y, n_x)）。速度は滑らかで、界面の座標のずり e_nt は恒等的に 0。
       偏差応力 2μ e は界面で跳び、圧力 p = 2 μ e_nn が跳んで、応力ベクトルが連続（σ_nn = 0）。外力 f = μ(z) F(x)（F は滑らか）
  "SE" 和

期待（**実行の前に、このコミットに固定して push する**）
  (F0) 道具：粘度が一様、n = (1, 2)、"S"・"E"：全体の L2（点の値）の傾きが 32 → 64・64 → 128 とも 1.8〜2.2。"LAM" は "V2" と同じ値（相対 1e-8）
  (F1) 退化：n = (0, 1)・(1, 0)、粘度比 55、"S"・"E"：全体の L2（点の値）が、"LAM"・"LAMc" とも "V2" と相対 1e-6 で一致（全ての N）。
       "V2" の傾き（64 → 128）は、"S"・"E" とも 1.8 以上（"E" の製造解の作りの確かめを兼ねる）
  (F2) n = (1, 1)・(1, 2)・(2, 1)・(1, 3)、粘度比 55、"V2"：内部の L2（点の値）の傾き（64 → 128）が、"S"・"E" とも、8 つの全てで 0.8〜1.3
  (F3) 同じ 4 つの向き、"LAM"、"S"・"E"・"SE"：内部の L2（点の値）の傾き（64 → 128）が、12 の全てで 1.5 以上。
       かつ、N = 128 の全体の L2（点の値）が、"S"・"E" の 8 つの全てで、"V2" の 1/10 以下
  (F4) "LAMc"：予測は置かない（記録。"LAM" と並べる）
  (F5) 対称性・散逸性：N = 8、n = (1, 2)、粘度比 1e4、ずらし 0.3：3 つの形とも、K が対称（相対 1e-12）、固有値が −1e-10 × 最大 以上、
       零空間がちょうど 2 次元（並進）
  (F6) 高い粘度比：n = (1, 2)、"SE"、"LAM"、粘度比 1000・1e4：内部の L2（点の値）の傾き（64 → 128）が 1.5 以上。
       N = 128 の全体の L2（max|u| で割った値）が、粘度比 55 の値の 3 倍以内
  外れの読み：(F3) が外れれば、「界面にそろえた形でも、この置き方では内部が 2 次にならない」（置き方か、導出の当て方の誤り）。
              (F1) が外れれば、退化の条件を満たさない（採れない）。(F2) の "E" が外れれば、「V-2 の形は、伸長では斜めでも 2 次」（D の読みの誤り）。

結果（期待のコミット ca44097・道具の直し bb4b318 の後）：(F0)・(F2)・(F5) は当たり。**(F1)・(F3)・(F6) は外れ**：
  (F1) 退化の差が 1.2e-6（線 1e-6）。(F3) "LAM" の内部の傾きは、(1, 1) で 1.87〜2.01、(1, 2)・(2, 1)・(1, 3) で 0.82〜1.30。
  (F6) 粘度比 1000・1e4 で 0.94・0.97。読みは design/319 の 18 節。

結果の後に足した切り分け（`--post`。**期待は、流す前に、このコミットに固定して push する**。(F3) の外れの原因の候補：
  「界面の座標の 2 つの成分（伸長 e_nn・ずり e_nt）を分けるのに、別の場所にある格子の成分（セルの e_xx − e_yy と節点の γ）を平均で
    寄せて混ぜる。ずりの成分は界面で跳ぶので、寄せた値が、その場所の値と O(1) 違い、補正の項に、偽の剛性が入る」を確かめる）
  形 "HARM"：セルも節点も調和（補正なし）。 "ARITH"：セルも節点も算術
  (G1) "HARM"、ずりの解 "S"、4 つの斜めの向き：内部の L2（点の値）の傾き（64 → 128）が 1.5 以上
       （ずりだけなら、成分ごとに、その場所の割合での調和で足りる、という読み。寄せて混ぜる所が無い）
  (G2) "ARITH"、伸長の解 "E"、4 つの向き：同じ傾きが 1.5 以上
  (G3) 逆の組（"HARM" に "E"、"ARITH" に "S"）：4 つの向きの全てで 0.8〜1.3
  (G4) 退化の差（(F1) の外れ）が丸めであること：n = (0, 1)・(1, 0)、"S"・"E"、N = 128 で、"LAM" と "V2" の離散の解そのものの差の最大
       （max|u| で割る）が 1e-9 以下（誤差のノルムの相対の差 1.2e-6 は、誤差が解の 1e-4 の大きさなので、解の差 1e-10 の程度に当たる、という読み）
  外れの読み：(G1) か (G2) が外れれば、上の候補は誤り（成分ごとの作り方そのものが、斜めでは足りない）。

`--post` の結果（期待のコミット 2c26cf7 の後）：**(G1)・(G2)・(G3) は外れ**、(G4) は当たり（7.6e-10）。
  (G1) "HARM"・"S"：(1, 1) 2.01、(1, 2)・(2, 1) 0.07（N = 64 → 128 で誤差が減らない：5.1e-4 → 4.8e-4）、(1, 3) 1.74
  (G2) "ARITH"・"E"：(1, 1) 2.10、(1, 2)・(2, 1) 0.92、(1, 3) 0.98      (G3) "HARM"・"E" 1.20〜1.39、"ARITH"・"S" 0.97〜0.99
  → 「成分ごとには、その場所の面積の割合で足りる」という読みは誤り。伸長（速度が滑らかで、ひずみが連続）でも、斜めでは 1 次。

2 つ目の切り分け（`--post2`。**期待は、流す前に、このコミットに固定して push する**）
  読み（有限体積の形）：運動量の式は、双対の制御体積の辺の上の応力の平均を使う。x の運動量は、σ_xx を「セルの中心を通る縦の辺」の上で、
    σ_xy を「節点を通る横の辺」の上で使う（y の運動量は、縦横が逆）。伸長の解では、ひずみが連続で応力が跳ぶので、辺の上の応力の平均は
    2 × (その辺の線分の上の算術平均の粘度) × ひずみ。面積の割合は、その線分の割合と O(1) 違うので、応力が O(1) 誤る。
  形 "ARITHL"（**診断だけ。対称でない：案ではない**）：x の運動量には、セルの縦の中心線・節点の横の線の割合、y の運動量には、セルの横の
    中心線・節点の縦の線の割合での算術平均
  (H1) "ARITHL"、伸長の解 "E"、4 つの斜めの向き：内部の L2（点の値）の傾き（64 → 128）が 1.5 以上
  外れの読み：外れれば、この読みも誤りで、斜めの界面での 1 次の原因は、分かっていない。

`--post2` の結果（期待のコミット 4a6c526 の後）：**(H1) は外れ**（(1, 1) 2.00、(1, 2)・(2, 1) 1.07、(1, 3) 1.23）。
  → 一般の角度での 1 次の原因は、分かっていない（design/319 の 18.3 節）。

外力の離散（前提。監修の軽微、PR #412）：面の外力は、"S" では面の中心の点の値（滑らか）、"E" では μ(z) F(x) の μ を、**面の制御体積
  （面を中心とする h × h）の面積の割合での算術平均**にして作る。切られた面で点の値にすると、平行な界面の伸長の解でも、V-2 の形が
  1 次に落ちる（監修の模型）。18.4 節の「平行なら伸長も 2 次」は、この作り方が前提。

実行：python design/checks/319_v3_laminate_viscosity.py        （numpy + scipy。約 2 分。--workers N）
      python design/checks/319_v3_laminate_viscosity.py --post2
      （--cache PATH：途中から再開するときだけ。既定では、記録を使わず、全て解き直す。記録の鍵に、2 つの台本の sha256 が入る）
      python design/checks/319_v3_laminate_viscosity.py --post （結果の後の切り分け）
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

_spec = importlib.util.spec_from_file_location("oblique", os.path.join(os.path.dirname(os.path.abspath(__file__)), "319_v3_oblique_viscosity.py"))
OB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OB)
PI = math.pi


def operators(N):
    h = 1.0 / N
    n2 = N * N
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    idx = (I * N + J).ravel()

    def shift(di, dj):
        return (((I + di) % N) * N + (J + dj) % N).ravel()

    one = np.ones(n2)

    def mat(cols_vals, ncol):
        r = np.concatenate([np.arange(n2)] * len(cols_vals))
        c = np.concatenate([cv[0] for cv in cols_vals])
        v = np.concatenate([cv[1] for cv in cols_vals])
        return sp.csr_matrix((v, (r, c)), shape=(n2, ncol))

    Exx = mat([(shift(1, 0), one / h), (idx, -one / h)], 2 * n2)
    Eyy = mat([(n2 + shift(0, 1), one / h), (n2 + idx, -one / h)], 2 * n2)
    Gam = mat([(idx, one / h), (shift(0, -1), -one / h), (n2 + idx, one / h), (n2 + shift(-1, 0), -one / h)], 2 * n2)
    n2c = mat([(idx, one / 4), (shift(1, 0), one / 4), (shift(0, 1), one / 4), (shift(1, 1), one / 4)], n2)   # nodes -> cell (i, j)
    c2n = mat([(idx, one / 4), (shift(-1, 0), one / 4), (shift(0, -1), one / 4), (shift(-1, -1), one / 4)], n2)  # cells -> node
    return dict(Exx=Exx, Eyy=Eyy, Gam=Gam, n2c=n2c, c2n=c2n, I=I, J=J, h=h, n2=n2)


def stiffness(L, form, O):
    h, I, J = O["h"], O["I"], O["J"]
    xn, yn = I * h, J * h
    fc = L.box(xn + h / 2, yn + h / 2)
    tn = L.box(xn, yn)
    arith = lambda t: t * L.mu1 + (1 - t) * L.mu2
    harm = lambda t: 1.0 / (t / L.mu1 + (1 - t) / L.mu2)
    Exx, Eyy, Gam = O["Exx"], O["Eyy"], O["Gam"]
    w2 = h * h
    if form == "ARITHL":
        xc, yc = xn + h / 2, yn + h / 2
        m_cv = arith(L.segment(xc, yc - h / 2, xc, yc + h / 2)).ravel()      # sigma_xx on the vertical line through the cell centre
        m_ch = arith(L.segment(xc - h / 2, yc, xc + h / 2, yc)).ravel()      # sigma_yy on the horizontal line
        m_nh = arith(L.segment(xn - h / 2, yn, xn + h / 2, yn)).ravel()      # sigma_xy for the x-momentum: the horizontal line through the node
        m_nv = arith(L.segment(xn, yn - h / 2, xn, yn + h / 2)).ravel()      # sigma_xy for the y-momentum: the vertical line
        n2 = O["n2"]
        Pu = sp.diags(np.concatenate([np.ones(n2), np.zeros(n2)]))
        Pv = sp.diags(np.concatenate([np.zeros(n2), np.ones(n2)]))
        Gu, Gv = Gam @ Pu, Gam @ Pv
        return (Exx.T @ sp.diags(2 * m_cv * w2) @ Exx + Eyy.T @ sp.diags(2 * m_ch * w2) @ Eyy
                + Gu.T @ sp.diags(m_nh * w2) @ Gam + Gv.T @ sp.diags(m_nv * w2) @ Gam)
    if form in ("HARM", "ARITH"):
        m_ = harm if form == "HARM" else arith
        mc = m_(fc).ravel()
        return Exx.T @ sp.diags(2 * mc * w2) @ Exx + Eyy.T @ sp.diags(2 * mc * w2) @ Eyy + Gam.T @ sp.diags(m_(tn).ravel() * w2) @ Gam
    if form == "V2":
        mc = arith(fc).ravel()
        return Exx.T @ sp.diags(2 * mc * w2) @ Exx + Eyy.T @ sp.diags(2 * mc * w2) @ Eyy + Gam.T @ sp.diags(harm(tn).ravel() * w2) @ Gam
    mc = harm(fc).ravel()
    K = Exx.T @ sp.diags(2 * mc * w2) @ Exx + Eyy.T @ sp.diags(2 * mc * w2) @ Eyy + Gam.T @ sp.diags(harm(tn).ravel() * w2) @ Gam
    c2 = (L.nx**2 - L.ny**2) / L.nn**2
    s2 = 2.0 * L.nx * L.ny / L.nn**2
    Gc = c2 * (Exx - Eyy) + s2 * (O["n2c"] @ Gam)
    Gn = c2 * (O["c2n"] @ (Exx - Eyy)) + s2 * Gam
    dc = (arith(fc) - harm(fc)).ravel()
    dn = (arith(tn) - harm(tn)).ravel()
    if form == "LAM":
        return K + Gc.T @ sp.diags(dc * w2 * c2 * c2) @ Gc + Gn.T @ sp.diags(dn * w2 * s2 * s2) @ Gn
    if form == "LAMc":
        return K + Gc.T @ sp.diags(dc * w2) @ Gc
    raise ValueError(form)


def exact(L, flow, O):
    """Face averages, point values, the right-hand side (per unit volume) and the scale."""
    h, I, J = O["h"], O["I"], O["J"]
    xn, yn = I * h, J * h
    mx, my = -L.ny, L.nx
    n2_ = L.nn**2

    def zw(x, y):
        return L.z(x, y), mx * x + my * y

    def mu_at(z):
        zf = z - np.floor(z)
        return np.where((zf >= 0.25) & (zf < 0.75), L.mu1, L.mu2)

    psi = np.zeros_like(xn)
    up, vp = np.zeros_like(xn), np.zeros_like(xn)
    fu, fv = np.zeros_like(xn), np.zeros_like(xn)
    scale = 0.0
    xu, yu, xv, yv = xn, yn + h / 2, xn + h / 2, yn
    if "S" in flow:
        psi += L.Psi(L.z(xn, yn)) / L.nn
        zu, zv = L.z(xu, yu), L.z(xv, yv)
        up += L.tx * L.U(zu)
        vp += L.ty * L.U(zv)
        amp = 2 * PI * n2_
        fu += -amp * np.cos(2 * PI * zu) * L.tx
        fv += -amp * np.cos(2 * PI * zv) * L.ty
        scale += np.abs(L.U(np.linspace(0, 1, 4001))).max()
    if "E" in flow:
        z, w = zw(xn, yn)
        psi += np.cos(2 * PI * z) * np.cos(2 * PI * w)

        def vel(x, y):
            z, w = zw(x, y)
            pz = -2 * PI * np.sin(2 * PI * z) * np.cos(2 * PI * w)
            pw = -2 * PI * np.cos(2 * PI * z) * np.sin(2 * PI * w)
            return pz * L.ny + pw * my, -(pz * L.nx + pw * mx)

        def big_f(x, y):
            z, w = zw(x, y)
            a = 16 * PI**3 * n2_ * np.cos(2 * PI * z) * np.sin(2 * PI * w)
            b = 16 * PI**3 * n2_ * np.sin(2 * PI * z) * np.cos(2 * PI * w)
            u, v = vel(x, y)
            return a * L.nx + b * mx + 8 * PI**2 * n2_ * u, a * L.ny + b * my + 8 * PI**2 * n2_ * v

        up += vel(xu, yu)[0]
        vp += vel(xv, yv)[1]
        mu_u = L.box(xu, yu) * (L.mu1 - L.mu2) + L.mu2
        mu_v = L.box(xv, yv) * (L.mu1 - L.mu2) + L.mu2
        fu += mu_u * big_f(xu, yu)[0]
        fv += mu_v * big_f(xv, yv)[1]
        scale += 2 * PI * L.nn
    ua = (np.roll(psi, -1, 1) - psi) / h
    va = -(np.roll(psi, -1, 0) - psi) / h
    return ua, va, up, vp, fu, fv, scale


def solve(nvec, N, delta, mu2, form, flow, field=False):
    L = OB.Layer(nvec, N, delta, mu2)
    O = operators(N)
    h, n2 = O["h"], O["n2"]
    K = stiffness(L, form, O)
    ua, va, up, vp, fu, fv, scale = exact(L, flow, O)
    # The constraint D u = 0 is removed with the discrete stream function (u = C psi + the mean; D C = 0 identically; on the
    # periodic grid every discretely divergence-free field is of this form). Same constrained problem as the saddle-point
    # system with the multipliers (which needed 400 s and 5.6 GB for one N = 128 solve of "LAM"); psi at one node is pinned.
    idx = (O["I"] * N + O["J"]).ravel()
    up1 = (O["I"] * N + (O["J"] + 1) % N).ravel()
    rt1 = (((O["I"] + 1) % N) * N + O["J"]).ravel()
    one = np.ones(n2)
    r = np.arange(n2)
    Cu = sp.csr_matrix((np.concatenate([one, -one]) / h, (np.concatenate([r, r]), np.concatenate([up1, idx]))), shape=(n2, n2))
    Cv = sp.csr_matrix((np.concatenate([-one, one]) / h, (np.concatenate([r, r]), np.concatenate([rt1, idx]))), shape=(n2, n2))
    C = sp.vstack([Cu, Cv]).tocsr()
    A = (C.T @ K @ C).tocsc()[1:, 1:]
    rhs = (C.T @ np.concatenate([h * h * fu.ravel(), h * h * fv.ravel()]))[1:]
    psi = np.concatenate([[0.0], spl.splu(A.tocsc()).solve(rhs)])
    x = C @ psi
    x[:n2] += ua.mean()
    x[n2:] += va.mean()
    if field:
        return x / scale
    u, v = x[:n2].reshape(N, N), x[n2:2 * n2].reshape(N, N)
    I, J = O["I"], O["J"]
    dist = []
    for zz in (L.z(I * h, J * h + h / 2), L.z(I * h + h / 2, J * h)):
        zf = zz - np.floor(zz)
        dist.append(np.minimum(np.abs(zf - 0.25), np.abs(zf - 0.75)) / L.nn)
    d = np.concatenate([dist[0].ravel(), dist[1].ravel()])
    out = {}
    for ref, (ru, rv) in (("point", (up, vp)), ("average", (ua, va))):
        e = np.concatenate([(u - ru).ravel(), (v - rv).ravel()]) / scale
        for name, sel in (("all", d >= 0), ("band", d <= 1.5 * h), ("interior", d >= 1.0 / 16)):
            if sel.any():
                out[ref + "|" + name + "|max"] = float(np.abs(e[sel]).max())
                out[ref + "|" + name + "|L2"] = float(np.sqrt((e[sel] ** 2).mean()))
    return out


def spectrum(nvec=(1, 2), N=8, delta=0.3, mu2=1e-4):
    L = OB.Layer(nvec, N, delta, mu2)
    O = operators(N)
    res = {}
    for form in ("V2", "LAM", "LAMc"):
        K = stiffness(L, form, O).toarray()
        asym = np.abs(K - K.T).max() / np.abs(K).max()
        ev = np.linalg.eigvalsh(0.5 * (K + K.T))
        res[form] = (asym, ev.min() / ev.max(), int((ev < 1e-9 * ev.max()).sum()))
    return res


DELTAS = (0.0, 0.3, 0.5)
GRIDS = (16, 32, 64, 128)


def _job(a):
    return a, solve(*a)


CACHE = [None]                                    # --cache PATH: resume a sweep; off by default (QA finding on PR #412)


def _code_key():
    """sha256 of this script and of the script it imports: a record made with other code is never read."""
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__))
    hsh = hashlib.sha256()
    for f in ("319_v3_laminate_viscosity.py", "319_v3_oblique_viscosity.py"):
        hsh.update(open(os.path.join(here, f), "rb").read())
    return hsh.hexdigest()


def run(cases, workers):
    """All solves are done afresh unless --cache PATH is given. With a cache, the key holds the sha256 of the two scripts
    (the first version kept the values in a fixed shared file keyed by the arguments only: a changed formula gave the old
    verdicts -- QA's injection on PR #412), and the number of solves read from the record is printed."""
    import json
    jobs = [(nv, N, dl, mu2, form, flow) for nv, mu2, form, flow in cases for N in GRIDS for dl in DELTAS]
    cache = CACHE[0]
    code = _code_key()
    key = lambda a: json.dumps([code, list(a[0])] + list(a[1:]))
    done = json.load(open(cache)) if cache and os.path.exists(cache) else {}
    done = {k: v for k, v in done.items() if json.loads(k)[0] == code}
    read = sum(key(a) in done for a in jobs)
    todo = [a for a in jobs if key(a) not in done]
    with ProcessPoolExecutor(workers) as ex:
        for q, (a, r) in enumerate(ex.map(_job, todo, chunksize=1)):
            done[key(a)] = r
            if cache and (q % 50 == 49 or q == len(todo) - 1):
                json.dump(done, open(cache + ".tmp", "w"))
                os.replace(cache + ".tmp", cache)
    print("（解いた本 %d、記録から読んだ本 %d%s）" % (len(todo), read, "" if cache else "：記録は使っていない"))
    res = {a: done[key(a)] for a in jobs}
    tab = {}
    for nv, mu2, form, flow in cases:
        keys = set.intersection(*[set(res[(nv, N, dl, mu2, form, flow)]) for N in GRIDS for dl in DELTAS])
        tab[(nv, mu2, form, flow)] = {k: [max(res[(nv, N, dl, mu2, form, flow)][k] for dl in DELTAS) for N in GRIDS] for k in keys}
    return tab


def slopes(v):
    return [math.log2(a / b) if b > 0 else float("nan") for a, b in zip(v[:-1], v[1:])]


def main(workers):
    r55 = 1.0 / 55.0
    obl = ((1, 1), (1, 2), (2, 1), (1, 3))
    cases = [((1, 2), 1.0, form, flow) for form in ("V2", "LAM") for flow in ("S", "E")]
    cases += [(nv, r55, form, flow) for nv in ((0, 1), (1, 0)) for form in ("V2", "LAM", "LAMc") for flow in ("S", "E")]
    cases += [(nv, r55, form, flow) for nv in obl for form in ("V2", "LAM", "LAMc") for flow in ("S", "E")]
    cases += [(nv, r55, "LAM", "SE") for nv in obl]
    cases += [((1, 2), m, form, "SE") for m in (1e-3, 1e-4) for form in ("V2", "LAM")]
    cases += [((1, 2), r55, "V2", "SE")]
    tab = run(cases, workers)
    kI, kA = "point|interior|L2", "point|all|L2"
    for c, row in tab.items():
        print("n = %s  μ₂ = %.4g  %-4s %-2s" % c)
        for k in (kA, kI, "point|band|max", "average|band|max", "average|interior|L2"):
            if k in row:
                print("    %-20s %s   傾き %s" % (k, " ".join("%.3e" % x for x in row[k]), " ".join("%.2f" % s for s in slopes(row[k]))))
    ok = True

    def check(name, cond, text):
        nonlocal ok
        ok = ok and bool(cond)
        print("%s %s  %s" % (name, "当たり" if cond else "外れ", text))

    fine = lambda c, k: slopes(tab[c][k])[-1]
    s0 = [s for fl in "SE" for s in slopes(tab[((1, 2), 1.0, "V2", fl)][kA])[1:]]
    d0 = max(abs(tab[((1, 2), 1.0, "LAM", fl)][kA][q] / tab[((1, 2), 1.0, "V2", fl)][kA][q] - 1) for fl in "SE" for q in range(4))
    check("(F0)", all(1.8 <= s <= 2.2 for s in s0) and d0 < 1e-8, "傾き %s、LAM と V2 の差 %.1e" % (" ".join("%.2f" % s for s in s0), d0))
    d1 = max(abs(tab[(nv, r55, form, fl)][kA][q] / tab[(nv, r55, "V2", fl)][kA][q] - 1)
             for nv in ((0, 1), (1, 0)) for form in ("LAM", "LAMc") for fl in "SE" for q in range(4))
    s1 = {(nv, fl): fine((nv, r55, "V2", fl), kA) for nv in ((0, 1), (1, 0)) for fl in "SE"}
    check("(F1)", d1 < 1e-6 and all(s >= 1.8 for s in s1.values()), "V2 との差の最大 %.1e、V2 の傾き %s" % (d1, "、".join("%s %s：%.2f" % (k[0], k[1], s) for k, s in s1.items())))
    s2 = {(nv, fl): fine((nv, r55, "V2", fl), kI) for nv in obl for fl in "SE"}
    check("(F2)", all(0.8 <= s <= 1.3 for s in s2.values()), "V2 の内部の傾き " + "、".join("%s %s：%.2f" % (k[0], k[1], s) for k, s in s2.items()))
    s3 = {(nv, fl): fine((nv, r55, "LAM", fl), kI) for nv in obl for fl in ("S", "E", "SE")}
    g3 = {(nv, fl): tab[(nv, r55, "LAM", fl)][kA][-1] / tab[(nv, r55, "V2", fl)][kA][-1] for nv in obl for fl in "SE"}
    check("(F3)", all(s >= 1.5 for s in s3.values()) and all(g <= 0.1 for g in g3.values()),
          "LAM の内部の傾き " + "、".join("%s %s：%.2f" % (k[0], k[1], s) for k, s in s3.items()) + " ｜ LAM ÷ V2（N = 128、全体）" + "、".join("%s %s：%.3f" % (k[0], k[1], g) for k, g in g3.items()))
    s4 = {(nv, fl): fine((nv, r55, "LAMc", fl), kI) for nv in obl for fl in "SE"}
    g4 = {(nv, fl): tab[(nv, r55, "LAMc", fl)][kA][-1] / tab[(nv, r55, "LAM", fl)][kA][-1] for nv in obl for fl in "SE"}
    print("(F4) 記録  LAMc の内部の傾き " + "、".join("%s %s：%.2f" % (k[0], k[1], s) for k, s in s4.items()) + " ｜ LAMc ÷ LAM（N = 128、全体）" + "、".join("%s %s：%.2f" % (k[0], k[1], g) for k, g in g4.items()))
    sp_ = spectrum()
    check("(F5)", all(a < 1e-12 and m > -1e-10 and nz == 2 for a, m, nz in sp_.values()),
          "、".join("%s：非対称 %.1e、最小 ÷ 最大 %.1e、零空間 %d" % (k, *v) for k, v in sp_.items()))
    s6 = {m: fine(((1, 2), m, "LAM", "SE"), kI) for m in (1e-3, 1e-4)}
    g6 = {m: tab[((1, 2), m, "LAM", "SE")][kA][-1] / tab[((1, 2), r55, "LAM", "SE")][kA][-1] for m in (1e-3, 1e-4)}
    v6 = {m: (fine(((1, 2), m, "V2", "SE"), kI), tab[((1, 2), m, "V2", "SE")][kA][-1]) for m in (r55, 1e-3, 1e-4)}
    check("(F6)", all(s >= 1.5 for s in s6.values()) and all(g <= 3 for g in g6.values()),
          "LAM の内部の傾き " + "、".join("比 %g：%.2f" % (1 / m, s) for m, s in s6.items()) + " ｜ 粘度比 55 の値の " + "、".join("%.2f 倍" % g for g in g6.values())
          + " ｜ 参考 V2：" + "、".join("比 %g：傾き %.2f・誤差 %.2e" % (1 / m, a, b) for m, (a, b) in v6.items()))
    print("全て当たり" if ok else "外れあり（上の行）")


def post(workers):
    r55 = 1.0 / 55.0
    obl = ((1, 1), (1, 2), (2, 1), (1, 3))
    cases = [(nv, r55, form, flow) for nv in obl for form in ("HARM", "ARITH") for flow in ("S", "E")]
    tab = run(cases, workers)
    kI = "point|interior|L2"
    sl = {c: slopes(tab[c][kI])[-1] for c in tab}
    for c, row in tab.items():
        print("n = %s  μ₂ = %.4g  %-5s %-2s  %s   傾き %s" % (c + (" ".join("%.3e" % x for x in row[kI]), " ".join("%.2f" % s for s in slopes(row[kI])))))
    g1 = [sl[(nv, r55, "HARM", "S")] for nv in obl]
    g2 = [sl[(nv, r55, "ARITH", "E")] for nv in obl]
    g3 = [sl[(nv, r55, "HARM", "E")] for nv in obl] + [sl[(nv, r55, "ARITH", "S")] for nv in obl]
    print("(G1) %s  HARM・S：%s" % ("当たり" if all(s >= 1.5 for s in g1) else "外れ", " ".join("%.2f" % s for s in g1)))
    print("(G2) %s  ARITH・E：%s" % ("当たり" if all(s >= 1.5 for s in g2) else "外れ", " ".join("%.2f" % s for s in g2)))
    print("(G3) %s  HARM・E と ARITH・S：%s" % ("当たり" if all(0.8 <= s <= 1.3 for s in g3) else "外れ", " ".join("%.2f" % s for s in g3)))
    d = max(np.abs(solve(nv, 128, dl, r55, "LAM", fl, field=True) - solve(nv, 128, dl, r55, "V2", fl, field=True)).max()
            for nv in ((0, 1), (1, 0)) for fl in "SE" for dl in DELTAS)
    print("(G4) %s  LAM と V2 の解の差の最大（そろう界面、N = 128）：%.1e" % ("当たり" if d <= 1e-9 else "外れ", d))


def post2(workers):
    r55 = 1.0 / 55.0
    obl = ((1, 1), (1, 2), (2, 1), (1, 3))
    tab = run([(nv, r55, "ARITHL", "E") for nv in obl], workers)
    kI = "point|interior|L2"
    for c, row in tab.items():
        print("n = %s  μ₂ = %.4g  %-6s %-2s  %s   傾き %s" % (c + (" ".join("%.3e" % x for x in row[kI]), " ".join("%.2f" % s for s in slopes(row[kI])))))
    h1 = [slopes(tab[(nv, r55, "ARITHL", "E")][kI])[-1] for nv in obl]
    print("(H1) %s  ARITHL・E：%s" % ("当たり" if all(s >= 1.5 for s in h1) else "外れ", " ".join("%.2f" % s for s in h1)))


if __name__ == "__main__":
    if "--cache" in sys.argv:
        CACHE[0] = sys.argv[sys.argv.index("--cache") + 1]
    if "--post2" in sys.argv:
        post2(8)
        sys.exit(0)
    if "--post" in sys.argv:
        post(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
        sys.exit(0)
    if "--one" in sys.argv:
        print(solve((1, 2), 16, 0.3, 1.0 / 55.0, "LAM", "SE"))
        print(spectrum(mu2=1.0))                     # the code path only (uniform viscosity: says nothing about (F5))
        sys.exit(0)
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
    main(w)
