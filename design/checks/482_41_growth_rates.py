"""#482 順 41（物理の不安定のモードの成長率を保つ条件）の自己点検。線形・非粘性・2 層・平らで格子にそろった界面。ソルバーは動かさない。
連続の分散関係（下が相 1、上が相 2。界面 y = η e^{ikx}）：ω² = [(ρ1 − ρ2) g k + σ k³] / (ρ1 + ρ2)。g < 0（重い相が上）で ω² < 0：Rayleigh–Taylor の成長率 s = √(−ω²)。
離散の模型（x は Fourier の 1 モード：記号 k̃。y は MAC の 2 次、セル幅 h、上下に N_y セルずつ、遠くは壁）
   ρ_u,j u̇_j = −i k̃ p_j（セルの行）、 ρ_v,f v̇_f = −(p_j − p_{j−1})/h + F_f（面の行）、 i k̃ u_j + (v_{f+1} − v_f)/h = 0。
   界面は、セル J の下の面から a h の高さ（a = 0：面の上）。セル J の密度は a ρ1 + (1 − a) ρ2。面の密度は両隣のセルの平均（試作の形：`face_mass`）。
   界面の動き：η̇ = (1 − a) v_J + a v_{J+1}（体積率の輸送の線形化）。
   力：表面張力（CSF：σκ (Gf)。κ = −k̃_κ² η、k̃_κ² h² = 2 − 2cos θ）は、面 J・J+1 に重み (1 − a)・a。重力（素の形：面の質量の変化 × g）は、面 J・J+1 に 1/2 ずつ。
   → η̈ = −ω̃² η の ω̃² を、圧力の式（3 重対角）を解いて求める。
閉じた式（a = 0、表面張力だけ、深い層）【証：#523 の文書の 2.1 節】：ω̃² = σ k̃_κ² K_eff / (ρ1 + ρ2)、K_eff = k̃ / √(1 + (k̃h)²/4)。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) a = 0・表面張力だけ：模型の ω̃² と閉じた式の差（相対）が 1e-9 以下（密度比 1・10・1e3、点の数 8・32）。
    (T2) 密度比 1：ω̃² が a ↔ 1 − a で同じ（a = 0.3 と 0.7、0.1 と 0.9。相対 1e-10）。
    (T3) 連続の式：ρ2 = 0・σ = 0 で ω² = g k。模型が、細かい格子（点の数 256）で連続の値に 1e-3 で合う（重力・毛管、密度比 10、a = 0）。
    (T4) 層の深さの確かめ：N_y を 2 倍にしても ω̃² が変わらない（1e-9）。

  1 段目の実行の記録（見込みの固定より前。`--tools`、約 1 秒）
    1 回目：(T2) が外れ（当時の行は「密度比 1 なら ω̃² は a に依らない」。差は 1.4e-01）。原因の確かめで見た値（密度比 1、点の数 16、表面張力だけ）：
      a = 0・0.1・0.3・0.5・0.7・0.9 で ω̃² = 0.029330・0.027625・0.025351・0.024592・0.025351・0.027625。
      密度比 1 でも、力を 2 つの面に配る重み (1 − a, a) と、界面の速度の内挿 (1 − a, a) の組み合わせで、a に依る。D の前提が誤り。成り立つのは a ↔ 1 − a の対称性で、道具の行をそれに直した。
      **この 6 つの値は、下の見込み (R2) を置く前に見ている**（密度比 1・点の数 16 の 1 組だけ）。
    2 回目：
    (T1) a = 0・表面張力だけ：模型と閉じた式の差（相対）の最大 3.8e-15  当たり
    (T2) 密度比 1：a ↔ 1 − a の対称性（a = 0.3・0.7、0.1・0.9 の ω̃² の差、相対）8.9e-16  当たり
    (T3) 連続の式の確かめ 0.0e+00。模型（点の数 256、重力 + 毛管、密度比 10）と連続の値の差（相対）7.5e-05  当たり
    (T4) 層の深さ：N_y = 128 と 256 の差（相対）0.0e+00  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり

  2 段目（引数なし）の見込み（道具の記録のコミット b3929a2 より後、実行より前に固定。線は動かさない）
    点の数 8・16・32・64・128。次数は 64 → 128 の組。振動数（か成長率）の相対の誤差 √(ω̃²/ω²) − 1。
    (R1) 毛管波、界面が面の上（a = 0）：次数 [1.9, 2.1]。誤差 ÷ θ² が、点の数 128 で [−0.115, −0.095]（閉じた式から −(1/16 + 1/24) = −0.104）。密度比 1・10・1e3 で 1 % 以内に同じ。
    (R2) 毛管波、界面がセルの真ん中（a = 0.5）：**次数 [0.8, 1.2]**（3 つの密度比とも）。密度比 1 では、誤差 ÷ θ が点の数 128 で [−0.30, −0.20]。
         根拠：力を配る 2 つの面と、界面の速度を読む 2 つの面の間で、応答が e^{−k|y − y′|} の形に折れる。配った重みの「距離の平均」2a(1 − a)h だけ、ω² が k × その分 減る（1 次）。
         注：密度比 1・点の数 16 の値は、道具の行の原因の確かめで先に見ている。
    (R3) 重力の波（密度比 10、a = 0）：力を「面の質量の変化」（両隣のセルの平均の質量なので、2 つの面に 1/2 ずつ）で配ると次数 [0.8, 1.2]。界面の面だけに置くと [1.8, 2.2]。
         Rayleigh–Taylor の成長率の相対の誤差は、同じ式の符号違いなので、重力の波と同じ値。
    (R4) 時間の形の表は記録（線なし）。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402


def kh_x(kind, th):
    if kind == "s4":
        return 2.0 * math.sin(0.5 * th) / (1.0 - (1.0 - math.cos(th)) / 12.0)
    if kind == "s2":
        return 2.0 * math.sin(0.5 * th)
    return th                                                     # "exact"


def omega2(ppw, rho1, rho2, g, sigma, a=0.0, xsym="s4", ny=None, grav_split=(0.5, 0.5)):
    """離散の ω̃²（h = 1、k = 2π/ppw）。"""
    h = 1.0
    th = 2.0 * math.pi / ppw
    kt = kh_x(xsym, th) / h
    kap2 = (2.0 - 2.0 * math.cos(th)) / h**2
    if ny is None:
        ny = int(max(40, 8 * ppw))
    n = 2 * ny
    J = ny                                                        # 界面はセル J の中（下の面から a h）
    rho_c = np.where(np.arange(n) < J, rho1, rho2).astype(float)
    rho_c[J] = a * rho1 + (1.0 - a) * rho2
    rho_f = np.empty(n + 1)                                       # 面 f：セル f−1 と f の間。f = 0・n は壁
    rho_f[1:n] = 0.5 * (rho_c[:-1] + rho_c[1:])
    rho_f[0] = rho_f[n] = 1.0
    F = np.zeros(n + 1)                                           # 単位の η に対する面の力（体積あたり）
    F[J] += -sigma * kap2 * (1.0 - a) / h - (rho1 - rho2) * g * grav_split[0] / h
    F[J + 1] += -sigma * kap2 * a / h - (rho1 - rho2) * g * grav_split[1] / h
    bf = 1.0 / rho_f
    bf[0] = bf[n] = 0.0                                           # 壁：v̇ = 0
    A = np.zeros((n, n))
    rhs = np.zeros(n)
    for j in range(n):
        A[j, j] -= kt * kt / rho_c[j]
        for f, sgn, nb in ((j, -1.0, j - 1), (j + 1, +1.0, j + 1)):
            if 0 <= nb < n:
                A[j, j] -= bf[f] / h**2
                A[j, nb] += bf[f] / h**2
        rhs[j] = (bf[j + 1] * F[j + 1] - bf[j] * F[j]) / h
    p = np.linalg.solve(A, rhs)
    vdot = np.zeros(n + 1)
    vdot[1:n] = bf[1:n] * (-(p[1:] - p[:-1]) / h + F[1:n])
    eta_dd = (1.0 - a) * vdot[J] + a * vdot[J + 1]
    return -eta_dd, th


def exact_omega2(ppw, rho1, rho2, g, sigma):
    k = 2.0 * math.pi / ppw
    return ((rho1 - rho2) * g * k + sigma * k**3) / (rho1 + rho2)


def tools():
    ok = {}
    d1 = 0.0
    for r in (1.0, 10.0, 1e3):
        for ppw in (8, 32):
            w2, th = omega2(ppw, 1.0, 1.0 / r, 0.0, 1.0, a=0.0)
            kt = kh_x("s4", th)
            closed = (2.0 - 2.0 * math.cos(th)) * kt / math.sqrt(1.0 + kt * kt / 4.0) / (1.0 + 1.0 / r)
            d1 = max(d1, abs(w2 / closed - 1.0))
    ok["T1"] = d1 <= 1e-9
    print("(T1) a = 0・表面張力だけ：模型と閉じた式の差（相対）の最大 %.1e  %s" % (d1, "当たり" if ok["T1"] else "外れ"))
    v = [omega2(16, 1.0, 1.0, 0.0, 1.0, a=a_)[0] for a_ in (0.3, 0.7, 0.1, 0.9)]
    d2 = max(abs(v[0] / v[1] - 1.0), abs(v[2] / v[3] - 1.0))
    ok["T2"] = d2 <= 1e-10
    print("(T2) 密度比 1：a ↔ 1 − a の対称性（a = 0.3・0.7、0.1・0.9 の ω̃² の差、相対）%.1e  %s" % (d2, "当たり" if ok["T2"] else "外れ"))
    e3 = abs(exact_omega2(16, 1.0, 0.0, 9.81, 0.0) - 9.81 * 2 * math.pi / 16)
    c3 = abs(omega2(256, 1.0, 0.1, 1.0, 1.0, a=0.0, grav_split=(1.0, 0.0))[0] / exact_omega2(256, 1.0, 0.1, 1.0, 1.0) - 1.0)
    ok["T3"] = e3 <= 1e-14 and c3 <= 1e-3
    print("(T3) 連続の式の確かめ %.1e。模型（点の数 256、重力 + 毛管、密度比 10）と連続の値の差（相対）%.1e  %s" % (e3, c3, "当たり" if ok["T3"] else "外れ"))
    w_a = omega2(16, 1.0, 1e-3, 1.0, 1.0, a=0.3, ny=128)[0]
    w_b = omega2(16, 1.0, 1e-3, 1.0, 1.0, a=0.3, ny=256)[0]
    ok["T4"] = abs(w_a / w_b - 1.0) <= 1e-9
    print("(T4) 層の深さ：N_y = 128 と 256 の差（相対）%.1e  %s" % (abs(w_a / w_b - 1.0), "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


GAMMA = 1.0 - 1.0 / math.sqrt(2.0)


def Rf(kind, z):
    z = complex(z)
    if kind == "rk4":
        return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
    if kind == "sdirk":
        G1 = 1 / (1 - GAMMA * z)
        return (1 + (1 - GAMMA) * z * G1) / (1 - GAMMA * z)
    if kind == "half":
        G1 = 1 / (1 - GAMMA * z)
        G2 = (1 + (1 - 2 * GAMMA) * z * G1) / (1 - GAMMA * z)
        return 1 + 0.5 * z * (G1 + G2)
    return (1 + 0.5 * z) / (1 - 0.5 * z)


def main():
    hit = {}
    ppws = (8, 16, 32, 64, 128)

    def errs(rho2, g, sigma, a, split=(0.5, 0.5)):
        out = []
        for p_ in ppws:
            w2, th = omega2(p_, 1.0, rho2, g, sigma, a=a, grav_split=split)
            out.append((math.sqrt(w2 / exact_omega2(p_, 1.0, rho2, g, sigma)) - 1.0, th))
        return out

    r1 = {}
    for r in (1.0, 10.0, 1e3):
        e = errs(1.0 / r, 0.0, 1.0, 0.0)
        r1[r] = e
        print("(R1) 毛管波、a = 0、密度比 %g：振動数の相対の誤差 %s（次数 %.2f）、誤差 ÷ θ²（点の数 128）%.4f" % (
            r, "・".join("%+.2e" % x[0] for x in e), math.log2(e[3][0] / e[4][0]), e[4][0] / e[4][1] ** 2))
    hit["R1"] = all(1.9 <= math.log2(r1[r][3][0] / r1[r][4][0]) <= 2.1 and -0.115 <= r1[r][4][0] / r1[r][4][1] ** 2 <= -0.095 for r in r1) and max(
        abs(r1[r][4][0] / r1[1.0][4][0] - 1.0) for r in r1) <= 0.01
    r2 = {}
    for r in (1.0, 10.0, 1e3):
        e = errs(1.0 / r, 0.0, 1.0, 0.5)
        r2[r] = e
        print("(R2) 毛管波、a = 0.5、密度比 %g：振動数の相対の誤差 %s（次数 %.2f）、誤差 ÷ θ（点の数 128）%.4f" % (
            r, "・".join("%+.2e" % x[0] for x in e), math.log2(e[3][0] / e[4][0]), e[4][0] / e[4][1]))
    hit["R2"] = all(0.8 <= math.log2(r2[r][3][0] / r2[r][4][0]) <= 1.2 for r in r2) and -0.30 <= r2[1.0][4][0] / r2[1.0][4][1] <= -0.20
    r3 = {}
    for name, split in (("面の質量の変化（1/2・1/2）", (0.5, 0.5)), ("界面の面だけ（1・0）", (1.0, 0.0))):
        e = errs(0.1, 1.0, 0.0, 0.0, split)
        r3[name] = e
        print("(R3) 重力の波、a = 0、密度比 10、力の配り方 %s：振動数の相対の誤差 %s（次数 %.2f）" % (name, "・".join("%+.2e" % x[0] for x in e), math.log2(e[3][0] / e[4][0])))
    e_rt = []
    for p_ in ppws:
        w2, th = omega2(p_, 1.0, 0.1, -1.0, 0.0, a=0.0, grav_split=(0.5, 0.5))
        e_rt.append(math.sqrt(w2 / exact_omega2(p_, 1.0, 0.1, -1.0, 0.0)) - 1.0)
    print("     Rayleigh–Taylor（重い相が上：g < 0、同じ配り方 1/2・1/2）：成長率の相対の誤差 %s（振動数の行と同じ値のはず）" % "・".join("%+.2e" % x for x in e_rt))
    k3 = list(r3)
    hit["R3"] = 0.8 <= math.log2(r3[k3[0]][3][0] / r3[k3[0]][4][0]) <= 1.2 and 1.8 <= math.log2(r3[k3[1]][3][0] / r3[k3[1]][4][0]) <= 2.2
    print("(R4) 時間の形（記録）：成長するモードの成長率の相対の誤差 ln R(z)/z − 1（z = sΔt = 0.05・0.1・0.2）と、振動するモードの 1 周期あたりの振幅の倍率 |R(iy)|^{2π/y}（y = ωΔt = 0.1・0.2・0.5）")
    for kind in ("rk4", "sdirk", "half", "mid"):
        gr = [(cmath_log(Rf(kind, z)) / z - 1.0).real for z in (0.05, 0.1, 0.2)]
        osc = [abs(Rf(kind, 1j * y)) ** (2 * math.pi / y) for y in (0.1, 0.2, 0.5)]
        print("  %s：成長率 %s ｜ 1 周期の倍率 %s" % (kind, "・".join("%+.2e" % x for x in gr), "・".join("%.6f" % x for x in osc)))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def cmath_log(z):
    import cmath
    return cmath.log(z)


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    else:
        main()
