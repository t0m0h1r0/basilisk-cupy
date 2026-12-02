"""#482 順 42（丸めの誤差と、反復の解き手の誤差の時間発展）の自己点検。小さい 2 次元（周期・密度一様・MAC の 2 次）。ソルバーは動かさない。
(Q) 射影の残差は、次のステップで消えるか、積もるか
    誤差の場 e（u・v の面）。1 ステップ：e ← Π(T e) + G χ_n（Π：厳密な射影。T：輸送。G χ_n：射影が不正確なために残る勾配の形の誤差。大きさ ‖Gχ_n‖ = ε）。
    T：x の向きの提供側の値の輸送、運ぶ速度 U(y)（固定）。一様（U = 1）と、ずり（U = 1 + 0.5 sin 2πy）。
    読む量：ステップごとの発散 ‖D e‖、N ステップ後の「厳密な射影でも消えない分」‖Π e_N‖ ÷ ε。終わりの時刻は同じ（T_end = 0.5）で、ステップの数を 64・128・256 に。
    χ_n は、(乱) ステップごとに独立な乱数、(同) 毎ステップ同じ場（解き手の偏った誤差の代わり）。
(F) 丸めの床：滑らかな場（発散 0 の場 + 波数 m = 2 の勾配）を、float32 と float64 で射影した後の、発散の残り ÷ 始めの発散（疎行列の直接解。N = 32・64・128）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 射影：Π が冪等、D Π u = 0（1e-10）、Π(Gχ) = 0（1e-10）。
    (T2) 一様な運ぶ速度の輸送は、勾配を勾配に写す：T(Gχ) = G(Tχ)（セルの値の同じ輸送。1e-12）。
    (T3) 直接解の確かめ：float64 で、疎行列の解と FFT の解の射影の差が 1e-10 以下（N = 32）。

  1 段目の実行の記録（見込みの固定より前。`--tools`、1 秒未満）
    (T1) 射影：冪等からのずれ 3.9e-16、発散 9.9e-14、勾配の射影（相対）3.4e-16  当たり
    (T2) 一様な速度の輸送と勾配の可換：差の最大 2.1e-14  当たり
    (T3) 疎行列の直接解と FFT の射影の差 3.7e-15（float64、N = 32。発散の残り 1.8e-14）  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり

  2 段目（引数なし）の見込み（道具の記録のコミット d739078 より後、実行より前に固定。線は動かさない）
    N = 32、T_end = 0.5、ステップの数 64・128・256。
    (Q1) 運ぶ速度が一様：厳密な射影でも消えない分は 1e-10 ε 以下（輸送が勾配を勾配に写すので、次の射影が全て消す）。
    (Q2) ずり・独立な乱数の誤差：消えない分は 1.6 ε 以下で、ステップの数を 128 → 256 にすると 0.5〜0.95 倍（独立な分の和は 1/√N。確からしさは中）。
    (Q3) ずり・毎ステップ同じ誤差：消えない分は 0.05〜1.6 ε で、128 → 256 で 0.8〜1.25 倍（積もるのは「ひずみ × 時間」だけで、ステップの数に依らない）。
    (Q4) 発散の最大は、1 ステップ分に等しい（1 ± 1e-8。発散は積もらない）。
    (Q5) 丸めの床：float32 の発散の残り（相対）は N = 128 で [1e-6, 1e-3]、N を 2 倍にするごとに 2.5〜6 倍。float64 は N = 128 で 1e-11 以下。
         根拠：直接解の後ろ向きの誤差 ε_mach ‖L‖‖φ‖。相対の残りは約 0.2 ε_mach N²/m²（m = 2）。

  2 段目の実行の記録
    1 回目（6b84c9a の後）：最初の組で止まった（運ぶ速度が一様の時に、U が配列でなく数になっていて、`C.max()` で失敗）。**値は 1 つも出ていない。**
      原因：道具の行に「通し」（読む行の全ての組を小さい大きさで流す行）を入れていなかった（D の手順の抜け）。U を配列に直し、通しの行 (T4) を足して、道具の行を流し直した：
      (T4) 通し（値は出さない）：下の「手順の外れ」の通り、最初は止まった。
      **手順の外れ（D）**：足した通しの行 (T4) は、最初、D が置いた大きさ（N = 16、8 ステップ）でクーラン数が 1 を超え、台本の確かめ（assert）で止まっていた。
      しかし、D が「道具の行 → コミット → 読む行」を 1 つの命令につないでいて、道具の行の失敗が次に伝わらず、**読む行が、道具の行が通る前に流れた**。
      読む行そのものは正しい大きさで最後まで流れた（下）。通しの行を 16 ステップに直して流し直すと、(T1)〜(T4) は全て当たり。値と線は変えていない。この順の読む行は「道具の行より先に流れた」と明記する。
    2 回目（読む行。約 1 秒）：
    (Q) 運ぶ速度 一様、誤差 独立な乱数：消えない分 ÷ ε = 4.353e-16・4.887e-16・5.409e-16（ステップの数 64・128・256）、発散の最大 ÷ 1 ステップ分 = 1.000000・1.000000・1.000000
    (Q) 運ぶ速度 一様、誤差 毎ステップ同じ：消えない分 ÷ ε = 8.840e-16・1.629e-15・3.188e-15（ステップの数 64・128・256）、発散の最大 ÷ 1 ステップ分 = 1.000000・1.000000・1.000000
    (Q) 運ぶ速度 ずり、誤差 独立な乱数：消えない分 ÷ ε = 1.401e-02・9.139e-03・6.331e-03（ステップの数 64・128・256）、発散の最大 ÷ 1 ステップ分 = 1.000000・1.000000・1.000000
    (Q) 運ぶ速度 ずり、誤差 毎ステップ同じ：消えない分 ÷ ε = 2.863e-02・2.860e-02・2.859e-02（ステップの数 64・128・256）、発散の最大 ÷ 1 ステップ分 = 1.000000・1.000000・1.000000
    (F) float32：発散の残り ÷ 始めの発散 = 1.82e-05・4.22e-05・7.49e-04、速度の誤差（相対）= 3.40e-06・4.13e-06・3.70e-05（N = 32・64・128）
    (F) float64：発散の残り ÷ 始めの発散 = 1.83e-14・2.92e-14・4.67e-12、速度の誤差（相対）= 3.72e-15・4.45e-15・2.29e-13（N = 32・64・128）
    まとめ：(Q1) 当たり  (Q2) 当たり  (Q3) 外れ  (Q4) 当たり  (Q5) 外れ
    外れの中身
      (Q3) 毎ステップ同じ誤差・ずり：消えない分は 2.86e-02 ε で、ステップの数に依らない（128 → 256 の比 1.00：線の中）。大きさが、線の下限（0.05）より小さい。D の見積もり（ひずみ × 時間 = 1.57）は、1 桁以上大きすぎた。
      (Q5) float32 の発散の残りは 1.82e-05・4.22e-05・7.49e-04。N = 128 の値は線の中だが、N を 2 倍にした時の比が 2.3 と 17.7 で、線（2.5〜6）の外（不規則）。float64 は 4.67e-12（線の中）。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402


def div(u, v, h):
    return (np.roll(u, -1, 0) - u + np.roll(v, -1, 1) - v) / h


def grad(p, h):
    return (p - np.roll(p, 1, 0)) / h, (p - np.roll(p, 1, 1)) / h


def project(u, v, h):
    n = u.shape[0]
    k = 2.0 * np.pi * np.fft.fftfreq(n)
    lam = (2.0 * np.cos(k)[:, None] - 2.0 + 2.0 * np.cos(k)[None, :] - 2.0) / h**2
    lam[0, 0] = 1.0
    ph = np.fft.fft2(div(u, v, h)) / lam
    ph[0, 0] = 0.0
    p = np.real(np.fft.ifft2(ph))
    gu, gv = grad(p, h)
    return u - gu, v - gv


def transport(q, C):
    """x の向きの提供側の値（U > 0）。C：行（y）ごとのクーラン数。"""
    return q - C[None, :] * (q - np.roll(q, 1, 0))


def nrm(u, v):
    return float(np.sqrt((u * u + v * v).mean()))


def accumulate(n, nsteps, shear, coherent, seed=0):
    h = 1.0 / n
    tau = 0.5 / nsteps
    y = (np.arange(n) + 0.5) * h
    U = 1.0 + (0.5 * np.sin(2 * np.pi * y) if shear else np.zeros(n))
    C = U * tau / h
    assert C.max() <= 1.0
    rng = np.random.default_rng(seed)
    eu, ev = np.zeros((n, n)), np.zeros((n, n))
    chi0 = rng.standard_normal((n, n))
    dmax = 0.0
    for k in range(nsteps):
        chi = chi0 if coherent else rng.standard_normal((n, n))
        gu, gv = grad(chi, h)
        sc = 1.0 / nrm(gu, gv)
        tu, tv = transport(eu, C), transport(ev, C)
        pu, pv = project(tu, tv, h)
        eu, ev = pu + sc * gu, pv + sc * gv
        dmax = max(dmax, float(np.abs(div(eu, ev, h)).max() / np.abs(div(sc * gu, sc * gv, h)).max()))
    su, sv = project(eu, ev, h)
    return nrm(su, sv), dmax


def floor_test(n, dtype, m=2):
    """滑らかな場の射影の、発散の残り（相対）と、速度の誤差（相対）。疎行列の直接解。"""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    psi = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y) / (2 * np.pi)            # 節点の流れ関数（離散に発散 0）
    u0 = (np.roll(psi, -1, 1) - psi) / h
    v0 = -(np.roll(psi, -1, 0) - psi) / h
    phi = np.cos(2 * np.pi * m * (X + 0.5 * h)) * np.sin(2 * np.pi * m * (Y + 0.5 * h)) / (2 * np.pi * m)
    gu, gv = grad(phi, h)
    us, vs = (u0 + gu).astype(dtype), (v0 + gv).astype(dtype)
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []
    for ax in (0, 1):
        for sh in (1, -1):
            rows.append(idx.ravel()); cols.append(np.roll(idx, sh, ax).ravel()); vals.append(np.full(n * n, 1.0 / h**2))
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append(np.full(n * n, -4.0 / h**2))
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tolil()
    L[0, :] = 0.0
    L[0, 0] = 1.0
    lu = spl.splu(L.tocsc().astype(dtype))
    hh = dtype(h)
    b = ((np.roll(us, -1, 0) - us + np.roll(vs, -1, 1) - vs) / hh).astype(dtype)
    rhs = b.ravel().copy()
    rhs[0] = 0.0
    p = lu.solve(rhs).reshape(n, n).astype(dtype)
    u1 = (us - (p - np.roll(p, 1, 0)) / hh).astype(dtype)
    v1 = (vs - (p - np.roll(p, 1, 1)) / hh).astype(dtype)
    r = div(u1.astype(np.float64), v1.astype(np.float64), h)
    b64 = div(us.astype(np.float64), vs.astype(np.float64), h)
    eu = np.abs(u1.astype(np.float64) - u0).max() / np.abs(u0).max()
    return float(np.abs(r).max() / np.abs(b64).max()), float(eu), (u1, v1)


def tools():
    ok = {}
    n = 32
    h = 1.0 / n
    rng = np.random.default_rng(2)
    u, v = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    pu, pv = project(u, v, h)
    ppu, ppv = project(pu, pv, h)
    gu, gv = grad(rng.standard_normal((n, n)), h)
    zu, zv = project(gu, gv, h)
    t1 = (nrm(ppu - pu, ppv - pv), float(np.abs(div(pu, pv, h)).max()), nrm(zu, zv) / nrm(gu, gv))
    ok["T1"] = t1[0] <= 1e-10 and t1[1] <= 1e-10 and t1[2] <= 1e-10
    print("(T1) 射影：冪等からのずれ %.1e、発散 %.1e、勾配の射影（相対）%.1e  %s" % (t1[0], t1[1], t1[2], "当たり" if ok["T1"] else "外れ"))
    chi = rng.standard_normal((n, n))
    C = np.full(n, 0.4)
    gu, gv = grad(chi, h)
    hu, hv = grad(transport(chi, C), h)
    t2 = max(float(np.abs(transport(gu, C) - hu).max()), float(np.abs(transport(gv, C) - hv).max()))
    ok["T2"] = t2 <= 1e-10
    print("(T2) 一様な速度の輸送と勾配の可換：差の最大 %.1e  %s" % (t2, "当たり" if ok["T2"] else "外れ"))
    r64, e64, (u1, v1) = floor_test(32, np.float64)
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    psi = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y) / (2 * np.pi)
    u0 = (np.roll(psi, -1, 1) - psi) / h
    phi = np.cos(4 * np.pi * (X + 0.5 * h)) * np.sin(4 * np.pi * (Y + 0.5 * h)) / (4 * np.pi)
    gu, gv = grad(phi, h)
    v0 = -(np.roll(psi, -1, 0) - psi) / h
    fu, fv = project(u0 + gu, v0 + gv, h)
    t3 = float(max(np.abs(u1 - fu).max(), np.abs(v1 - fv).max()))
    ok["T3"] = t3 <= 1e-10
    print("(T3) 疎行列の直接解と FFT の射影の差 %.1e（float64、N = 32。発散の残り %.1e）  %s" % (t3, r64, "当たり" if ok["T3"] else "外れ"))
    fin = all(np.isfinite(accumulate(16, 16, sh_, co_)[0]) for sh_ in (False, True) for co_ in (False, True)) and np.isfinite(floor_test(16, np.float32)[0])
    ok["T4"] = bool(fin)
    print("(T4) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def main():
    hit = {}
    n = 32
    res = {}
    for shear in (False, True):
        for coherent in (False, True):
            vals = [accumulate(n, ns, shear, coherent) for ns in (64, 128, 256)]
            res[(shear, coherent)] = vals
            print("(Q) 運ぶ速度 %s、誤差 %s：消えない分 ÷ ε = %s（ステップの数 64・128・256）、発散の最大 ÷ 1 ステップ分 = %s" % (
                "ずり" if shear else "一様", "毎ステップ同じ" if coherent else "独立な乱数", "・".join("%.3e" % v[0] for v in vals), "・".join("%.6f" % v[1] for v in vals)), flush=True)
    hit["Q1"] = all(v[0] <= 1e-10 for c_ in (False, True) for v in res[(False, c_)])
    r = res[(True, False)]
    hit["Q2"] = all(v[0] <= 1.6 for v in r) and 0.5 <= r[2][0] / r[1][0] <= 0.95
    r = res[(True, True)]
    hit["Q3"] = all(0.05 <= v[0] <= 1.6 for v in r) and 0.8 <= r[2][0] / r[1][0] <= 1.25
    hit["Q4"] = all(abs(v[1] - 1.0) <= 1e-8 for vals in res.values() for v in vals)
    fl = {}
    for dt, name in ((np.float32, "float32"), (np.float64, "float64")):
        vals = [floor_test(nn, dt)[:2] for nn in (32, 64, 128)]
        fl[name] = vals
        print("(F) %s：発散の残り ÷ 始めの発散 = %s、速度の誤差（相対）= %s（N = 32・64・128）" % (name, "・".join("%.2e" % v[0] for v in vals), "・".join("%.2e" % v[1] for v in vals)))
    f32 = fl["float32"]
    hit["Q5"] = 1e-6 <= f32[2][0] <= 1e-3 and all(2.5 <= f32[i + 1][0] / f32[i][0] <= 6.0 for i in (0, 1)) and fl["float64"][2][0] <= 1e-11
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _template import run_gated                             # 道具の行が通らなければ、読む行を流さない（#422 の F の 7355901870）
    if "--tools" in sys.argv:
        sys.exit(0 if all(tools().values()) else 1)
    else:
        run_gated(tools, main)
