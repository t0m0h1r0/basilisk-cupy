"""#482 順 19（界面の誤差の、純相の内部への伝播を抑える定式化）の自己点検。小さい模型（ソルバーは動かさない）。

理論（設計の文の 2 節）  射影の前の速度の誤差 e が帯の中だけにある時、射影の後に内部に届く誤差は −Gφ、D G φ = D e。
    (a) e = G Z（Z は帯の中だけで 0 でない）なら φ = Z で、内部に届く誤差は厳密に 0（帯の誤差の勾配の部分が、帯の中のポテンシャルの勾配である時）。
    (b) 一般には、帯を横切る向きのモーメントの展開：届く誤差 ≈（0 次のモーメント）× ∂G +（1 次）× ∂²G + …。
        0 次のモーメントが消えると次数が 1 つ、1 次も消えるともう 1 つ上がる。

S：静的（2 次元・周期・密度一様、2 次の MAC の射影、円の界面、帯の幅 4 セル。順 13 の `482_13_pressure_reach.py` と同じ作りを写す）
    誤差の形：(ii) 法線の向き・cos 2θ・同じ符号（基準）。(d1) その場の、x の向きの前進差分 × h（0 次のモーメントが消える形）。(d2) 2 回の差分 × h²。
    (gz) e = G Z、Z = cos 2θ × 帯の印。
D：動的（x は 1 モード e^{ikx}、y は格子。一様な接線の向きの流れ U で、発散 0 の擾乱を運ぶ。毎ステップ射影）
    内部の行は厳密な並進（記号 e^{−iCθ}）。帯の行（界面の面 y = 0.5 から 2 セル以内）のうち、中央の行（v の面 1 つ、u のセル 2 つ）は提供側の値
    （記号 1 − C(1 − e^{−iθ})）：「切れたセルは低次」の代わり。
    (V0) 帯の全ての行が提供側。 (Vc) 中央の行だけ提供側、ほかの帯の行は厳密。
    (V1) (Vc) に、モーメントの直し：中央の行の「提供側 − 厳密」の和を、ほかの帯の行に、上下対称に同じ量ずつ引く（帯を横切る和が厳密と同じ。対称なので 1 次も消える）。
    (V2) 同じ和を、片側（y > 0.5）の帯の行だけから引く（0 次だけ消える）。
    k = 4π、C = 0.4、並進の距離 0.4（ステップの数 = N。全ての N で同じ終わりの時刻）。読む量：帯の誤差の最大、内部（|y − 0.5| ≥ 1/16・1/8）の誤差の最大。N = 64・128・256・512。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) S：発散 0 の場の射影は変わらない。(gz) の内部の誤差が丸め（理論 (a)。相対 1e-12）。
    (T2) D：全ての行が厳密なら誤差は丸め。全ての行が提供側なら、射影は何も直さず（直しの最大が丸め）、誤差の次数（128 → 256）は [0.7, 1.3]。
    (T3) D：初めの場と、各ステップの射影の後の発散が丸め。(V0)〜(V2) が有限の値で通る（値は出さない）。
  2 段目（見込みを固定してから。引数なし）：S の (ii)・(d1)・(d2) の次数、D の (V0)・(Vc)・(V1)・(V2) の次数。

1 段目の記録（`--tools`。最初の実行で全て当たり）：(T1) 9.9e-17、e = G Z の内部の誤差 2.8e-16。(T2) 全て厳密 1.4e-13、全て提供側の射影の直し 4.3e-15・次数 0.95。
  (T3) 発散の最大 3.0e-13、有限。

2 段目の見込み（道具の行のコミット `658500e` の後、実行の前に固定）。次数は、隣り合う格子の全ての組・2 つの δ で読む
  (S1) (ii)：内部に届く誤差の次数 [0.8, 1.2]（強：順 13 の確かめの再現）。
  (S2) (d1)：[1.7, 2.3]、(d2)：[2.6, 3.4]（強：差分を 1 回掛けるごとに、届く誤差も差分が 1 回掛かる）。
  (D0) 帯の誤差の最大の次数は、4 つの形とも [0.7, 1.3]（中：中央の行は提供側）。
  (D1) (V0)・(Vc)：内部の次数 [1.7, 2.3]（中：帯の次数 + 1。時間発展つきでも成り立つ）。
  (D2) (V2)（0 次のモーメントだけ消す）：[2.6, 3.4]（中〜弱）。
  (D3) (V1)（0 次・1 次のモーメントを消す）：3.4 以上（弱〜中）。
  外れが教えること：(D1) 外れ → 時間発展つきでは「帯の次数 + 1」が成り立たない（高ければ読みより良い、低ければ悪い）。
  (D2)・(D3) 外れ → 1 ステップごとにモーメントを消しても、時間発展を通すと内部の次数は上がらない（溜まった帯の誤差が、別の経路で届く）：候補 (A) は不成立の側。

2 段目の結果（固定 `68ea02e`）：(S1)・(D0)・(D1)・(D2)・(D3) 当たり。**(S2) 外れ**（(d2) の 6 つの次数のうち 1 つが 4.03：N = 128 → 256、δ = 1/16。ほかは 2.99〜3.20。(d1) は 2.00〜2.17）。
  動的：内部の次数 (V0) 1.99〜2.00、(Vc) 1.96〜1.99、(V2) 2.85〜2.96、(V1) 3.94〜3.98。帯の次数 0.76〜1.04。
"""

from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402


# ---------------------------------------------------------------- S：静的 ----------------------------------------------------------------
def project(u, v):
    n = u.shape[0]
    h = 1.0 / n
    div = (np.roll(u, -1, 0) - u + np.roll(v, -1, 1) - v) / h
    k = 2.0 * np.pi * np.fft.fftfreq(n)
    lam = (2.0 * np.cos(k)[:, None] - 2.0 + 2.0 * np.cos(k)[None, :] - 2.0) / h**2
    lam[0, 0] = 1.0
    ph = np.fft.fft2(div) / lam
    ph[0, 0] = 0.0
    phi = np.fft.ifft2(ph).real
    gx, gy = (phi - np.roll(phi, 1, 0)) / h, (phi - np.roll(phi, 1, 1)) / h
    return u - gx, v - gy, gx, gy


def grid(n):
    h = 1.0 / n
    c, f = (np.arange(n) + 0.5) * h, np.arange(n) * h
    return np.meshgrid(f, c, indexing="ij"), np.meshgrid(c, f, indexing="ij"), np.meshgrid(c, c, indexing="ij")


def polar(x, y):
    dx, dy = x - 0.5, y - 0.5
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def static_error(n, kind):
    h = 1.0 / n
    (xu, yu), (xv, yv), (xc, yc) = grid(n)
    ru, tu = polar(xu, yu)
    rv, tv = polar(xv, yv)
    band = lambda r: (np.abs(r - 0.25) <= 2.0 * h).astype(float)   # noqa: E731
    if kind == "gz":
        rc, tc = polar(xc, yc)
        Z = np.cos(2.0 * tc) * band(rc)
        u, v = (Z - np.roll(Z, 1, 0)) / h, (Z - np.roll(Z, 1, 1)) / h
        return u, v, np.abs(ru - 0.25), np.abs(rv - 0.25)
    u, v = np.cos(2.0 * tu) * np.cos(tu) * band(ru), np.cos(2.0 * tv) * np.sin(tv) * band(rv)
    for _ in range({"ii": 0, "d1": 1, "d2": 2}[kind]):
        u, v = np.roll(u, -1, 0) - u, np.roll(v, -1, 0) - v     # x の向きの前進差分 × h
    return u, v, np.abs(ru - 0.25), np.abs(rv - 0.25)


def static_far(n, kind, deltas=(1.0 / 16, 1.0 / 8)):
    u, v, du, dv = static_error(n, kind)
    _, _, gx, gy = project(u, v)
    amp = float(max(np.abs(u).max(), np.abs(v).max()))
    return [float(max(np.abs(gx[du >= d]).max(), np.abs(gy[dv >= d]).max())) for d in deltas], amp


# ---------------------------------------------------------------- D：動的 ----------------------------------------------------------------
K, CFL, TRAVEL = 4.0 * np.pi, 0.4, 0.4


def mode_project(u, v, n):
    """1 モードの MAC の射影：div_j = ik u_j + (v_{j+1} − v_j)/h、(−k² + δ²)φ = div、u −= ikφ、v_j −= (φ_j − φ_{j−1})/h。"""
    h = 1.0 / n
    div = 1j * K * u + (np.roll(v, -1) - v) / h
    lam = -K**2 + (2.0 * np.cos(2.0 * np.pi * np.fft.fftfreq(n)) - 2.0) / h**2
    phi = np.fft.ifft(np.fft.fft(div) / lam)
    du, dv = 1j * K * phi, (phi - np.roll(phi, 1)) / h
    return u - du, v - dv, float(max(np.abs(du).max(), np.abs(dv).max()))


def dyn_run(n, variant):
    h = 1.0 / n
    yf, yc = np.arange(n) * h, (np.arange(n) + 0.5) * h
    psi = np.exp(np.sin(2.0 * np.pi * yf)) + 0.3 * np.cos(4.0 * np.pi * yf)
    v = -1j * K * psi
    u = (np.roll(psi, -1) - psi) / h
    div0 = float(np.abs(1j * K * u + (np.roll(v, -1) - v) / h).max())
    u0, v0 = u.copy(), v.copy()
    steps = int(round(TRAVEL * n / CFL))
    assert abs(steps * CFL / n - TRAVEL) < 1e-12
    th = K * h
    g_ex, g_lo = np.exp(-1j * CFL * th), 1.0 - CFL * (1.0 - np.exp(-1j * th))
    jc = n // 2
    bu, bv = np.abs(yc - 0.5) <= 2.0 * h + 1e-12, np.abs(yf - 0.5) <= 2.0 * h + 1e-12
    cu, cv = np.abs(yc - 0.5) <= 0.5 * h + 1e-12, np.abs(yf - 0.5) <= 1e-12       # 中央の行
    corr_max, div_max = 0.0, 0.0
    for _ in range(steps):
        nu, nv = g_ex * u, g_ex * v
        if variant == "exact":
            pass
        elif variant == "all":
            nu, nv = g_lo * u, g_lo * v
        elif variant == "V0":
            nu[bu], nv[bv] = g_lo * u[bu], g_lo * v[bv]
        else:
            for w, nw, band, cen, y in ((u, nu, bu, cu, yc), (v, nv, bv, cv, yf)):
                deficit = ((g_lo - g_ex) * w[cen]).sum()
                nw[cen] = g_lo * w[cen]
                if variant in ("V1", "V2"):
                    others = band & ~cen
                    if variant == "V2":
                        others = others & (y > 0.5)
                    nw[others] -= deficit / others.sum()
        u, v, c = mode_project(nu, nv, n)
        corr_max = max(corr_max, c)
        div_max = max(div_max, float(np.abs(1j * K * u + (np.roll(v, -1) - v) / h).max()))
    ph = np.exp(-1j * K * TRAVEL)
    eu, ev = np.abs(u - ph * u0), np.abs(v - ph * v0)
    far = [float(max(eu[np.abs(yc - 0.5) >= d].max(), ev[np.abs(yf - 0.5) >= d].max())) for d in (1.0 / 16, 1.0 / 8)]
    return dict(band=float(max(eu[bu].max(), ev[bv].max())), far=far, all=float(max(eu.max(), ev.max())), corr=corr_max, div=div_max, div0=div0)


def tools():
    ok = {}
    n = 64
    h = 1.0 / n
    rng = np.random.default_rng(0)
    psi = rng.standard_normal((n, n))
    u0, v0 = (np.roll(psi, -1, 1) - psi) / h, -(np.roll(psi, -1, 0) - psi) / h
    pu, pv, _, _ = project(u0, v0)
    d1 = float(max(np.abs(pu - u0).max(), np.abs(pv - v0).max()) / np.abs(u0).max())
    rel = max(max(static_far(m, "gz")[0]) / static_far(m, "gz")[1] for m in (128, 256))
    ok["T1"] = d1 <= 1e-12 and rel <= 1e-12
    print("(T1) S：発散 0 の場の変化 %.1e、e = G Z の内部の誤差（相対）%.1e  %s" % (d1, rel, "当たり" if ok["T1"] else "外れ"))
    ex = dyn_run(128, "exact")
    a1, a2 = dyn_run(128, "all"), dyn_run(256, "all")
    o = float(np.log2(a1["all"] / a2["all"]))
    ok["T2"] = ex["all"] <= 1e-11 and max(a1["corr"], a2["corr"]) <= 1e-11 and 0.7 <= o <= 1.3
    print("(T2) D：全て厳密の誤差 %.1e、全て提供側の射影の直しの最大 %.1e・誤差の次数 %.2f  %s" % (ex["all"], max(a1["corr"], a2["corr"]), o, "当たり" if ok["T2"] else "外れ"))
    rs = [dyn_run(64, vname) for vname in ("V0", "Vc", "V1", "V2")]
    fin = all(np.isfinite([r["band"], r["all"]] + r["far"]).all() for r in rs)
    dmax = max(max(r["div"], r["div0"]) for r in rs)
    ok["T3"] = bool(fin) and dmax <= 1e-9
    print("(T3) D：初めと射影の後の発散の最大 %.1e、有限 %s  %s" % (dmax, fin, "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    hit = {}
    ns = (128, 256, 512, 1024)
    print("S：静的（円、帯の幅 4 セル、δ = 1/16・1/8。誤差の大きさで割った値）")
    so = {}
    for kind, name in (("ii", "(ii) 同じ符号"), ("d1", "(d1) 1 回の差分"), ("d2", "(d2) 2 回の差分")):
        vals = np.array([[f / static_far(n, kind)[1] for f in static_far(n, kind)[0]] for n in ns])
        o = np.log2(vals[:-1] / vals[1:])
        so[kind] = o
        print("  %s：far/|e| = %s ｜ 次数 %s" % (name, " ／ ".join("・".join("%.2e" % a for a in vals[:, c]) for c in (0, 1)), " ／ ".join("・".join("%.2f" % a for a in o[:, c]) for c in (0, 1))))
    hit["S1"] = bool(((so["ii"] >= 0.8) & (so["ii"] <= 1.2)).all())
    hit["S2"] = bool(((so["d1"] >= 1.7) & (so["d1"] <= 2.3)).all() and ((so["d2"] >= 2.6) & (so["d2"] <= 3.4)).all())
    print("D：動的（一様な接線の流れ、毎ステップ射影）")
    nd = (64, 128, 256, 512)
    do = {}
    for vname in ("V0", "Vc", "V1", "V2"):
        rs = [dyn_run(n, vname) for n in nd]
        ob = [float(np.log2(rs[i]["band"] / rs[i + 1]["band"])) for i in range(3)]
        of = [[float(np.log2(rs[i]["far"][c] / rs[i + 1]["far"][c])) for i in range(3)] for c in (0, 1)]
        do[vname] = (ob, of)
        print("  %s：帯 %s（次数 %s） ｜ 内部 1/16：%s（次数 %s） ｜ 内部 1/8：%s（次数 %s）" % (
            vname, "・".join("%.2e" % r["band"] for r in rs), "・".join("%.2f" % a for a in ob),
            "・".join("%.2e" % r["far"][0] for r in rs), "・".join("%.2f" % a for a in of[0]),
            "・".join("%.2e" % r["far"][1] for r in rs), "・".join("%.2f" % a for a in of[1])))
    flat = lambda v_: [a for c in do[v_][1] for a in c]      # noqa: E731
    hit["D0"] = all(0.7 <= a <= 1.3 for v_ in do for a in do[v_][0])
    hit["D1"] = all(1.7 <= a <= 2.3 for v_ in ("V0", "Vc") for a in flat(v_))
    hit["D2"] = all(2.6 <= a <= 3.4 for a in flat("V2"))
    hit["D3"] = all(a >= 3.4 for a in flat("V1"))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    tools() if "--tools" in sys.argv else main()
