"""#482 順 13 の 8.3 節の「未確認」の確かめ：帯の中の速度の誤差が、圧力の射影を通じて、内部（界面から固定の物理の距離）にどの大きさで届くか。
2 次元・周期・密度一様の、2 次の MAC の射影（厳密な離散の射影。FFT）の小さい模型。ソルバーは動かさない。

問い  8.3 節の読み「帯の速度の誤差 b が、幅 w = k_b h の帯にあると、内部の速度の誤差は b·w·(界面に沿う向きの波数) の程度。固定の物理の距離での次数は
      帯の次数 + 1」は、帯の誤差が帯を横切る向きに同じ符号の時の話か。符号が打ち消す時は + 2 か。
模型  箱 [0, 1)²、格子 N²、面の速度 (u, v)。界面は円（中心 (0.5, 0.5)、半径 R = 0.25）。帯 χ = { |r − R| ≤ 2h }（幅 4 セル）。
      帯の中に、大きさ 1 の誤差の場 e を置き、射影 P e = e − G φ（D G φ = D e）を取る。帯の外では e = 0 なので、内部に届く誤差は −G φ。
      読む量：far(δ) = 帯から δ 以上離れた面（|r − R| ≥ δ）の、|G φ| の最大。δ = 1/16・1/8。N = 128・256・512・1024（帯の幅は 4h のまま）。
      誤差の形：(i) 接線の向き、cos 2θ、帯を横切って同じ符号。(ii) 法線の向き、cos 2θ、同じ符号。(iii) 法線の向き、cos 2θ、r = R で符号が変わる。
               (iv) 記録：法線の向き、面ごとに乱数の符号。
      大きさ 1 の誤差に対する far の次数 = 「帯の次数に足される分」。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 射影：発散 0 の場（頂点の流れ関数の回転）は変わらない（丸め）。乱数の場の射影の後の発散が丸め。
    (T2) 平らな帯（|y − 0.5| ≤ w/2、w = 4h、法線の向きの誤差 cos(kx)、k = 2π·4、N = 256）：帯の中心から距離 d = 0.1・0.2 の |∂_yφ| の最大が、
         連続の式 sinh(kw/2) e^{−kd} の 5 % 以内（離散の射影の遠方が、連続の式どおりであること）。
    (T3) 読む行の全ての組が有限の値で通る（値は出さない）。
  2 段目（見込みを固定してから。引数なし）：(i)〜(iv) の far(δ) と、次数（128 → 256 → 512 → 1024）。

1 段目の記録（`--tools`。最初の実行で全て当たり）：(T1) 9.9e-17・3.6e-15。(T2) 連続の式との比 0.9988・1.0008（面の位置で数えた実効の幅は 5 h）。(T3) 有限。

2 段目の見込み（道具の行のコミット `69e3a32` の後、実行の前に固定）
  (Q1) (i)・(ii)（帯を横切って同じ符号）：far の次数は、3 つの倍・2 つの δ の全てで [0.8, 1.2]（中：発散の源の、帯を横切る向きの和が幅 w に比例）。
  (Q2) (iii)（r = R で符号が変わる）：次数は全てで [1.7, 2.3]（中：和が打ち消し、残るのは w² の項）。
  記録：(iv) 乱数の符号の次数。far(1/8) ÷ far(1/16)。
  外れが教えること：(Q1) が 1 より低い → 圧力を通じた届き方は、8.3 節の読み（帯の次数 + 1）より強い：線の案（順 16）を下げる。高い → 読みより弱い。
  (Q2) 外れ → 「符号が打ち消せば + 2」は言えない。

2 段目の結果（固定 `153e50d`）：**(Q1) 当たり**：(i) 0.96・1.00・0.99（δ = 1/16）、0.96・0.98・1.00（1/8）。(ii) 1.02・1.00・1.01、0.96・0.96・1.01。
  **(Q2) 外れ**：(iii) 2.24・0.58・1.65、2.40・0.50・1.71（不規則。128 → 1024 の平均は約 1.5）。固定の読みのとおり「符号が打ち消せば + 2、は言えない」。
  記録：(iv) 1.59・1.83・1.16、1.44・1.77・0.75。far(1/8) ÷ far(1/16) は、(i)・(ii) で 0.65〜0.67（N に依らない：格子とともに指数関数では落ちない）。

密度の跳びつき（密度比 1e3。`ρ_f⁻¹` つきの射影を疎な直接法で解く。円の中が軽い相／重い相の 2 通り。N = 128・256・512）
  道具の行 `--density-tools`（見込みの固定より前）
    (T4) 密度比 1 で FFT の射影と一致：8.1e-15。(T6) 通し：有限。
    (T5) 平らな界面・重い相の中（界面から 1/32）の単極の源の、遠方の比が、8.3 節の式（重い相 1 − e^{−2kη}(r−1)/(r+1)、軽い相 2r/(r+1)）に、格子とともに近づく：
         ずれ 7.4・3.9・2.0 %（r = 10）、8.9・4.7・2.4 %（r = 1e3）（N = 128・256・512）。当たり。
         〔最初の版は N = 128 だけ・5 % の線で外れた（k h = 0.2 で粗い）。道具の行の作りを直した（格子 3 つ、N = 512 で 3 % 以内）。見込みの固定の前。〕
  読む行 `--density` の見込み（道具の行のコミット `c4af6e0` の後、実行の前に固定）
    (D1) 重い相・軽い相それぞれの far ÷（密度一様の far）は、全ての組（誤差の形 (i)・(ii)、円の中が軽い／重い、δ = 1/16・1/8、N = 128・256・512）で 2.2 以下
         （中：平面・1 モードの式の上限 2。密度比で増えない）。
    (D2) (ii)（法線・同じ符号）：次数（128 → 256 → 512）は、両方の相・全ての組で [0.8, 1.2]（中）。
    (D3) (i)（接線・同じ符号）：軽い相の次数は [0.8, 1.2]（中）。重い相は記録だけ（単極の源は重い相へ届きにくいので、比は 1 より小さく、次数は 1 より高い見込み）。
    外れが教えること：(D1) 外れ → 曲がった界面では、圧力を通じた届き方が密度比で増える：8.3 節の文を直し、順 16 の線の案を見直す。
    (D2)・(D3) 外れ → 密度の跳びつきでは「帯の次数 + 1」が成り立たない（低ければ線を下げる）。
  読む行の結果（固定 `c247f7a`）：**(D1)・(D2)・(D3) 当たり**。
    (ii) 法線：密度一様との比は 0.63〜1.03（両方の相）、次数 0.93〜1.04。
    (i) 接線：軽い相の比は 2.02〜2.06（円の中が軽い）・1.32〜1.45（円の中が重い）、次数 0.93〜0.99。重い相の比は 0.010〜0.062 で格子とともに減り、次数 1.59〜2.30（記録）。
    比の最大は 2.063（平面・1 モードの式の上限 2 を 3 % 超える）。
"""

from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402


def project(u, v):
    """2 次の MAC の射影（周期）。u[i, j] は面 (i h, (j + ½) h)、v[i, j] は面 ((i + ½) h, j h)、セル (i, j) の中心は ((i + ½) h, (j + ½) h)。"""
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


def faces(n):
    h = 1.0 / n
    c = (np.arange(n) + 0.5) * h
    f = np.arange(n) * h
    xu, yu = np.meshgrid(f, c, indexing="ij")
    xv, yv = np.meshgrid(c, f, indexing="ij")
    return (xu, yu), (xv, yv)


def circle_error(n, kind, seed=0):
    h = 1.0 / n
    R, half = 0.25, 2.0 * h
    out = []
    rng = np.random.default_rng(seed)
    for comp, (x, y) in enumerate(faces(n)):
        dx, dy = x - 0.5, y - 0.5
        r = np.hypot(dx, dy)
        th = np.arctan2(dy, dx)
        chi = (np.abs(r - R) <= half).astype(float)
        nx, ny = np.cos(th), np.sin(th)
        dirv = (-ny, nx) if kind == "i" else (nx, ny)
        amp = np.cos(2.0 * th)
        if kind == "iii":
            amp = amp * np.sign(r - R)
        if kind == "iv":
            amp = rng.choice([-1.0, 1.0], size=x.shape)
        out.append(amp * dirv[comp] * chi)
        out.append(np.abs(r - R))
    return out[0], out[2], out[1], out[3]                      # u, v, 距離(u の面), 距離(v の面)


def far_field(n, kind, deltas=(1.0 / 16, 1.0 / 8)):
    u, v, du, dv = circle_error(n, kind)
    _, _, gx, gy = project(u, v)
    return [float(max(np.abs(gx[du >= d]).max(), np.abs(gy[dv >= d]).max())) for d in deltas]


def tools():
    ok = {}
    n = 64
    h = 1.0 / n
    rng = np.random.default_rng(0)
    psi = rng.standard_normal((n, n))                          # 頂点 (i h, j h)
    u0, v0 = (np.roll(psi, -1, 1) - psi) / h, -(np.roll(psi, -1, 0) - psi) / h
    pu, pv, _, _ = project(u0, v0)
    d1 = float(max(np.abs(pu - u0).max(), np.abs(pv - v0).max()) / np.abs(u0).max())
    ru, rv = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    pu, pv, _, _ = project(ru, rv)
    d2 = float(np.abs(np.roll(pu, -1, 0) - pu + np.roll(pv, -1, 1) - pv).max())
    ok["T1"] = d1 <= 1e-12 and d2 <= 1e-11
    print("(T1) 発散 0 の場の変化 %.1e、射影の後の発散 %.1e  %s" % (d1, d2, "当たり" if ok["T1"] else "外れ"))
    n = 256
    h = 1.0 / n
    k, w = 2.0 * np.pi * 4, 4.0 * h
    (xu, yu), (xv, yv) = faces(n)
    v = np.cos(k * xv) * (np.abs(yv - 0.5) <= 0.5 * w + 1e-12)
    # 面の位置 y = j h では、帯 |y − 0.5| ≤ 2h に 5 つの面が入る：実効の幅は 5 h（面の数 × h）
    weff = h * float((np.abs(np.arange(n) * h - 0.5) <= 0.5 * w + 1e-12).sum())
    _, _, gx, gy = project(np.zeros((n, n)), v)
    rel = []
    for d in (0.1, 0.2):
        j = int(round((0.5 + d) / h))
        rel.append(float(np.abs(gy[:, j]).max() / (np.sinh(0.5 * k * weff) * np.exp(-k * (j * h - 0.5)))))
    ok["T2"] = all(abs(r - 1.0) <= 0.05 for r in rel)
    print("(T2) 平らな帯：|∂_yφ| ÷ 連続の式（実効の幅 %.0f h）= %.4f・%.4f  %s" % (weff / h, rel[0], rel[1], "当たり" if ok["T2"] else "外れ"))
    fin = all(np.isfinite(far_field(128, kind)).all() for kind in ("i", "ii", "iii", "iv"))
    ok["T3"] = bool(fin)
    print("(T3) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    ns = (128, 256, 512, 1024)
    hit = {}
    names = {"i": "(i) 接線・同じ符号", "ii": "(ii) 法線・同じ符号", "iii": "(iii) 法線・符号が変わる", "iv": "(iv) 法線・乱数の符号（記録）"}
    orders = {}
    for kind in ("i", "ii", "iii", "iv"):
        vals = np.array([far_field(n, kind) for n in ns])
        o = np.log2(vals[:-1] / vals[1:])
        orders[kind] = o
        for c, d in enumerate(("1/16", "1/8")):
            print("  %s、δ = %s：far = %s ｜ 次数 %s" % (names[kind], d, "・".join("%.3e" % a for a in vals[:, c]), "・".join("%.2f" % a for a in o[:, c])))
    hit["Q1"] = bool(((orders["i"] >= 0.8) & (orders["i"] <= 1.2)).all() and ((orders["ii"] >= 0.8) & (orders["ii"] <= 1.2)).all())
    hit["Q2"] = bool(((orders["iii"] >= 1.7) & (orders["iii"] <= 2.3)).all())
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


# ------------------------------------------------- 密度の跳びつき（`--density-tools` → `--density`）-------------------------------------------------
def project_rho(u, v, ru, rv):
    """D(ρ_f⁻¹ G φ) = D e を疎な直接法で解く（φ の 1 点を 0 に固定）。返り値は、速度の直し ρ_f⁻¹ G φ。"""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    n = u.shape[0]
    h = 1.0 / n
    idx = np.arange(n * n).reshape(n, n)
    au, av = 1.0 / ru / h**2, 1.0 / rv / h**2                   # 面の係数：u 面 (i, j) はセル (i−1, j) と (i, j) の間
    rows, cols, vals = [], [], []
    for coef, sh, ax in ((au, 1, 0), (av, 1, 1)):
        lo = np.roll(idx, sh, ax)                                # 面の手前のセル
        for a, b in ((idx, lo), (lo, idx)):
            rows += [a.ravel(), a.ravel()]
            cols += [a.ravel(), b.ravel()]
            vals += [-coef.ravel(), coef.ravel()]
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tolil()
    div = ((np.roll(u, -1, 0) - u + np.roll(v, -1, 1) - v) / h).ravel()
    L[0, :] = 0.0
    L[0, 0] = 1.0
    div[0] = 0.0
    phi = spl.spsolve(L.tocsc(), div).reshape(n, n)
    return (phi - np.roll(phi, 1, 0)) / h / ru, (phi - np.roll(phi, 1, 1)) / h / rv


def circle_density(n, ratio, light_inside):
    out = []
    for (x, y) in faces(n):
        inside = np.hypot(x - 0.5, y - 0.5) < 0.25
        out.append(np.where(inside == light_inside, 1.0 / ratio, 1.0))
    return out


def far_rho(n, kind, ratio, light_inside, deltas=(1.0 / 16, 1.0 / 8)):
    """重い相・軽い相それぞれの、帯から δ 以上の所の、速度の直しの最大。"""
    u, v, du, dv = circle_error(n, kind)
    ru, rv = circle_density(n, ratio, light_inside)
    gx, gy = project_rho(u, v, ru, rv)
    res = {}
    for name, sel in (("heavy", lambda r_: r_ == 1.0), ("light", lambda r_: r_ != 1.0)):
        res[name] = [float(max(np.abs(gx[(du >= d) & sel(ru)]).max(), np.abs(gy[(dv >= d) & sel(rv)]).max())) for d in deltas]
    return res


def density_tools():
    ok = {}
    n = 64
    rng = np.random.default_rng(0)
    ru_, rv_ = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    _, _, gx0, gy0 = project(ru_, rv_)
    gx, gy = project_rho(ru_, rv_, np.ones((n, n)), np.ones((n, n)))
    d4 = float(max(np.abs(gx - gx0).max(), np.abs(gy - gy0).max()) / np.abs(gx0).max())
    ok["T4"] = d4 <= 1e-9
    print("(T4) 密度比 1 で、FFT の射影と一致 %.1e  %s" % (d4, "当たり" if ok["T4"] else "外れ"))
    k = 2.0 * np.pi * 4
    rel = {}
    for n in (128, 256, 512):                                    # 最初の版は N = 128 だけで 5 % の線：軽い相の比が 7〜9 % ずれて外れた（k h = 0.2 で粗い）。格子を 3 つにした
        h = 1.0 / n
        (xu, yu), (xv, yv) = faces(n)
        for ratio in (10.0, 1e3):
            ru, rv = np.where(yu > 0.5, 1.0, 1.0 / ratio), np.where(yv > 0.5 - 1e-12, 1.0, 1.0 / ratio)   # 重い相は y > 0.5。y = 0.5 の面は重い相に入れる
            eta_phys = 1.0 / 32                                  # 源の位置（界面からの物理の距離）を固定
            jc = n // 2 + int(round(eta_phys / h))
            u = np.zeros((n, n))
            kd = 2.0 * np.sin(0.5 * k * h) / h
            u[:, jc] = np.sin(k * xu[:, jc]) / kd                # セルの行 jc に cos(kx) の単極の源
            g1 = project_rho(u, np.zeros((n, n)), ru, rv)
            g0 = project_rho(u, np.zeros((n, n)), np.ones((n, n)), np.ones((n, n)))
            eta = (jc + 0.5) * h - 0.5
            jh, jl = jc + int(0.1 * n), n // 2 - int(0.1 * n)
            qh = float(np.abs(g1[1][:, jh]).max() / np.abs(g0[1][:, jh]).max())
            ql = float(np.abs(g1[1][:, jl]).max() / np.abs(g0[1][:, jl]).max())
            rel[(n, ratio)] = (qh, 1.0 - np.exp(-2.0 * k * eta) * (ratio - 1.0) / (ratio + 1.0), ql, 2.0 * ratio / (ratio + 1.0))
    dev = {key: max(abs(q[0] - q[1]) / q[1], abs(q[2] - q[3]) / q[3]) for key, q in rel.items()}
    ok["T5"] = all(dev[(512, r)] <= 0.03 and dev[(512, r)] < dev[(256, r)] < dev[(128, r)] for r in (10.0, 1e3))
    print("(T5) 平らな界面・重い相の中の単極の源（界面から 1/32）：重い相の比（式）・軽い相の比（式）")
    for key, q in rel.items():
        print("     N = %d、r = %g：%.4f（%.4f）・%.4f（%.4f）  式からのずれ %.1f %%" % (key[0], key[1], *q, 100 * dev[key]))
    print("     %s（線：N = 512 で 3 %% 以内、格子とともに減る）" % ("当たり" if ok["T5"] else "外れ"))
    fin = all(np.isfinite(far_rho(64, kind, 1e3, li)[nm]).all() for kind in ("i", "ii") for li in (True, False) for nm in ("heavy", "light"))
    ok["T6"] = bool(fin)
    print("(T6) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T6"] else "外れ"))
    print("道具の行（密度つき）：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def density_main():
    ns = (128, 256, 512)
    hit = {"D1": True, "D2": True, "D3": True}
    for kind, nm in (("ii", "(ii) 法線・同じ符号"), ("i", "(i) 接線・同じ符号")):
        base = {n: far_field(n, kind) for n in ns}
        for li, cfg in ((True, "軽い相が円の中"), (False, "重い相が円の中")):
            vals = {n: far_rho(n, kind, 1e3, li) for n in ns}
            for c, d in enumerate(("1/16", "1/8")):
                for ph in ("heavy", "light"):
                    v = [vals[n][ph][c] for n in ns]
                    rat = [vals[n][ph][c] / base[n][c] for n in ns]
                    o = [float(np.log2(v[i] / v[i + 1])) for i in range(2)]
                    print("  %s、%s、δ = %s、%s相：far = %s ｜ 密度一様との比 %s ｜ 次数 %s"
                          % (nm, cfg, d, "重い" if ph == "heavy" else "軽い", "・".join("%.3e" % a for a in v), "・".join("%.3f" % a for a in rat), "・".join("%.2f" % a for a in o)))
                    hit["D1"] &= all(a <= 2.2 for a in rat)
                    if kind == "ii":
                        hit["D2"] &= all(0.8 <= a <= 1.2 for a in o)
                    if kind == "i" and ph == "light":
                        hit["D3"] &= all(0.8 <= a <= 1.2 for a in o)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    elif "--density-tools" in sys.argv:
        density_tools()
    elif "--density" in sys.argv:
        density_main()
    else:
        main()
