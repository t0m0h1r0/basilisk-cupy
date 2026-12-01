"""design/180（再開の最初の 1 本。B の判断 2026-12-01 の 4、#367 の 15）：`180_models.py` の (d)（質量の内積での過渡の増幅）を、
**運動量を質量の流束で運ぶ形 + 厳密な射影**に替えた模型。小さい行列だけ（ソルバーは動かさない）。

問い   受動的な量の 1 次元の模型で出た「界面をまたぐ 2 次以上の再構成は、軽い相の乱れを、質量のノルムで √(密度比) 倍にして重い相に入れる」
       機構が、運動量（固定 MAC の面の速度、双対の質量、質量の流束と整合した輸送、質量の計量での厳密な射影）でも出るか。

模型   2 次元・周期、N × N。重い相の帯（x に垂直な 2 枚の界面）が、一様な速度 U = (U, 0) で並進する基底のまわりの、速度の擾乱の線形の写像。
  - 一様な基底のまわりでは、質量の流束の擾乱の項は、質量と運動量の整合（(T3)）で打ち消し、**運動量の擾乱の式は、基底の質量の流束での
    輸送だけになる**【式：m'δu' + δm' U = m δu − Σ(𝓜 δû + δ𝓜 U)、δm' = −Σ δ𝓜】。力は無いので、体積率の擾乱は、速度に戻らない。
  - 基底は y に一様なので、y の Fourier モード exp(iκy) ごとに分かれる。状態は (u_i〔x の面〕, v_i〔y の面〕)、i = 1..N。
  - 1 ステップ = 輸送（成分ごと。x の向きの 1 回の掃過：`180_models.step` と同じ更新・同じ制限の形）→ 射影（新しい質量の計量で厳密）
      u：双対の制御体積（x の面が中心）。質量は両隣のセルの平均（"dual"）、質量の流束も両隣の面の流束の平均
      v：セルと同じ x の範囲の制御体積。質量はセルの質量、質量の流束はセルの面の流束
      射影：Π = I − M⁻¹ Dᴴ (D M⁻¹ Dᴴ)⁻¹ D、D(u, v)_i = (u_i − u_{i−1})/h + (2i sin(κh/2)/h) v_i、M = diag(m_u, m_v)
  - 量：n = 1〜256 の ‖M_n^{1/2} (Π_n A_n ⋯ Π_1 A_1 Π_0) M_0^{−1/2}‖₂ の最大（初めの擾乱は、発散の無い場に限る）。
        N = 64、C = 0.25、帯の位置 2 通り（0・0.3 h）、κ = 2π m_y、m_y ∈ {1, 2, 4, 8, 16, 32}、密度比 1・1e3・1e6
  - 再構成：donor（提供側の値：対照）、Fromm（いまの土台）、N3。制限の形：(iii-L)・(iv-L)（`180_models.py` と同じ線形の形）

期待（**実行の前に、このコミットに固定して push する**）
  (M0) 道具：射影なし・u だけの値が、`180_models.py` の (d) の "dual" の行と同じ（同じ関数を呼ぶ。**注（結果の後、品質保証の軽微）：
       `part_d` そのものは呼ばず、同じ部品 `masses`・`step` で同じ繰り返しを書き直したものと比べている：差 0 は、ほぼ作りから出る**。Fromm・N3 × (iii-L)・(iv-L) × 位置 2 通り × 密度比 3 通りで、相対 1e-10）
  (M1) donor + 射影：全ての κ・位置・密度比で、最大が 1 + 1e-9 以下（輸送は凸結合で質量のノルムの縮小、射影は質量の計量での直交射影）
  (M2) **Fromm・N3 + (iii-L) + 射影：κ についての最大が、どちらも、(d) の条件に当たる（密度比 1e6 の値が 1e3 の値の 2 倍以上）。**
       その比は 20〜40（√1000 = 31.6）。密度比 1e6 の値は 5 以上。射影なしの値（(M0)）より大きくはならない
       （読み：重い制御体積の速度の変化は、射影で消すには重い面を動かす必要があり、質量の計量で高くつくので、残る。ただし、横の波長が長い
         〔κ が小さい〕ほど 1 次元に近く、射影が多くを消す：κ が大きいほど、射影なしの値に近い）
  (M3) Fromm・N3 + (iv-L) + 射影：全ての κ・位置で、密度比 1e3・1e6 の値が、密度比 1 の値の 2 倍以内（当たらない）
読み（**値を見る前に固定**。B の判断の 4 の分かれ道）
  (M2) が、Fromm・N3 の両方で当たり（(d) の条件に当たる）、(M1) が当たり → 「**運動量でも、同じ機構が出る（模型）**」：B に上申する材料
      （現行・試作の両方の、高い密度比の頑健性の評価の前提に関わる）。(M3) が当たりなら、「界面をまたがない形で消える」も併せて言える
  Fromm・N3 の両方で、(iii-L) + 射影の値が、全ての κ で、密度比 1 の値の 2 倍以内 → 「**運動量では、出ない（模型）**」：(d) を輸送の候補の
      採否に使う根拠を見直す材料
  **それ以外（片方だけ、(M1) が外れる、など）→ 「確かめられない」**（値と、外れた行を書く）
限界   一様な並進のまわりの線形化。制限は線形の形。**（訂正：V-2・V-3 の試作の輸送は、提供側の値〔1 次〕で、補正も strict も無い：donor の行が、
       試作の形にあたる。design/319 の 17.6a 節の (5)）**界面は格子にそろう帯。1 回の掃過の形。
       粘性・力・斜めの並進は無い。ソルバーでは確かめていない。

結果（期待のコミット 8ff5601 の後）：(M0)〜(M3) は全て当たり。Fromm：κ の最大 1.000 / 5.29 / 165（比 31.2）、N3：1.000 / 4.26 / 132（比 30.9）。
  (iv-L)・donor は 1.000。固定した読み：「運動量でも、同じ機構が出る（模型）」。(M2) の理由に書いた「κ が小さいほど射影が多くを消す」は外れ
  （位置 0.3 h では、m_y = 1 が最大）。読みは design/180_r2_momentum_model.md。

実行：python design/checks/180_momentum_model.py        （numpy。数分）
"""

import importlib.util
import pathlib
import sys

import numpy as np


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


MO = _load("mo", "180_models.py")
TB = MO.TB
N, C, STEPS = 64, 0.25, 256
MY = (1, 2, 4, 8, 16, 32)
RATIOS = (1.0, 1e3, 1e6)


def cell_masses(n, ratio, a, b):
    """The v control volumes (the cells' x-range): the mass and the mass leaving through the right face."""
    h = 1.0 / n
    xf = np.arange(n + 1) * h
    return (TB.mass_in(xf[:-1], xf[1:], a, b, 1.0, 1.0 / ratio),
            TB.mass_in(xf[1:] - C * h, xf[1:], a, b, 1.0, 1.0 / ratio))


def transport(n, ratio, kind, lim, a, b):
    """(A_u, m_u', A_v, m_v') of one step for the band at [a, b)."""
    eye = np.eye(n)
    out = []
    for mm, fl in (MO.masses(n, ratio, C, "dual", a, b), cell_masses(n, ratio, a, b)):
        if kind == "donor":
            m1 = mm - fl + np.roll(fl, 1)
            A = np.column_stack([(mm * eye[:, j] - fl * eye[:, j] + np.roll(fl * eye[:, j], 1)) / m1 for j in range(n)])
        else:
            cols = [MO.step(eye[:, j], mm, fl, C, kind, lim, ratio) for j in range(n)]
            A, m1 = np.column_stack([c[0] for c in cols]), cols[0][1]
        out += [A, m1]
    return out


def projector(mu, mv, kappa):
    n = mu.size
    h = 1.0 / n
    Dx = (np.eye(n) - np.roll(np.eye(n), -1, axis=1)) / h         # (u_i − u_{i−1})/h : dual index i is the face x_{i+1}
    D = np.hstack([Dx, (2j * np.sin(kappa * h / 2.0) / h) * np.eye(n)])
    Mi = 1.0 / np.concatenate([mu, mv])
    S = (D * Mi[None, :]) @ D.conj().T
    return np.eye(2 * n) - (Mi[:, None] * D.conj().T) @ np.linalg.solve(S, D)


def growth(ratio, kind, lim, off, my_list=MY, project=True, only_u=False):
    """max over n of the mass-norm amplification, for each transverse mode (or without the projection)."""
    n, h = N, 1.0 / N
    a, b = (8 + off) * h, (24 + off) * h
    mu0 = MO.masses(n, ratio, C, "dual", a, b)[0]
    mv0 = cell_masses(n, ratio, a, b)[0]
    steps = []
    for _ in range(STEPS):
        steps.append(transport(n, ratio, kind, lim, a, b))
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    if not project:
        res = []
        for blk, m0 in ((0, mu0), (2, mv0)):
            P, worst = np.eye(n), 0.0
            for st in steps:
                P = st[blk] @ P
                worst = max(worst, np.linalg.norm(np.sqrt(st[blk + 1])[:, None] * P / np.sqrt(m0)[None, :], 2))
            res.append(worst)
        return res
    out = {}
    for my in my_list:
        kappa = 2 * np.pi * my
        m0 = np.concatenate([mu0, mv0])
        P = projector(mu0, mv0, kappa)
        worst = 0.0
        for Au, mu1, Av, mv1 in steps:
            T = np.zeros((2 * n, 2 * n), dtype=complex)
            T[:n, :n], T[n:, n:] = Au, Av
            P = projector(mu1, mv1, kappa) @ (T @ P)
            worst = max(worst, np.linalg.norm(np.sqrt(np.concatenate([mu1, mv1]))[:, None] * P / np.sqrt(m0)[None, :], 2))
        out[my] = worst
    return out


def main():
    ok = True

    def check(name, cond, text):
        nonlocal ok
        ok = ok and bool(cond)
        print("%s %s  %s" % (name, "当たり" if cond else "外れ", text), flush=True)

    # (M0) the tool: no projection, the u block = 180_models part (d), "dual"
    worst0 = 0.0
    ref = {}
    for kind in ("Fromm", "N3"):
        for lim in ("iiiL", "ivL"):
            for off in (0.0, 0.3):
                for ratio in RATIOS:
                    gu, gv = growth(ratio, kind, lim, off, project=False)
                    ref[(kind, lim, off, ratio)] = (gu, gv)
                    h = 1.0 / N
                    a, b = (8 + off) * h, (24 + off) * h
                    m0 = MO.masses(N, ratio, C, "dual", a, b)[0]
                    P, w = np.eye(N), 0.0
                    eye = np.eye(N)
                    for _ in range(STEPS):
                        mm, fl = MO.masses(N, ratio, C, "dual", a, b)
                        A = np.column_stack([MO.step(eye[:, j], mm, fl, C, kind, lim, ratio)[0] for j in range(N)])
                        P = A @ P
                        w = max(w, np.linalg.norm(np.sqrt(mm - fl + np.roll(fl, 1))[:, None] * P / np.sqrt(m0)[None, :], 2))
                        a, b = a + C * h, b + C * h
                        if a >= 1.0:
                            a, b = a - 1.0, b - 1.0
                    worst0 = max(worst0, abs(gu / w - 1.0))
                print("   射影なし %-5s %-4s 位置 %-3g  u：%s   v：%s" % (kind, lim, off,
                      " / ".join("%.3f" % ref[(kind, lim, off, r)][0] for r in RATIOS), " / ".join("%.3f" % ref[(kind, lim, off, r)][1] for r in RATIOS)), flush=True)
    check("(M0)", worst0 < 1e-10, "`180_models.py` の (d) との相対の差の最大 %.1e" % worst0)
    # (M1) donor + projection
    d = max(max(growth(r, "donor", None, off).values()) for r in RATIOS for off in (0.0, 0.3))
    check("(M1)", d <= 1 + 1e-9, "donor + 射影の最大 %.12f" % d)
    # (M2), (M3)
    tab = {}
    for kind in ("Fromm", "N3"):
        for lim in ("iiiL", "ivL"):
            for off in (0.0, 0.3):
                tab[(kind, lim, off)] = {r: growth(r, kind, lim, off) for r in RATIOS}
                print("   射影あり %-5s %-4s 位置 %-3g  " % (kind, lim, off) + "  ".join(
                    "m_y = %d：%s" % (my, " / ".join("%.3f" % tab[(kind, lim, off)][r][my] for r in RATIOS)) for my in MY), flush=True)
    m2 = {}
    for kind in ("Fromm", "N3"):
        g = {r: max(tab[(kind, "iiiL", off)][r][my] for off in (0.0, 0.3) for my in MY) for r in RATIOS}
        nopr = max(ref[(kind, "iiiL", off, 1e6)][q] for off in (0.0, 0.3) for q in (0, 1))
        m2[kind] = (g, g[1e6] / g[1e3], nopr)
    c2 = all(v[0][1e6] >= 2 * v[0][1e3] and 20 <= v[1] <= 40 and v[0][1e6] >= 5 and v[0][1e6] <= v[2] * (1 + 1e-9) for v in m2.values())
    check("(M2)", c2, "  ".join("%s：κ の最大 %.3f / %.3f / %.3f、比 %.1f、射影なし %.1f" % (k, v[0][1.0], v[0][1e3], v[0][1e6], v[1], v[2]) for k, v in m2.items()))
    c3 = all(tab[(kind, "ivL", off)][r][my] <= 2 * tab[(kind, "ivL", off)][1.0][my] for kind in ("Fromm", "N3") for off in (0.0, 0.3) for r in (1e3, 1e6) for my in MY)
    w3 = max(tab[(kind, "ivL", off)][r][my] / tab[(kind, "ivL", off)][1.0][my] for kind in ("Fromm", "N3") for off in (0.0, 0.3) for r in (1e3, 1e6) for my in MY)
    check("(M3)", c3, "(iv-L) + 射影：密度比 1 の値に対する倍率の最大 %.3f" % w3)
    hit = {k: v[0][1e6] >= 2 * v[0][1e3] or v[0][1e3] > 2 * v[0][1.0] or v[0][1e6] > 2 * v[0][1.0] for k, v in m2.items()}
    none = {k: all(tab[(k, "iiiL", off)][r][my] <= 2 * tab[(k, "iiiL", off)][1.0][my] for off in (0.0, 0.3) for r in (1e3, 1e6) for my in MY) for k in m2}
    if all(hit.values()) and d <= 1 + 1e-9 and c2:
        print("読み：運動量でも、同じ機構が出る（模型）")
    elif all(none.values()):
        print("読み：運動量では、出ない（模型）")
    else:
        print("読み：確かめられない（(d) の条件に当たるか：%s。(M2) の全ての条件：%s）" % (hit, c2))


# ---- `--y7`：V-3 の記録の行 Y7（design/319 の 17.6a 節の (5)）の予測の値を出す。実空間の 2 次元で、同じ輸送 + 射影を、初めの擾乱 1 つに
#      当てて、擾乱の運動エネルギー E' = ½ Σ m |u − U|² の時間の経過を出す。制限は、線形の形 (iii-L) と、**試作の輸送と同じ strict（非線形）**。
def _project2d(u, v, mu, mv):
    n = u.shape[0]
    h = 1.0 / n
    uh, vh = np.fft.fft(u, axis=1), np.fft.fft(v, axis=1)
    Dx = (np.eye(n) - np.roll(np.eye(n), -1, axis=1)) / h
    Mi = 1.0 / np.concatenate([mu, mv])
    for k in range(n):
        dy = (np.exp(2j * np.pi * k / n) - 1.0) / h
        D = np.hstack([Dx, dy * np.eye(n)])
        S = (D * Mi[None, :]) @ D.conj().T
        x = np.concatenate([uh[:, k], vh[:, k]])
        lam = np.linalg.lstsq(S, D @ x, rcond=None)[0] if k == 0 else np.linalg.solve(S, D @ x)
        x = x - Mi * (D.conj().T @ lam)
        uh[:, k], vh[:, k] = x[:n], x[n:]
    return np.real(np.fft.ifft(uh, axis=1)), np.real(np.fft.ifft(vh, axis=1))


def y7_run(ratio, off, kind, lim, ic, eps=1e-6, periods=4, my=4, mx=4, n=N):
    h = 1.0 / n
    a, b = (8 + off) * h, (24 + off) * h
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    if ic == "L":                                   # one node column in the light phase, one cell ahead of the front interface
        psi = np.where(I == 25, 1.0, 0.0) * np.cos(2 * np.pi * my * J / n) * eps / (2 * np.pi * my)
    else:                                           # "S": smooth across both phases
        psi = np.cos(2 * np.pi * mx * I / n) * np.cos(2 * np.pi * my * J / n) * eps / (2 * np.pi * my)
    uf = (np.roll(psi, -1, 1) - psi) / h            # x-face i, row j
    v = -(np.roll(psi, -1, 0) - psi) / h            # cell i, y-face j
    u = 1.0 + np.roll(uf, -1, 0)                    # dual index d is the face x_{d+1}; the base U = 1
    mu, mv = MO.masses(n, ratio, C, "dual", a, b)[0], cell_masses(n, ratio, a, b)[0]
    energy = lambda u, v, mu, mv: 0.5 * float((mu[:, None] * (u - 1.0) ** 2).sum() + (mv[:, None] * v ** 2).sum())
    e0, m0 = energy(u, v, mu, mv), max(np.abs(u - 1.0).max(), np.abs(v).max())
    p0 = float((mu[:, None] * (u - 1.0)).sum())
    hist, mx_norm, dmom, div = [], 0.0, 0.0, 0.0
    for step_no in range(periods * STEPS):
        for comp, (mm, fl) in enumerate((MO.masses(n, ratio, C, "dual", a, b), cell_masses(n, ratio, a, b))):
            f = u if comp == 0 else v
            m1 = mm - fl + np.roll(fl, 1)
            for j in range(n):
                w = f[:, j]
                if kind == "donor":
                    f[:, j] = (mm * w - fl * w + np.roll(fl * w, 1)) / m1
                else:
                    f[:, j] = MO.step(w, mm, fl, C, kind, lim, ratio)[0]
            if comp == 0:
                mu = m1
            else:
                mv = m1
        u, v = _project2d(u, v, mu, mv)
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
        hist.append(energy(u, v, mu, mv) / e0)
        mx_norm = max(mx_norm, max(np.abs(u - 1.0).max(), np.abs(v).max()) / m0)
        dmom = max(dmom, abs(float((mu[:, None] * (u - 1.0)).sum()) - p0))
    d = (np.roll(u, 0, 0) - np.roll(u, 1, 0)) / h + (np.roll(v, -1, 1) - v) / h
    hist = np.array(hist)
    P = [float(hist[q * STEPS:(q + 1) * STEPS].max()) for q in range(periods)]
    return dict(P=P, r_max=float(hist.max()), t_max=int(hist.argmax()) + 1, r_end=float(hist[-1]), max_norm=mx_norm,
                dmom=dmom / (float(mu.sum()) * n), div=float(np.abs(d).max()))


def _y7_job(a):
    return a, y7_run(*a[:5], eps=a[5])


def y7(workers=16):
    from concurrent.futures import ProcessPoolExecutor
    print("Y7 の予測の値：N = %d、C = %.2f、帯 [8h, 24h) + 位置、4 周期（%d ステップ）。E'(t)/E'(0) の周期ごとの最大 P_1..P_4、最大と時刻、終わりの値、最大のノルムの倍率" % (N, C, 4 * STEPS))
    jobs = [(ratio, off, kind, lim, ic, 1e-6) for ic in ("L", "S") for ratio in (1e3, 1e6) for off in (0.0, 0.3)
            for kind, lim in (("donor", None), ("Fromm", "iiiL"), ("Fromm", "ii"), ("Fromm", "ivL"))]
    jobs += [(1e3, 0.0, "Fromm", "ii", "S", 1e-5), (1e3, 0.0, "Fromm", "ii", "L", 1e-5)]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(_y7_job, jobs, chunksize=1))
    for a in jobs[:-2]:
        ratio, off, kind, lim, ic, _ = a
        r = res[a]
        print("  擾乱 %s 密度比 %-5g 位置 %-3g %-5s %-4s  P = %s  最大 %.4g（%d ステップ目） 終わり %.4g  最大のノルム × %.3f  総運動量の変化 %.1e  発散 %.1e" % (
            ic, ratio, off, kind, lim or "-", " ".join("%.4g" % x for x in r["P"]), r["r_max"], r["t_max"], r["r_end"], r["max_norm"], r["dmom"], r["div"]), flush=True)
    for ic in ("S", "L"):
        print("  strict の線形性（擾乱 %s、密度比 1e3、位置 0）：ε = 1e-6 と 1e-5 の最大の比 %.6f" % (
            ic, res[(1e3, 0.0, "Fromm", "ii", ic, 1e-5)]["r_max"] / res[(1e3, 0.0, "Fromm", "ii", ic, 1e-6)]["r_max"]))


if __name__ == "__main__":
    if "--y7" in sys.argv:
        y7()
        sys.exit(0)
    if "--smoke" in sys.argv:                      # the control only (donor, density ratio 1): says nothing about (M2), (M3)
        print(growth(1.0, "donor", None, 0.0, my_list=(4,)))
        sys.exit(0)
    main()
