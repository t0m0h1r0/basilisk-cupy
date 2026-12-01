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
限界   一様な並進のまわりの線形化。制限は線形の形（V-2 の試作の strict そのものではない）。界面は格子にそろう帯。1 回の掃過の形。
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


if __name__ == "__main__":
    if "--smoke" in sys.argv:                      # the control only (donor, density ratio 1): says nothing about (M2), (M3)
        print(growth(1.0, "donor", None, 0.0, my_list=(4,)))
        sys.exit(0)
    main()
