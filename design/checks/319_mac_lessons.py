"""design/319 の F 節の確認：旧い統一型の MAC–PCCD の失敗の機構（ノート104〜110）が、固定 MAC（候補 1）に現れるか。
小さい行列だけ（ソルバーも、旧い方式のコードも動かさない）。

予測（実行の前に固定。外れたら、どちらが違うかを F 節に書く）
  (X1) 偽の零空間：L = D_0 M^{-1} D_0^T の零空間は、密度比 1e3・1e6 の乱数の配置でも、定数の 1 次元だけ。
       対角でスケールした L の、0 でない最小の固有値は、密度比に依らない下限を持つ（密度比 1 の値の 1/10 以上）。
  (X2) 運動量の変換：候補 1 は P = M（対角）で、Q = M^{-1/2} P M^{-1/2} = I。
       面の平均の速度 ū と、双対の制御体積の質量平均の速度 ũ を区別して、ũ = (I + N) ū（N は質量の重心のずれ d による 1 次の補正、
       N_{j,j±1} = ± d_j / 2h）を入れると、(I + N)^{-1} の最大ノルムは 2 以下だが、
       質量で加重したエネルギーでの増幅 ‖M^{1/2} (I + N)^{-1} M^{-1/2}‖_2 は、密度比 r とともに √r の程度で増える
       （密度比 1e3 → 1e6 の傾き 0.4〜0.6）。
  (X4) 高次の計量 M_H = M_0^{1/2} H_4 M_0^{1/2}（1 次元、密度の跳びが格子の面の上）：
       (a) (M_H, M_0) の一般化固有値は、密度比に依らず [2/3, 1]。
       (b) M_H 1 ≠ M_0 1：軽い相の側の、跳びの隣の面で、相対の差が √r の程度（密度比 1e6 で 10 以上）。
       (c) 圧力勾配による加速度 a_H = M_H^{-1} g の、軽い相の側の誤差は、格子を細かくしても減らず、√r の程度で増える
           （密度比 1e3 で相対 1 以上、1e6 で 30 以上）。密度比 1 では 4 次。
       (d) 総運動量：Σ M_0 a_H は、密度比 1 では丸め、密度比 1e3 では Σ|g| の 1e-3 以上。
       対照：H_4^{-1} を低次の加速度 M_0^{-1} g に掛ける形（M_0 H_4 にあたる。対称でない）は、(c) の誤差が密度比とともに増えない。

実行の後に足したもの（予測の照合のため。記録は F 節）
  (X1) の後半の予測は外れた（最小の固有値は 1/r に比例）。原因の候補「軽い相の連結な領域ごとに、圧力の水準がほぼ自由になる」を、
       小さい固有値の数で確かめる（関数 islands）。最初に置いた「= 軽い相の連結な領域の数」は 0 / 24 で外れた。
       1 セルだけの領域は小さい固有値を作らず（その面は全て重い側の質量）、厳密な零ベクトルが 1 つ分を占めるので、
       「2 セル以上の領域の数 − 1」と比べる。
  (X4) の最初の実行は、加速度 a = 2 + sin(2 pi x) の傾きが界面（x = 1/4・3/4）でちょうど 0 になる、退化した配置だった。
       位相をずらした a = 2 + sin(2 pi x + 1) に替えた（界面の面の 1 次の誤差が見える）。

  (X5)（監修の反例を受けて足した。関数 cut_face）界面が格子に平行で、接線の成分の面（x の面）を y = s で切る。下が重い相。
       層の流れ（応力 τ が一定、速度は界面で連続、勾配は 1/μ に比例）の、面の中心の点の値 (i)、面の平均 (ii)、
       双対の制御体積の質量平均 (iv) の差を、式で出す（h = 1、τ/μ_1 = 1 の単位）。予測ではなく、反例の再現と大きさの記録。

実行：python design/checks/319_mac_lessons.py        （numpy。数秒）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("mac_projection", pathlib.Path(__file__).with_name("319_mac_projection.py"))
_mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mp)


def null_space(n, periodic, ratio, seed):
    """(dimension of the null space of L, smallest non-zero eigenvalue of the diagonally scaled L)."""
    D, m, nx, h, rho = _mp.mac(n, periodic, np.random.default_rng(seed), ratio=ratio)
    L = (D / m) @ D.T
    d = np.sqrt(np.diag(L))
    ev = np.linalg.eigvalsh(L / d[:, None] / d[None, :])
    return int((ev < 1e-10).sum()), float(ev[ev >= 1e-10].min())


def islands(n, periodic, ratio, seed):
    """(number of eigenvalues of the scaled L between the null one and 30 / ratio, number of connected light regions,
    number of those with two cells or more)."""
    D, m, nx, h, rho = _mp.mac(n, periodic, np.random.default_rng(seed), ratio=ratio)
    L = (D / m) @ D.T
    d = np.sqrt(np.diag(L))
    ev = np.linalg.eigvalsh(L / d[:, None] / d[None, :])
    small = int(((ev >= 1e-10) & (ev < 30.0 / ratio)).sum())
    light = np.asarray(rho).reshape(n, n) < 0.5
    seen, count, big = np.zeros((n, n), bool), 0, 0
    for i0 in range(n):
        for j0 in range(n):
            if light[i0, j0] and not seen[i0, j0]:
                count += 1
                stack = [(i0, j0)]
                seen[i0, j0] = True
                size = 0
                while stack:
                    i, j = stack.pop()
                    size += 1
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        a, b = i + di, j + dj
                        if periodic:
                            a, b = a % n, b % n
                        elif not (0 <= a < n and 0 <= b < n):
                            continue
                        if light[a, b] and not seen[a, b]:
                            seen[a, b] = True
                            stack.append((a, b))
                big += size >= 2
    return small, count, big


def transform(n, ratio, pos):
    """1-D, periodic, a heavy slab from `pos` to `pos + n / 2 + 0.37` (in cells): the dual volumes of the faces,
    their geometric masses and mass centroids; N from the centroid shifts. Returns the two norms of (X2)."""
    h = 1.0
    a, b = pos, pos + n / 2 + 0.37
    m, d = np.zeros(n), np.zeros(n)
    for j in range(n):
        lo, hi = j - 0.5, j + 0.5                                    # the dual volume of face j (position j h)
        seg = []
        for s in (-n, 0, n):                                         # periodic images of the slab
            l, r = max(lo, a + s), min(hi, b + s)
            if r > l:
                seg.append((l, r))
        mh = sum(r - l for l, r in seg)
        mom_h = sum(0.5 * (r * r - l * l) for l, r in seg)
        m[j] = mh + (h - mh) / ratio
        mom = mom_h + (0.5 * (hi * hi - lo * lo) - mom_h) / ratio
        d[j] = mom / m[j] - j
    N = np.zeros((n, n))
    for j in range(n):
        N[j, (j + 1) % n] += d[j] / (2 * h)
        N[j, (j - 1) % n] -= d[j] / (2 * h)
    inv = np.linalg.inv(np.eye(n) + N)
    s = np.sqrt(m)
    return float(np.abs(inv).sum(axis=1).max()), float(np.linalg.norm(s[:, None] * inv / s[None, :], 2)), float(np.abs(d).max())


def cut_face(s, ratio, mu_ratio):
    """((ii) - (i), (iv) - (i)) for the layered profile u = g1 (y - s) below y = s, g2 (y - s) above, g_k = 1 / mu_k,
    on the face [-1/2, 1/2]; heavy phase (rho 1, mu 1) below, light (1 / ratio, 1 / mu_ratio) above."""
    g1, g2, r2 = 1.0, mu_ratio, 1.0 / ratio
    a, b = s + 0.5, 0.5 - s                                          # the lengths of the two phases on the face
    point = -g1 * s if s > 0 else -g2 * s
    mean = -g1 * a * a / 2 + g2 * b * b / 2
    mass = (-g1 * a * a / 2 + r2 * g2 * b * b / 2) / (a + r2 * b)
    return mean - point, mass - point


def high_order_metric(n, ratio):
    """1-D, periodic, the density jumps on grid faces (heavy cells n/4 .. 3n/4 - 1). The acceleration a(x) = 2 + sin(2 pi x)
    is smooth, p' = -rho a; cell averages of p by exact integration; faces at x_j = j h (between cells j - 1 and j)."""
    h = 1.0 / n
    rho = np.where((np.arange(n) >= n // 4) & (np.arange(n) < 3 * n // 4), 1.0, 1.0 / ratio)
    xf = np.arange(n) * h
    acc = lambda x: 2.0 + np.sin(2 * np.pi * x + 1.0)                # noqa: E731  (a' != 0 at the interfaces)
    # g_j = -(pbar_j - pbar_{j-1}) = (1/h) int_{x_j - h}^{x_j + h} rho(x) a(x) w(x) dx with the hat weight: by quadrature
    q, wq = np.polynomial.legendre.leggauss(8)
    g = np.zeros(n)
    for j in range(n):
        for side, cell in ((-1, (j - 1) % n), (1, j)):
            x = xf[j] + side * h * 0.5 * (q + 1.0)                   # from the face to the far end of the cell
            wgt = (1.0 - 0.5 * (q + 1.0)) * 0.5 * h * wq             # hat weight (h - |x - x_j|) / h
            g[j] += rho[cell] * (acc(x) * wgt).sum()
    m0 = 0.5 * (rho + np.roll(rho, 1)) * h
    H = np.eye(n) * (1 - 2.0 / 12) + (np.roll(np.eye(n), 1, axis=1) + np.roll(np.eye(n), -1, axis=1)) / 12
    s = np.sqrt(m0)
    MH = s[:, None] * H * s[None, :]
    ev = np.linalg.eigvalsh(H)
    exact = acc(xf)
    a0 = g / m0
    aH = np.linalg.solve(MH, g)
    aN = np.linalg.solve(H, a0)                                      # the non-symmetric form M_0 H
    light = np.roll(rho, 1) + rho < 1.5 * 2 / ratio if ratio > 1 else np.ones(n, bool)   # faces with light cells on both sides
    rel = lambda a: float(np.abs((a - exact) / exact)[light].max())  # noqa: E731
    ones_defect = float(np.abs((MH @ np.ones(n) - m0) / m0)[light].max())
    mom = float(abs((m0 * aH).sum() - g.sum()) / np.abs(g).sum())
    return dict(ev=(float(ev.min()), float(ev.max())), low=rel(a0), sym=rel(aH), nonsym=rel(aN), ones=ones_defect, mom=mom)


if __name__ == "__main__":
    print("(X1) L = D_0 M^{-1} D_0^T の零空間の次元と、対角でスケールした L の 0 でない最小の固有値")
    base = {}
    for periodic in (True, False):
        for ratio in (1.0, 1e3, 1e6):
            r = [null_space(n, periodic, ratio, seed) for n in (6, 8) for seed in (0, 1, 2)]
            dim, lam = max(x[0] for x in r), min(x[1] for x in r)
            base.setdefault(periodic, lam)
            print("   %s 密度比 %-6g 零空間 %d、最小の固有値 %.3e（密度比 1 の %.2f 倍）" % ("周期" if periodic else "壁  ", ratio, dim, lam, lam / base[periodic]))
            assert dim == 1
    pairs = [islands(n, periodic, 1e6, seed) for n in (6, 8) for periodic in (True, False) for seed in range(6)]
    print("   密度比 1e6、24 配置：小さい固有値（30/r 未満）の数が、軽い相の連結な領域の数と一致 %d / %d。"
          "「2 セル以上の軽い相の連結な領域の数 − 1」と一致 %d / %d"
          % (sum(a == b for a, b, c in pairs), len(pairs), sum(a == max(c - 1, 0) for a, b, c in pairs), len(pairs)))
    print("\n(X2) ũ = (I + N) ū の逆（1 次元、N = 32、界面の位置 20 通りの最大）")
    x2 = {}
    for ratio in (1.0, 1e3, 1e6):
        r = [transform(32, ratio, 4 + k / 20.0) for k in range(20)]
        x2[ratio] = (max(x[0] for x in r), max(x[1] for x in r), max(x[2] for x in r))
        print("   密度比 %-6g ‖(I+N)^-1‖_∞ %.3f   ‖M^1/2 (I+N)^-1 M^-1/2‖_2 %.3e   重心のずれの最大 %.3f h" % ((ratio,) + x2[ratio]))
    slope = np.log10(x2[1e6][1] / x2[1e3][1]) / 3
    print("   密度比 1e3 → 1e6 の傾き %.2f" % slope)
    print("\n(X4) M_H = M_0^{1/2} H_4 M_0^{1/2}（1 次元、密度の跳びが格子の面の上）。誤差は、両側が軽い相の面での最大（相対）")
    x4 = {}
    for ratio in (1.0, 1e3, 1e6):
        for n in (32, 64, 128):
            x4[(ratio, n)] = r = high_order_metric(n, ratio)
            print("   密度比 %-6g N %-4d 固有値 [%.3f, %.3f]  加速度の誤差：低次 %.2e  M_H（対称）%.2e  M_0 H（非対称）%.2e   |M_H 1 − M_0 1|/M_0 1 %.2e   総運動量 %.2e"
                  % (ratio, n, r["ev"][0], r["ev"][1], r["low"], r["sym"], r["nonsym"], r["ones"], r["mom"]))
    print("\n(X5) 切られた面の 3 つの量（層の流れ。単位は h × 重い相の側の速度の勾配）")
    c = cut_face(0.2, 1e3, 1.0)
    print("   監修の反例（一様なせん断、密度比 1000、s = 0.2 h）：面の平均 − 中心 %.4f、質量平均 − 中心 %.4f" % c)
    assert abs(c[0]) < 1e-14 and abs(c[1] + 0.1498) < 1e-4
    for ratio, mu_ratio in ((1e3, 1.0), (1e3, 55.0), (1.0, 55.0)):
        sc = [cut_face(x, ratio, mu_ratio) for x in np.linspace(-0.49, 0.49, 99)]
        g = max(1.0, mu_ratio)                                       # the larger of the two velocity gradients
        print("   密度比 %-5g 粘度比 %-3g：s を走査した最大（h × 大きい方の勾配の単位）  |面の平均 − 中心| %.3f   |質量平均 − 中心| %.3f   |質量平均 − 面の平均| %.3f"
              % (ratio, mu_ratio, max(abs(x[0]) for x in sc) / g, max(abs(x[1]) for x in sc) / g, max(abs(x[1] - x[0]) for x in sc) / g))
    print("ok（予測との照合は F 節）")
