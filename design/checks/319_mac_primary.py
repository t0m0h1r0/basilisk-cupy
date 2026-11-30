"""design/319 の M 節の確認：保存量を主の状態とする形（主の候補）。状態は、固定の双対の制御体積の質量 m_f と運動量 P_f。
q = M^{-1} P（質量平均の速度）、面の平均の法線の速度 u = T q、B = D_0 T、G_A = −M^{-1} B^T W、L = B G_A、
射影 Π = I − M^{-1} B^T (B M^{-1} B^T)^+ B。小さい行列だけ（ソルバーは動かさない）。

予測（実行の前に固定。外れたら、どちらが違うかを M 節に書く）
  (M1) T が、面の法線の方向の格子の線に沿って働き、行の和が 1（定数を再現）で、可逆なら、どんな T・どんな質量（密度比 1e3 の乱数）でも：
       B Π = 0、Π² = Π、Π^T M = M Π、エネルギーは増えない、圧力の仕事 q^T M G_A p = −(B q)^T W p、L の零空間は定数だけ、
       周期の方向の、格子の線ごとの総運動量が、圧力の段で変わらない（全て丸め）。T の逆は、どこにも使わない。
       反例 (c1)：行の和が 1 でない T では、総運動量が変わる（相対 1e-3 以上）。
       反例 (c2)：特異な T（法線の方向の 2 点の平均、周期、N が偶数）では、L の零空間が 2 次元以上になる。
  (M2) 漏れ（1 次元、密度の跳びが格子の面の上、密度比 r）：T_4 = I − δ²/24 を跳びをまたいで掛けると、
       (T M^{-1} T^T, M^{-1}) の一般化固有値の最大が r に比例して増える（1e3 → 1e6 の傾き 0.8〜1.0、r = 1e3 で 2 以上）。
       厳密な圧力から作った加速度 M^{-1} T^T g の、軽い相の側の相対の誤差は r/48 の程度（3 倍以内）。
       T を相ごとの区間に切る（3 点が同じ純粋な相の面だけ T_4、ほかは恒等）と、固有値は r に依らず [0.69, 1.37] の中、
       軽い相の側の誤差は r に依らない（r = 1e3 と 1e6 で 1.5 倍以内）。
  (M3) 単相・周期・一様（1 次元）：射影の対 (T, T^T) で作る圧力の加速度 T G_0 p̄ は、双対の平均の圧力勾配に対して、
       T = I で 2 次、T_4 で 4 次、T_6 = I − δ²/24 + (3/640) δ⁴ で 6 次。u = T q は、面の値に対して同じ次数。

  (M4)（(M1)〜(M3) の実行の後に足した試験。予測は、この試験の実行の前に固定）界面を含む双対の制御体積での 1 次のずれ
       （F.4 節：ũ − ū = d·∇u_n）を、T に取り込む形 T = I − N（N_{j,j±1} = ± d_j/2h、d は質量の重心のずれ。1 次元、界面の位置 20 通り）。
       予測：行の和は 1 だが、(T M^{-1} T^T, M^{-1}) の一般化固有値の最大が r に比例して増える（1e3 → 1e6 の傾き 0.8〜1.0、
       r = 1e3 で 10 以上）。すなわち、界面の面の 1 次を T で消そうとすると、(M2) と同じ漏れになる。

実行の後に足したもの（予測は固定していない。記録は M 節）
  (M2) の「行だけで切る」形は、予測（固有値・r に依らない）は当たったが、軽い相の側に 4.4e-2 の、格子に依らない誤差が残った。
       行を恒等に替えると T^T の列の和が 1 でなくなるためと見て、対称な閉じ方（T = I + (1/24) × 区間の中の隣どうしの差の二乗和の行列：
       行の和も列の和も 1）と、T = I（対照）を足した。

実行：python design/checks/319_mac_primary.py        （numpy。数秒）
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("mac_projection", pathlib.Path(__file__).with_name("319_mac_projection.py"))
_mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mp)


def lines(n, periodic):
    """For every unknown face: (previous, next) faces along its normal line (None at a wall), in _mp.mac's numbering."""
    xf = [(i, j) for i in (range(n) if periodic else range(1, n)) for j in range(n)]
    yf = [(i, j) for i in range(n) for j in (range(n) if periodic else range(1, n))]
    ix = {f: k for k, f in enumerate(xf)}
    iy = {f: k + len(xf) for k, f in enumerate(yf)}
    nb = []
    for (i, j) in xf:
        nb.append((ix.get(((i - 1) % n, j) if periodic else (i - 1, j)), ix.get(((i + 1) % n, j) if periodic else (i + 1, j))))
    for (i, j) in yf:
        nb.append((iy.get((i, (j - 1) % n) if periodic else (i, j - 1)), iy.get((i, (j + 1) % n) if periodic else (i, j + 1))))
    return nb, len(xf)


def transform(nb, coef):
    """T = I + coef_f (e_prev − 2 e_f + e_next) on the faces with both neighbours; rows sum to 1."""
    nf = len(nb)
    T = np.eye(nf)
    for f, (a, b) in enumerate(nb):
        if a is not None and b is not None:
            T[f, f] -= 2 * coef[f]
            T[f, a] += coef[f]
            T[f, b] += coef[f]
    return T


def properties(n, periodic, seed, kind="random"):
    rng = np.random.default_rng(seed)
    D, m, nx, h, rho = _mp.mac(n, periodic, rng)
    nf = len(m)
    nb, _ = lines(n, periodic)
    if kind == "random":
        T = transform(nb, rng.uniform(-0.05, 0.05, nf))
    elif kind == "scaled":
        T = transform(nb, rng.uniform(-0.05, 0.05, nf)) * (1.0 + 0.2 * rng.random(nf))[:, None]
    else:                                                      # the two-point average along the normal line
        T = np.zeros((nf, nf))
        for f, (a, b) in enumerate(nb):
            T[f, f], T[f, b] = 0.5, 0.5
    B = D @ T
    W = h * h
    S = (B / m) @ B.T
    ev = np.linalg.eigvalsh(S)
    null = int((ev < 1e-10 * ev[-1]).sum())
    Pi = np.eye(nf) - (B.T / m[:, None]) @ np.linalg.pinv(S, rcond=1e-10) @ B
    q = rng.standard_normal(nf)
    p = rng.standard_normal(n * n)
    GA = -(B.T * W) / m[:, None]
    out = {"B Π": np.abs(B @ Pi).max() / np.abs(B).max(), "Π² − Π": np.abs(Pi @ Pi - Pi).max(),
           "Π^T M − M Π": np.abs(Pi.T * m - m[:, None] * Pi).max() / m.max(),
           "エネルギーの比 − 1（負なら減る）": (m * (Pi @ q) ** 2).sum() / (m * q * q).sum() - 1.0,
           "圧力の仕事": abs((m * q) @ (GA @ p) + (B @ q) @ (W * p)) / np.abs(W * p).sum(),
           "L の零空間の次元": float(null)}
    dP = m * (Pi @ q - q)
    if periodic:
        worst = 0.0
        for f0 in range(nf):                                   # every line: follow the "next" links
            line, f = [f0], nb[f0][1]
            while f != f0:
                line.append(f)
                f = nb[f][1]
            worst = max(worst, abs(dP[line].sum()) / np.abs(dP[line]).sum())
        out["線ごとの総運動量の変化"] = worst
    return out


def leak(n, ratio, cut):
    """1-D periodic, heavy cells n/4 .. 3n/4 − 1 (jumps on faces). Returns (max, min generalised eigenvalue of
    (T M^-1 T^T, M^-1), relative error of the acceleration M^-1 T^T g on the faces between two light cells)."""
    h = 1.0 / n
    rho = np.where((np.arange(n) >= n // 4) & (np.arange(n) < 3 * n // 4), 1.0, 1.0 / ratio)
    m = 0.5 * (rho + np.roll(rho, 1)) * h                      # face j between cells j − 1 and j
    pure = np.roll(rho, 1) == rho
    T = np.eye(n)
    for j in range(n):
        if cut in ("identity", "sym"):
            break
        ok = (pure[j] and pure[(j - 1) % n] and pure[(j + 1) % n] and m[(j - 1) % n] == m[j] == m[(j + 1) % n]) if cut else True
        if ok:
            T[j, j] += 2.0 / 24
            T[j, (j - 1) % n] -= 1.0 / 24
            T[j, (j + 1) % n] -= 1.0 / 24
    if cut == "sym":                                           # I + (1/24) x the graph Laplacian of the in-phase neighbour pairs
        for j in range(n):
            k = (j + 1) % n
            if pure[j] and pure[k] and m[j] == m[k]:
                T[j, j] += 1.0 / 24
                T[k, k] += 1.0 / 24
                T[j, k] -= 1.0 / 24
                T[k, j] -= 1.0 / 24
    s = np.sqrt(m)
    ev = np.linalg.svd(s[:, None] * T / s[None, :], compute_uv=False) ** 2
    # the exact pressure force of a smooth acceleration a(x): the dual-averaged momentum equation m q' = T^T g is exact when
    # T^T g equals the mass-weighted dual average of rho a; g from the cell averages of p (p' = −rho a), by quadrature
    acc = lambda x: 2.0 + np.sin(2 * np.pi * x + 1.0)          # noqa: E731
    xq, wq = np.polynomial.legendre.leggauss(8)
    xf = np.arange(n) * h
    g, target = np.zeros(n), np.zeros(n)
    for j in range(n):
        for side, cell in ((-1, (j - 1) % n), (1, j)):
            x = xf[j] + side * h * 0.5 * (xq + 1.0)
            g[j] += rho[cell] * (acc(x) * (1.0 - 0.5 * (xq + 1.0)) * 0.5 * h * wq).sum()
            x2 = xf[j] + side * 0.5 * h * 0.5 * (xq + 1.0)     # the dual volume: half a cell on each side
            target[j] += rho[cell] * (acc(x2) * 0.25 * h * wq).sum()
    a, exact = (T.T @ g) / m, target / m
    light = np.roll(rho, 1) + rho < 1.5 * 2 / ratio if ratio > 1 else np.ones(n, bool)
    return float(ev.max()), float(ev.min()), float(np.abs((a - exact) / exact)[light].max())


def centroid(n, ratio, pos):
    """1-D periodic, a heavy slab from pos to pos + n / 2 + 0.37 (in cells); geometric dual masses and centroid shifts d;
    T = I − N. Returns the largest generalised eigenvalue of (T M^-1 T^T, M^-1) and the largest |column sum − 1| of T."""
    a, b = pos, pos + n / 2 + 0.37
    m, d = np.zeros(n), np.zeros(n)
    for j in range(n):
        lo, hi = j - 0.5, j + 0.5
        seg = [(max(lo, a + s0), min(hi, b + s0)) for s0 in (-n, 0, n) if min(hi, b + s0) > max(lo, a + s0)]
        mh = sum(r - l for l, r in seg)
        mom = sum(0.5 * (r * r - l * l) for l, r in seg)
        m[j] = mh + (1.0 - mh) / ratio
        d[j] = (mom + (0.5 * (hi * hi - lo * lo) - mom) / ratio) / m[j] - j
    T = np.eye(n)
    for j in range(n):
        T[j, (j + 1) % n] -= d[j] / 2
        T[j, (j - 1) % n] += d[j] / 2
    s = np.sqrt(m)
    return float(np.linalg.svd(s[:, None] * T / s[None, :], compute_uv=False).max() ** 2), float(np.abs(T.sum(axis=0) - 1).max())


def single_phase(n, kind):
    """1-D periodic, uniform density: errors of T G_0 pbar against the dual average of p', and of T q against the face value."""
    h = 1.0 / n
    x = np.arange(n) * h                                       # faces
    k = 2 * np.pi * 3
    box = np.sin(k * h / 2) / (k * h / 2)                      # the symbol of the average over a width h
    d2 = lambda v: np.roll(v, -1) - 2 * v + np.roll(v, 1)      # noqa: E731
    T = {"I": lambda v: v, "T4": lambda v: v - d2(v) / 24, "T6": lambda v: v - d2(v) / 24 + 3 * d2(d2(v)) / 640}[kind]
    pbar = lambda xc: np.sin(k * xc) * box                     # noqa: E731  cell averages of sin(k x)
    G0 = (pbar(x + h / 2) - pbar(x - h / 2)) / h
    e1 = np.abs(T(G0) - k * np.cos(k * x) * box).max() / k     # the dual average of p'
    q = np.cos(k * x) * box                                    # dual averages of u = cos(k x)
    e2 = np.abs(T(q) - np.cos(k * x)).max()
    return float(e1), float(e2)


if __name__ == "__main__":
    print("(M1) 一般の T（行の和が 1、法線の方向の線に沿う、係数は乱数）での射影の性質（n = 8、密度比 1e3 の乱数、各 3 配置の最大）")
    for periodic in (True, False):
        worst = {}
        for seed in range(3):
            for k_, v in properties(8, periodic, seed).items():
                worst[k_] = max(worst.get(k_, -np.inf), v)
        print("   " + ("周期" if periodic else "壁  ") + "：" + "、".join("%s %.1e" % kv for kv in worst.items()))
    c1 = max(properties(8, True, s, "scaled")["線ごとの総運動量の変化"] for s in range(3))
    c2 = min(properties(8, True, s, "average")["L の零空間の次元"] for s in range(3))
    print("   反例 (c1) 行の和が 1 でない T：線ごとの総運動量の変化 %.1e。反例 (c2) 2 点の平均の T：L の零空間の次元 %d" % (c1, c2))
    print("(M2) 漏れ（1 次元、N = 64、密度の跳びが面の上）")
    names = {False: "T_4 を跳びをまたいで", True: "T_4 を行だけで切る", "sym": "T_4 を対称に切る", "identity": "T = I（対照）"}
    for cut in (False, True, "sym", "identity"):
        for ratio in (1.0, 1e3, 1e6):
            r = leak(64, ratio, cut)
            print("   %-22s 密度比 %-6g (T M^-1 T^T, M^-1) の固有値 [%.3f, %.3e]   軽い相の側の加速度の誤差（相対）%.2e"
                  % (names[cut], ratio, r[1], r[0], r[2]))
    e = [[leak(nn, 1e3, cut)[2] for nn in (32, 64, 128)] for cut in ("sym", "identity", True)]
    print("   密度比 1e3、N = 32・64・128 の軽い相の側の誤差：対称に切る %s、T = I %s、行だけで切る %s"
          % tuple(" ".join("%.1e" % x for x in row) for row in e))
    r0 = [leak(64, ratio, False) for ratio in (1e3, 1e6)]
    print("   跳びをまたぐ場合：最大の固有値の傾き（1e3 → 1e6）%.2f、誤差 ÷ (r/48)：%.2f・%.2f"
          % (np.log10(r0[1][0] / r0[0][0]) / 3, r0[0][2] / (1e3 / 48), r0[1][2] / (1e6 / 48)))
    c = {ratio: [centroid(32, ratio, 4 + k_ / 20.0) for k_ in range(20)] for ratio in (1.0, 1e3, 1e6)}
    lam = {ratio: max(x[0] for x in v) for ratio, v in c.items()}
    print("(M4) T = I − N（界面の面の 1 次のずれを T に取り込む形。1 次元、N = 32、界面の位置 20 通りの最大）")
    print("   (T M^-1 T^T, M^-1) の最大の固有値：密度比 1・1e3・1e6 で %.3f・%.3e・%.3e（傾き %.2f）。列の和 − 1 の最大 %.2f"
          % (lam[1.0], lam[1e3], lam[1e6], np.log10(lam[1e6] / lam[1e3]) / 3, max(x[1] for x in c[1e3])))
    print("(M3) 単相・周期・一様（1 次元、波数 3）。誤差（N = 16・32・64）と次数")
    for kind in ("I", "T4", "T6"):
        e = [single_phase(n, kind) for n in (16, 32, 64)]
        print("   %-3s 圧力の加速度 %s（次数 %.2f）   面の値 %s（次数 %.2f）"
              % (kind, " ".join("%.1e" % x[0] for x in e), np.log2(e[1][0] / e[2][0]),
                 " ".join("%.1e" % x[1] for x in e), np.log2(e[1][1] / e[2][1])))
    print("ok（予測との照合は M 節）")
