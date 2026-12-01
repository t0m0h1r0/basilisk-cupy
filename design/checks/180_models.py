"""design/180（4 本目）：3 つの候補（N3・N4c・N5u）の、4 節の論点 (a)〜(e) の小さい模型。ソルバーは動かさない。
測る範囲と打ち切りの条件は、`design/180_r2_candidates.md` の 4 節・4.1 節（マージ済み）に固定してある。ここには、模型の形と、
**候補ごとの予測**を、実行の前に書く（このコミットを push してから流す）。

模型の形
  二相の 1 次元（(a)・(b)・(d)）：`349_transport_bounds.py` の `run1d` と同じ 1 ステップの更新（重い相の帯の並進、質量の流束は厳密）。
      m' w* = m w − 𝓜_出 ŵ_出 + 𝓜_入 ŵ_入、   m' = m − 𝓜_出 + 𝓜_入（離散の和で作る：一様な w を丸めまで保つため）
    運ばれる値 ŵ = 提供側のセルの中の放物線 p(ξ) = w_L + ξ (Δ + w_6 (1 − ξ)) を、掃過の区間 ξ ∈ [1 − C, 1] で平均した値：
      ŵ = w_R − (C/2) (Δ − (1 − 2C/3) w_6)、  Δ = w_R − w_L、  w_6 = 6 (w − (w_L + w_R)/2)
      N3：w_R = (−w_{i−1} + 5 w_i + 2 w_{i+1})/6、w_L = (2 w_{i−1} + 5 w_i − w_{i+1})/6（3 つの平均を通る放物線）
      N4c・N5u：w_R = f_{i+1/2}、w_L = f_{i−1/2}（コンパクトな面の値。周期の全体で解く：**界面をまたいで結合する**）
    面の値は、隣どうしの差 w_{i+1} − w_i から作る（一様な w で補正が厳密に 0 になるように）。
    制限：none（補正をそのまま）、(ii) strict を全ての面に、(iii) strict を β_F < 1 − 1e-12 の制御体積から出る面にだけ。
    **形の変種 (iv)（候補ではない。4.1 節に無い：この予測のコミットで足す。合否の条件は (iii) と同じものを、別の行として読む）**：
      (iii) に加えて、提供側の制御体積か、その両隣のどれかが純相でない（質量が、両相の純相の値のどちらとも 1e-12 を超えて違う）か、
      3 つの相が同じでない面では、提供側の値（δ = 0）。「再構成の 3 点が界面をまたがない面にだけ、補正を入れる」形。
  (c)：`180_candidates.py` の 2 次元の受動的な量（RK4・クーラン数 0.2）。E = q² の平均。
  (d)：二相の 1 次元の 1 ステップを、単位ベクトルに当てて行列にする。制限は線形の形（β_F < 1 − 1e-12 の面で δ = 0：(iii-L)。
       変種 (iv-L)：(iv) の面でも δ = 0）。ノルムは ‖M_n^{1/2} P_n M_0^{−1/2}‖₂。
  (e)：1 次元・周期・単相・線の方法（RK4・クーラン数 0.2）。面の値 = 土台（Fromm：w_i + (w_{i+1} − w_{i−1})/4）+ χ（候補の面の値 − 土台）、
       χ = 1 は面の位置が [0.25, 0.75) の面。

予測（実行の前に固定）
 (a)  3 つの候補・3 つの制限・変種とも、max|w − 1| は 0（丸めも出ない：補正が厳密に 0）。打ち切りの条件には当たらない。
 (b1) none：密度比 1e3・1e6 で、3 つとも 10 を超える（既知の (T6) の型）。(ii)：全て 1 + 1e-12 以下（`design/349` の定理）。
      (iii)：3 つとも、密度比 1e3・1e6 の値が、密度比 1 の値の 1.01 倍以内（**弱い**：1 ステップの見積もりだけ。`design/349` の
      「質量だけの上限」は、同じ型の見込みが多ステップで外れた）。(iv)：(iii) と同じか、それより小さい。
 (b2) 密度比 1・制限なしの次数（L1、N = 256 → 512、界面から 0.1 以上）：**3 つとも 2.7〜3.3**（放物線の掃過の平均は 3 次：
      この 1 ステップの模型では、N4c・N5u の 4 次・5 次は出ない。模型の限界）。
      (iii)・密度比 1e3：同じ候補の上の値から 0.3 以上は落ちない（N3）。N4c・N5u は**弱い**（面の値が界面をまたいで結合するので、
      界面の誤差が純相の中に出うる）。
 (c)  どの形（候補 × K のあり・なし）も、+1 % を超えて増えない（増えても 1e-4 未満）。一様な速度の N4c は |変化| < 1e-6。
      一様な速度の N3・N5u は負（散逸）。せん断のある場合の符号は、予測しない（記録）。
 (d)  **(iii-L) では、3 つとも打ち切りの条件に当たる（棄却）と見込む**：界面の隣の重い制御体積の補正が、下流の軽い制御体積の値に依る。
      軽い側の大きさ 1（質量のノルムで √m_軽）の擾乱が、重い側に O(0.1) の変化（質量のノルムで 0.1 √m_重）を作るので、
      質量のノルムの増幅は √(密度比) に比例する：密度比 1e3 → 1e6 で約 30 倍（2 倍以上）。
      **(iv-L) では、N3 は当たらない（密度比 1 の値の 2 倍以内）。N4c・N5u は当たる**（コンパクトな面の値は、界面から離れた面でも、
      界面の向こうの値に、指数的に小さい重みで依る：重みは小さいが、√(密度比) が掛かるので、1e6 では残る）と見込む。
      スペクトル半径（1 周期の積の 1/256 乗）は、全て 1 + 1e-9 以下。
 (e)  切り替えの面の近くの最大の誤差 ÷ 全てが土台の本の最大の誤差：3 つとも 2 以下（当たらない）。N3・N5u は 1 以下。
      N4c は、波数 θ > π/2 の成分のエネルギーの割合が、N3・N5u の 10 倍以上（反射。記録）。
 打ち切りの条件（4 節・4.1 節）に当たった候補は、理由を書いて棄却する。3 つとも棄却なら、#180 を止めて F に上げる。
 **(d) で 3 つとも当たった場合の読み（先に書く）**：候補の法線方向の再構成そのものの棄却ではなく、「界面をまたぐ再構成を、二相でそのまま
 使う形」の棄却である（(iv-L) の行が、またがない形の結果）。それでも、4 節の条件のとおり「棄却」と記録し、F に上げる。

実行：OMP_NUM_THREADS=4 python -u design/checks/180_models.py        （数分〜十数分）

結果の後に足したもの（監修の判定、PR #383 の重要 1・軽微 1。**予測は無い**。`--post`）
  土台（Fromm：ŵ = w + (1 − C)(w_{i+1} − w_{i−1})/4。`349_transport_bounds.py` の補正と同じ）を、(b1)・(d) の同じ配置に入れる。
  変種 (iv) の「純相」の判定の許容を、絶対（1e-12 h）から相対（その相の質量の 1e-12 倍）に替えて、(b1)・(d) の (iv) の行が変わらないことを見る。
"""

import importlib.util
import itertools
import pathlib

import numpy as np

_here = pathlib.Path(__file__)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _here.with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TB = _load("tb", "349_transport_bounds.py")
CA = _load("ca", "180_candidates.py")
FE = CA.FE
KINDS = ("N3", "N4c", "N5u")
EPS = np.finfo(float).eps


def _symbol(n, kind):
    th = 2 * np.pi * np.fft.fftfreq(n)
    e = np.exp(1j * th)
    if kind == "N3":
        r = (-np.conj(e) + 5 + 2 * e) / 6
    elif kind == "N4c":
        r = 0.75 * (1 + e) / (0.25 * np.conj(e) + 1 + 0.25 * e)
    else:
        r = (np.conj(e) / 18 + 19 / 18 + 5 / 9 * e) / (0.5 * np.conj(e) + 1 + e / 6)
    g = np.zeros(n, complex)                       # (R − 1)/(e^{iθ} − 1): the face value minus w_i, from the differences d_i = w_{i+1} − w_i
    g[1:] = (r[1:] - 1.0) / (e[1:] - 1.0)
    return g


def faces(w, kind, cache={}):
    """w_R − w_i at the upper face of each cell, built from the differences (exactly 0 for a constant)."""
    n = w.size
    if (n, kind) not in cache:
        cache[(n, kind)] = _symbol(n, kind)
    d = np.roll(w, -1) - w
    return np.real(np.fft.ifft(np.fft.fft(d) * cache[(n, kind)]))


REL_PURE = [False]                                 # --post: the purity test of (iv) relative to the mass of that phase


def swept(w, C, kind):
    """δ^H = ŵ − w_i for a flow to the right."""
    if kind == "Fromm":                            # --post: the base (not a candidate)
        return 0.25 * (1.0 - C) * (np.roll(w, -1) - np.roll(w, 1))
    if kind == "N3":
        wr = w + (2 * (np.roll(w, -1) - w) + (w - np.roll(w, 1))) / 6.0                                     # (−w_{i−1} + 5 w_i + 2 w_{i+1})/6
        wl = w - (2 * (w - np.roll(w, 1)) + (np.roll(w, -1) - w)) / 6.0                                     # (2 w_{i−1} + 5 w_i − w_{i+1})/6
    else:
        rr = faces(w, kind)
        wr = w + rr
        wl = np.roll(w, 1) + np.roll(rr, 1)
    dl = wr - wl
    w6 = 6.0 * (w - 0.5 * (wl + wr))
    return (wr - w) - 0.5 * C * (dl - (1.0 - 2.0 * C / 3.0) * w6)


def masses(n, ratio, C, form, a, b):
    h = 1.0 / n
    rho1, rho2 = 1.0, 1.0 / ratio
    xf = np.arange(n + 1) * h
    xc = xf[:-1] + 0.5 * h
    if form == "geo":
        mm = TB.mass_in(xc, xc + h, a, b, rho1, rho2)
        out = TB.mass_in(xc + h - C * h, xc + h, a, b, rho1, rho2)
    else:
        m = TB.mass_in(xf[:-1], xf[1:], a, b, rho1, rho2)
        Mr = TB.mass_in(xf[1:] - C * h, xf[1:], a, b, rho1, rho2)
        mm, out = 0.5 * (m + np.roll(m, -1)), 0.5 * (Mr + np.roll(Mr, -1))
    return mm, out


def step(w, mm, out, C, kind, lim, ratio):
    h = 1.0 / w.size
    mm1 = mm - out + np.roll(out, 1)
    beta = np.maximum(mm - out, 0.0) / out
    dh = swept(w, C, kind)
    small = beta < 1.0 - 1e-12
    pure_h, pure_l = np.abs(mm - h) <= 1e-12 * h, np.abs(mm - h / ratio) <= 1e-12 * h * (1.0 / ratio if REL_PURE[0] else 1.0)
    same = (pure_h & np.roll(pure_h, 1) & np.roll(pure_h, -1)) | (pure_l & np.roll(pure_l, 1) & np.roll(pure_l, -1))
    cross = ~same if ratio != 1.0 else np.zeros(w.size, bool)
    if lim == "none":
        d = dh
    elif lim == "ii":
        d = TB.limit(dh, w, beta, out, mm, C, "strict", None)[0]
    elif lim in ("iii", "iv"):
        d = np.where(small, TB.limit(dh, w, beta, out, mm, C, "strict", None)[0], dh)
        if lim == "iv":
            d = np.where(cross, 0.0, d)
    elif lim in ("iiiL", "ivL"):
        d = np.where(small, 0.0, dh)
        if lim == "ivL":
            d = np.where(cross, 0.0, d)
    else:
        raise ValueError(lim)
    wh = w + d
    return (mm * w - out * wh + np.roll(out * wh, 1)) / mm1, mm1


def run2p(n, ratio, C, form, kind, lim, steps, a0, b0, w0):
    h = 1.0 / n
    x = np.arange(1, n + 1) * h if form == "dual" else (np.arange(n) + 1.0) * h
    w = w0(x)
    a, b = a0, b0
    start = peak = np.abs(w).max()
    dev1 = 0.0
    for _ in range(steps):
        mm, out = masses(n, ratio, C, form, a, b)
        with np.errstate(over="ignore", invalid="ignore"):
            w, _ = step(w, mm, out, C, kind, lim, ratio)
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
        if not np.isfinite(w).all():
            return np.inf, w, x, a, b, np.inf
        peak = max(peak, np.abs(w).max())
        dev1 = max(dev1, np.abs(w - 1.0).max())
    return peak / start, w, x, a, b, dev1


def part_a():
    print("(a) 一様な速度（w = 1）のずれ：並進の間の全てのステップの max|w − 1| の、9 通り × 形 2 つの最大。打ち切りの線 10 r ε")
    n = 64
    h = 1.0 / n
    for kind in KINDS:
        row = []
        for ratio in (1.0, 1e3, 1e6):
            for lim in ("none", "ii", "iii", "iv"):
                worst = 0.0
                for form, C, off in itertools.product(("dual", "geo"), (0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
                    worst = max(worst, run2p(n, ratio, C, form, kind, lim, int(30 / C), (8 + off) * h, (24 + off) * h, lambda x: np.ones_like(x))[5])
                row.append("%s/%s %.1e（線 %.1e）" % ("%g" % ratio, lim, worst, 10 * ratio * EPS))
        print("   %-4s %s" % (kind, "  ".join(row)), flush=True)


def part_b1(kinds=KINDS):
    print("(b1) 最大値の増え方：並進 30 セル分の間の max|w| ÷ 初めの最大（9 通りの最大。形ごと・密度比ごと）")
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    for kind in kinds:
        for form in ("dual", "geo"):
            vals = {}
            for ratio in (1.0, 1e3, 1e6):
                for lim in ("none", "ii", "iii", "iv"):
                    worst = 0.0
                    for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
                        g = run2p(n, ratio, C, form, kind, lim, int(30 / C), (8 + off) * h, (24 + off) * h, lambda x: np.sin(2 * np.pi * x) + noise)[0]
                        worst = max(worst, g if np.isfinite(g) else np.inf)
                    vals[(ratio, lim)] = worst
            print("   %-4s %-4s " % (kind, form) + "  ".join("%s：%s" % (lim, " / ".join("%.6g" % vals[(r, lim)] for r in (1.0, 1e3, 1e6))) for lim in ("none", "ii", "iii", "iv"))
                  + "   (iii) ÷ 密度比 1：%.4f・%.4f   (iv)：%.4f・%.4f" % (vals[(1e3, "iii")] / vals[(1.0, "iii")], vals[(1e6, "iii")] / vals[(1.0, "iii")],
                                                                  vals[(1e3, "iv")] / vals[(1.0, "iv")], vals[(1e6, "iv")] / vals[(1.0, "iv")]), flush=True)


def part_b2():
    print("(b2) 次数：帯 [0.2, 0.6]、並進 0.37、C = 0.4。終わりの界面の位置から 0.1 以上離れた制御体積の L1 の誤差（N = 64・128・256・512）と次数")
    C = 0.4
    w0 = lambda x: np.sin(2 * np.pi * x)                                      # noqa: E731
    for kind in KINDS:
        for form in ("dual", "geo"):
            ref = None
            for ratio, lim in ((1.0, "none"), (1e3, "iii"), (1e3, "iv"), (1e6, "iii")):
                errs = []
                for n in (64, 128, 256, 512):
                    steps = int(0.37 * n / C)
                    _, w, x, a, b, _ = run2p(n, ratio, C, form, kind, lim, steps, 0.2, 0.6, w0)
                    travel = steps * C / n
                    e = np.abs(w - w0(x - travel))
                    dist = np.minimum(np.abs((x - a + 0.5) % 1.0 - 0.5), np.abs((x - b + 0.5) % 1.0 - 0.5))
                    errs.append(e[dist >= 0.1].mean())
                o = [np.log2(errs[i] / errs[i + 1]) for i in range(3)]
                if ref is None:
                    ref = o[2]
                print("   %-4s %-4s 密度比 %-5g %-4s L1 %s 次数 %s   単相との差（256 → 512）%+.2f" % (
                    kind, form, ratio, lim, " ".join("%.2e" % v for v in errs), " ".join("%.2f" % v for v in o), o[2] - ref), flush=True)


def energy(n, a, kind, product, T, cfl=0.2):
    h = 1.0 / n
    yc = (np.arange(n) + 0.5) * h
    ubar = 1.0 + a * (np.cos(2 * np.pi * (yc - h / 2)) - np.cos(2 * np.pi * (yc + h / 2))) / (2 * np.pi * h)
    q = FE.cell_average(FE.q0, n)
    e0 = float((q * q).mean())
    steps = int(np.ceil(T * (1.0 + abs(a)) / (cfl * h)))
    dt = T / steps

    def rhs(q):
        Q = CA.recon(q, 0, kind)
        Fx = ubar[None, :] * Q
        if product:
            Fx = Fx + (np.roll(ubar, -1) - np.roll(ubar, 1))[None, :] / 2 * (np.roll(Q, -1, 1) - np.roll(Q, 1, 1)) / 2 / 12.0
        Fy = FE.V0 * CA.recon(q, 1, kind)
        return -(Fx - np.roll(Fx, 1, 0)) / h - (Fy - np.roll(Fy, 1, 1)) / h
    for _ in range(steps):
        k1 = rhs(q)
        k2 = rhs(q + 0.5 * dt * k1)
        k3 = rhs(q + 0.5 * dt * k2)
        k4 = rhs(q + dt * k3)
        q = q + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return float((q * q).mean()) / e0 - 1.0


def part_c():
    print("(c) エネルギーの変化 E(T)/E(0) − 1（N = 64・128 × T = 0.5・2.0 の 4 つ。打ち切りの線 +1e-2）")
    for kind in KINDS:
        for label, a, product in (("一様な速度", 0.0, False), ("せん断・K なし", FE.A_SHEAR, False), ("せん断・K あり", FE.A_SHEAR, True)):
            v = [energy(n, a, kind, product, T) for n in (64, 128) for T in (0.5, 2.0)]
            print("   %-4s %-12s %s   最大 %+.2e" % (kind, label, " ".join("%+.3e" % x for x in v), max(v)), flush=True)


def part_d(kinds=KINDS, lims=("iiiL", "ivL")):
    print("(d) 過渡の増幅：N = 64、C = 0.25、n = 1〜256 の ‖M_n^{1/2} P_n M_0^{−1/2}‖₂ の最大（組ごと）と、P_256 のスペクトル半径の 1/256 乗")
    n, C = 64, 0.25
    h = 1.0 / n
    eye = np.eye(n)
    for kind in kinds:
        for lim in lims:
            for form, off in itertools.product(("dual", "geo"), (0.0, 0.3)):
                res = []
                for ratio in (1.0, 1e3, 1e6):
                    a, b = (8 + off) * h, (24 + off) * h
                    m0 = masses(n, ratio, C, form, a, b)[0]
                    P = eye.copy()
                    worst = 0.0
                    for _ in range(256):
                        mm, out = masses(n, ratio, C, form, a, b)
                        A = np.column_stack([step(eye[:, j], mm, out, C, kind, lim, ratio)[0] for j in range(n)])
                        P = A @ P
                        mm1 = mm - out + np.roll(out, 1)
                        worst = max(worst, np.linalg.norm(np.sqrt(mm1)[:, None] * P / np.sqrt(m0)[None, :], 2))
                        a, b = a + C * h, b + C * h
                        if a >= 1.0:
                            a, b = a - 1.0, b - 1.0
                    rad = float(np.abs(np.linalg.eigvals(P)).max()) ** (1.0 / 256)
                    res.append((worst, rad))
                hit = res[2][0] >= 2 * res[1][0] or res[1][0] > 2 * res[0][0] or res[2][0] > 2 * res[0][0]
                print("   %-4s %-4s %-4s 位置 %-3g ノルムの最大（密度比 1 / 1e3 / 1e6）%.3f / %.3f / %.3f   半径 %.6f / %.6f / %.6f   %s" % (
                    kind, lim, form, off, res[0][0], res[1][0], res[2][0], res[0][1], res[1][1], res[2][1], "当たる" if hit else "当たらない"), flush=True)


def part_e():
    print("(e) 切り替えの境界：1 次元・単相、T = 1。切り替えの面から 0.05 以内の最大の誤差 ÷ 全てが土台の本の最大の誤差。θ > π/2 のエネルギーの割合")
    for n in (128, 256):
        h = 1.0 / n
        xc = (np.arange(n) + 0.5) * h
        xface = (np.arange(n) + 1.0) * h
        chi = ((xface >= 0.25 - 1e-12) & (xface < 0.75 - 1e-12)).astype(float)
        avg = lambda x0: (np.cos(2 * np.pi * (x0 - h / 2)) - np.cos(2 * np.pi * (x0 + h / 2))) / (2 * np.pi * h)   # noqa: E731
        steps = int(np.ceil(1.0 / (0.2 * h)))
        dt = 1.0 / steps
        near = np.minimum(np.abs(xc - 0.25), np.abs(xc - 0.75)) <= 0.05

        def run(kind, mask):
            def rhs(q):
                base = q + (np.roll(q, -1) - np.roll(q, 1)) / 4.0
                f = base if kind is None else base + mask * (q + faces(q, kind) - base)
                return -(f - np.roll(f, 1)) / h
            q = avg(xc)
            for _ in range(steps):
                k1 = rhs(q)
                k2 = rhs(q + 0.5 * dt * k1)
                k3 = rhs(q + 0.5 * dt * k2)
                k4 = rhs(q + dt * k3)
                q = q + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            e = q - avg(xc - 1.0)
            sp = np.abs(np.fft.fft(e)) ** 2
            th = np.abs(2 * np.pi * np.fft.fftfreq(n))
            return np.abs(e), float(sp[th > np.pi / 2].sum() / (np.abs(np.fft.fft(q)) ** 2).sum())
        e0, _ = run(None, chi)
        for kind in KINDS:
            e, hf = run(kind, chi)
            ea, hfa = run(kind, np.ones(n))
            print("   N = %-3d %-4s 境界の近くの最大 %.2e ÷ 土台の最大 %.2e = %.3f   全体の最大 %.2e（全ての面に入れた本 %.2e）  θ > π/2 の割合 %.1e（全ての面 %.1e）" % (
                n, kind, e[near].max(), e0.max(), e[near].max() / e0.max(), e.max(), ea.max(), hf, hfa), flush=True)


if __name__ == "__main__":
    import sys
    if "--post" in sys.argv:
        print("[結果の後] 土台（Fromm）")
        part_b1(("Fromm",))
        part_d(("Fromm",))
        REL_PURE[0] = True
        print("[結果の後] 変種 (iv) の純相の判定を相対の許容に替えた場合（(b1) は (iv) の列、(d) は (iv-L)）")
        part_b1(KINDS + ("Fromm",))
        part_d(KINDS + ("Fromm",), ("ivL",))
        sys.exit(0)
    part_a()
    part_b1()
    part_b2()
    part_c()
    part_d()
    part_e()
    print("ok")
