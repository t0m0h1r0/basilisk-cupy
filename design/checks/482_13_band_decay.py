"""design/482 順 13 の 8 節：界面の帯の誤差が、純相の内部へどこまで届くか（小さい模型。ソルバーは動かさない）。

見る物  (S) コンパクトな面の値（N4c）の解の、1 セルごとの減り方（静的な届き方）。
        (K) 一様な並進の輸送で、帯と一緒に動く源から、内部の形（N4c + 掃過の値、周期・単相の巡回行列）が誤差を広げる核。
            記号 g(θ) は `180_models.swept(…, "N4c")` を単位の列に掛けて作る（G6 の模型の内部の形と同じ関数）。
            帯と一緒に動く座標の記号は g~(θ) = g(θ) e^{iCθ}（θ は (−π, π]）。n ステップ後の誤差は e = Σ_m s(m) g~^{n−m}。
            源の時間の形：主（H）s(m) = m^{−3/4}（帯の端の値がほぼ一定に保たれる場合。4 階の拡散の相似の解から）、
            記録（M）s = 1（一定の率）、記録（D）s = 1 に (1 − e^{−iθ}) を掛けた物（流束の形の源）。
            包絡 E(d) = max_{|x| ≥ d} |e(x)|。ρ8 = E(8)/E(4)、ρ16 = E(16)/E(8)。n = int(0.37 N / 0.4)（G6 の模型の本と同じ）。
        (P) 圧力の射影が、帯の源を反対の相へ伝える大きさ（連続の式の、平面の界面・接線の 1 モード k の厳密な解と、差分の解の比べ）。
            ψ = p/ρ（速度のポテンシャル）の遠方の振幅を、密度が一様の場合の値で割った比：
            源が重い相の中、界面から η：軽い相 2r/(r+1)、重い相 1 − e^{−2kη}(r−1)/(r+1)。
            源が軽い相の中、界面から η：軽い相 1 + e^{−2kη}(r−1)/(r+1)、重い相 2/(r+1)。

比べる記録  G6 の模型の流し直し `docs/figures/g6_coupling_rerun.json`（PR #480、C・E の確認の後にマージ）の B1・k = 2・密度比 1e3 の
            d4・d8・d16（N = 256・512・1024）。記録の値：ρ8 = 0.171・0.196・0.178、ρ16 = 0.0108・0.0205・0.0371（台本が JSON から読み直す）。

見込み（実行の前に固定。コミットを押してから流す）
  (F0) (S) の減り方は 2 − √3 = 0.2679（差 1e-6 以内）。
  (F1) 1 − |g~(θ)| の、θ = 0.05〜0.2 の指数は 3.8〜4.2（基準の次数 p0 = 3.00 の形の、最低次の誤差は 4 階の散逸）。
  (F2) 主（H）の ρ16 は、N = 256 < 512 < 1024 の順に大きくなる（前線の幅がステップの数とともに広がる。記録と同じ向き）。
  (F3) 主（H）の ρ8・ρ16 は、3 つの N の全てで、記録の値の 1/3〜3 倍の内。
  (F4) 固定の物理の距離 δ = 1/32（d = N/32）で、主（H）の E(d)/E(0) は、N = 256 → 512 → 1024 → 2048 の各倍で、1/8 より小さい比で減る
       （固定の物理の距離では、前線の裾は、どの冪よりも速く落ちる）。
  (F5) (P) の 4 つの比は、r = 1・10・1e3・1e6 の全てで、式の値の 3 % 以内。
  外れが教えること：(F1) 外れ → 最低次の誤差の形の見立てが違う。(F2) 外れ → 「幅 ∝ ステップの数^{1/4}」は、この形の広がりを表さない。
  (F3) 外れ → 巡回行列の核では、記録の d の並びを説明できない（区間の端の片側の行・格子との位相の成分など、別の経路）。
  (F4) 外れ → 固定の物理の距離でも、裾は冪でしか落ちない。(F5) 外れ → 式か、差分の作りの誤り。
  限界：(K) は単相・周期・巡回行列（区間の端の行、帯の形、格子との位相の高調波は入れない）。源の形は 3 通りだけ。

実行：python design/checks/482_13_band_decay.py        （numpy。1 分以内）

1 回目の結果（固定 `451159b`）：(F0)・(F1)・(F3)・(F5) 当たり、**(F2)・(F4) 外れ**。語は固定のとおり（読み替えない）。
  見えたこと：(K) の核は振動する（4 階の拡散の核）。固定の d の比は単調でない。|x| ≥ 32 に、n に依らない 1/|x| 型の裾が出る。
  裾の原因の候補：この台本の作りの誤り（分数のずらし e^{iCθ} を (−π, π] の枝で掛けたので、θ = ±π で記号が不連続になる）。

2 回目（`--second`。見込みは実行の前に固定）：源を格子の整数の位置 j_m = floor(C m) に置き、実験室の座標の記号 g だけで進める（分数のずらし無し）。
  距離 y は、最後の源の位置から測る。E_上(d)・E_下(d) は、y ≤ −d・y ≥ d の最大。E(d) は両方の大きい方。
  上限（証明つき。周期・単相・この形）：複素の波数 θ = α ± iβ で、μ±(β) = e^{∓Cβ} max_α |g(α ± iβ)|。
      k ステップ前の源の寄与は e^{β} e^{−βd} μ±(β)^k 以下。よって E_±(d) ≤ B_±(d, n) = S e^{β} min_β [e^{−βd} max(1, μ±(β))^n]、S = Σ|s(m)|。
      小さい β では μ ≈ exp(8κβ⁴)、最小は β³ = d/(32κn) で、指数は −(3/8)(d⁴/(4κn))^{1/3}（鞍点の式と同じ）。
  (G1) 1/|x| 型の裾は消える：主（H）の E(64)/E(0) は、N = 1024・2048 で 1e-8 未満。外れ → 裾は形の性質（作りの誤りではない）。
  (G2) （(F4) のやり直し）δ = 1/32 で、主（H）の E(δN)/E(0) は、N = 256 → 512 → 1024 → 2048 の各倍で、1/8 より小さい比で減る。
  (G3) 式 exp(−(3/8)(d⁴/(4κn))^{1/3}) との比べ（1 回目で見ていない点）：N = 4096（n = 3788）、主（H）、d = 8・16・24・32 で、
       E(d)/E(0) は式の値（0.164・1.04e-2・3.97e-4・1.02e-5）の 1/5〜5 倍の内。外れ → 式は、この形の前線の大きさを表さない（上限だけを使う）。
  (G4) 上限の確かめ：E_±(d) ≤ B_±(d, n)（d = 4・8・16・32・64、N = 256・1024・4096、源 H・M、両側）。外れ → 導出か台本の誤り。
  (G5) 固定の物理の距離 δ = 1/32 の上限 B(δN, n)/S は、N = 256 → 512 → 1024 → 2048 → 4096 の各倍で、1/8 より小さい比で減る。
実行：python design/checks/482_13_band_decay.py --second

2 回目の結果（固定 `aaa8960`）：(G1)・(G2)・(G3) 当たり。**(G4)・(G5) は外れ（台本の作りの誤り）**：`mu_table` が、切った外の |m| でも
  e^{βm} を作り、あふれた値に 0 を掛けて NaN になった。上限 B が NaN で、比べが全て偽になった。固定の読み「外れ → 導出か台本の誤り」のとおり。
  直し（この版）：切った外では指数を作らない。**(G4)・(G5) の見込みと線は変えない**で、同じ `--second` を流し直す（(G1)〜(G3) の値は変わらない）。

流し直しの結果（固定 `8b22aae`）：(G5) 当たり。**(G4) 外れ**：60 通りのうち 2 通り（N = 256、d = 64、下流、源 H・M）で E > B（比 4.31・3.18）。
  その 2 通りの E は 6.0e-15・8.5e-14（E/S = 4e-16・4e-16）で、倍精度の丸めの水準の値（FFT で作った核の、丸めの床）。上限 B は 1.4e-15・2.7e-14。
  固定の読みのとおり「台本の誤り」（丸めの床より下の値を、線に入れた）。語は変えない。記録の行（丸めの床より上の通りだけの最大の比）を足した。
"""

import importlib.util
import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("mo", HERE / "180_models.py")
MO = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MO)

C = 0.4
M = 16384


def symbol():
    d = np.zeros(M)
    d[0] = 1.0
    wh = d + MO.swept(d, C, "N4c")
    col = d - C * (wh - np.roll(wh, 1))
    th = 2.0 * np.pi * np.fft.fftfreq(M)
    return th, np.fft.fft(col) * np.exp(1j * C * th)          # g~(θ)


def kernel(gt, th, n, kind):
    m = np.arange(1, n + 1)
    if kind == "H":
        s = m ** -0.75
    else:
        s = np.ones(n)
    e = np.zeros(M, complex)
    # Σ_m s(m) g~^{n−m}：Horner
    for k in range(n):
        e = e * gt + s[k]
    if kind == "D":
        e = e * (1.0 - np.exp(-1j * th))
    return np.fft.ifft(e).real


def envelope(x, ds):
    j = np.arange(M)
    dist = np.minimum(j, M - j)
    return [float(np.abs(x[dist >= d]).max()) for d in ds]


def static_reach():
    d = np.zeros(256)
    d[128] = 1.0
    f = d + MO.faces(d, "N4c")
    return abs(f[140] / f[139])


def projection(r, side, n=512, k=2.0 * np.pi, eta_cells=4):
    """(1/ρ)(p'' − k² p) = s on y ∈ [−2, 2]（面は y = 0 の格子の面、重い相は y > 0）。ψ = p/ρ の y = ±0.5 の値。"""
    h = 1.0 / n
    y = (np.arange(-2 * n, 2 * n) + 0.5) * h
    rho = np.where(y > 0, 1.0, 1.0 / r)
    rf = 0.5 * (rho[:-1] + rho[1:])                               # 面の密度（流束の連続）
    N_ = y.size
    A = np.zeros((N_, N_))
    for j in range(N_):
        lo = 1.0 / (rf[j - 1] if j > 0 else rho[0]) / h**2
        hi = 1.0 / (rf[j] if j < N_ - 1 else rho[-1]) / h**2
        A[j, j] = -(lo + hi) - k**2 / rho[j]
        if j > 0:
            A[j, j - 1] = lo
        if j < N_ - 1:
            A[j, j + 1] = hi
    s = np.zeros(N_)
    j0 = 2 * n + eta_cells if side == "heavy" else 2 * n - 1 - eta_cells
    s[j0] = 1.0 / h
    p = np.linalg.solve(A, s)
    psi = p / rho
    return psi[2 * n + n // 2], psi[2 * n - 1 - n // 2], abs(y[j0])


def main():
    hit = {}
    lam = static_reach()
    hit["F0"] = abs(lam - (2.0 - np.sqrt(3.0))) <= 1e-6
    print("(S) N4c の面の値の、1 セルごとの減り方 = %.7f（2 − √3 = %.7f）  (F0) %s" % (lam, 2 - np.sqrt(3.0), "当たり" if hit["F0"] else "外れ"))

    th, gt = symbol()
    sel = (th >= 0.05) & (th <= 0.2)
    slope, icpt = np.polyfit(np.log(th[sel]), np.log(1.0 - np.abs(gt[sel])), 1)
    kappa = float(np.exp(icpt))
    hit["F1"] = 3.8 <= slope <= 4.2
    print("(K) 1 − |g~(θ)| ≈ %.4f θ^%.3f（θ = 0.05〜0.2）  (F1) %s   |g~(π/2)| = %.3f  |g~(π)| = %.3f"
          % (kappa, slope, "当たり" if hit["F1"] else "外れ", abs(gt[M // 4]), abs(gt[M // 2])))

    rec = json.load(open(HERE.parent.parent / "docs" / "figures" / "g6_coupling_rerun.json"))["err"]["B1|2|1000"]
    out = {}
    print("    N     n   (κn)^{1/4} | 主(H) ρ8  ρ16 | (M) ρ8  ρ16 | (D) ρ8  ρ16 | 記録 ρ8  ρ16")
    for N in (256, 512, 1024):
        n = int(0.37 * N / C)
        row = {}
        for kind in ("H", "M", "D"):
            E = envelope(kernel(gt, th, n, kind), (4, 8, 16))
            row[kind] = (E[1] / E[0], E[2] / E[1])
        r = rec[str(N)]
        row["rec"] = (r["d8"] / r["d4"], r["d16"] / r["d8"])
        out[N] = row
        print("  %5d %5d   %6.2f   | %.3f %.4f | %.3f %.4f | %.3f %.4f | %.3f %.4f"
              % (N, n, (kappa * n) ** 0.25, *row["H"], *row["M"], *row["D"], *row["rec"]))
    hit["F2"] = out[256]["H"][1] < out[512]["H"][1] < out[1024]["H"][1]
    hit["F3"] = all(1.0 / 3.0 <= out[N]["H"][i] / out[N]["rec"][i] <= 3.0 for N in out for i in (0, 1))
    print("  (F2) %s  (F3) %s（主 ÷ 記録：%s）" % ("当たり" if hit["F2"] else "外れ", "当たり" if hit["F3"] else "外れ",
          "  ".join("%.2f・%.2f" % (out[N]["H"][0] / out[N]["rec"][0], out[N]["H"][1] / out[N]["rec"][1]) for N in out)))

    print("  固定の物理の距離 δ（d = δN）での、主(H) の E(d)/E(0)：")
    f4 = True
    for delta in (1.0 / 32, 1.0 / 16):
        vals = []
        for N in (256, 512, 1024, 2048):
            n = int(0.37 * N / C)
            E = envelope(kernel(gt, th, n, "H"), (0, int(round(delta * N))))
            vals.append(E[1] / E[0])
        print("    δ = 1/%d：" % round(1 / delta) + "  ".join("N = %d：%.2e" % (N, v) for N, v in zip((256, 512, 1024, 2048), vals)))
        if abs(delta - 1.0 / 32) < 1e-12:
            f4 = all(vals[i + 1] < vals[i] / 8.0 for i in range(3))
    hit["F4"] = f4
    print("  (F4) %s" % ("当たり" if f4 else "外れ"))
    print("  固定のセルの数 d での、主(H) の E(d)/E(0)（記録だけ）：")
    for d in (8, 16, 32):
        vals = []
        for N in (256, 512, 1024, 2048):
            E = envelope(kernel(gt, th, int(0.37 * N / C), "H"), (0, d))
            vals.append(E[1] / E[0])
        print("    d = %2d：" % d + "  ".join("N = %d：%.2e" % (N, v) for N, v in zip((256, 512, 1024, 2048), vals)))

    print("(P) 射影が帯の源を伝える大きさ（ψ = p/ρ の遠方の値 ÷ 密度が一様の値。k = 2π、差分 h = 1/512）")
    f5 = True
    k = 2.0 * np.pi
    for side in ("heavy", "light"):
        hv0, lt0, eta = projection(1.0, side)
        for r in (1.0, 10.0, 1e3, 1e6):
            hv, lt, eta = projection(r, side)
            q = np.exp(-2.0 * k * eta) * (r - 1.0) / (r + 1.0)
            ex_h, ex_l = (1.0 - q, 2.0 * r / (r + 1.0)) if side == "heavy" else (2.0 / (r + 1.0), 1.0 + q)
            ok = abs(hv / hv0 - ex_h) <= 0.03 * ex_h and abs(lt / lt0 - ex_l) <= 0.03 * ex_l
            f5 &= ok
            print("    源は%sい相（η = %.4f） r = %-7g 重い相 %.5f（式 %.5f） 軽い相 %.5f（式 %.5f） %s"
                  % ("重" if side == "heavy" else "軽", eta, r, hv / hv0, ex_h, lt / lt0, ex_l, "" if ok else "外れ"))
    hit["F5"] = f5
    print("  (F5) %s" % ("当たり" if f5 else "外れ"))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in hit.items()))


def lab_kernel(g, th, n, kind):
    """源は格子の整数の位置 j_k = floor(C k)。返り値は、最後の源の位置から測った並び（y = 0 が添字 0）。"""
    s = np.arange(1, n + 1) ** -0.75 if kind == "H" else np.ones(n)
    e = np.zeros(M, complex)
    jk = 0
    for k in range(n):
        jk = int(np.floor(C * k + 1e-12))
        e = e * g + s[k] * np.exp(-1j * th * jk)
    return np.roll(np.fft.ifft(e).real, -jk), float(np.abs(s).sum())


def sides(x, ds):
    j = np.arange(M)
    y = np.where(j < M // 2, j, j - M)
    return [float(np.abs(x[y <= -d]).max()) for d in ds], [float(np.abs(x[y >= d]).max()) for d in ds]


def mu_table(col, betas, trunc=24):
    """μ±(β) = e^{∓Cβ} max_α |g(α ± iβ)|、g(α + iβ) = Σ_m c_m e^{βm} e^{−iαm}（|m| ≤ trunc。切った分の余裕 1e-7 を足す）。"""
    j = np.arange(M)
    m = np.where(j < M // 2, j, j - M)
    keep = np.abs(m) <= trunc
    c = np.where(keep, col, 0.0)
    mk = np.where(keep, m, 0)                    # 2 回目の誤りの直し：切った外では指数を作らない（あふれて NaN になっていた）
    up, dn = [], []
    for b in betas:
        dn.append(np.exp(-C * b) * np.abs(np.fft.fft(c * np.exp(b * mk))).max() + 1e-7)
        up.append(np.exp(C * b) * np.abs(np.fft.fft(c * np.exp(-b * mk))).max() + 1e-7)
    return np.array(up), np.array(dn)


def second():
    d0 = np.zeros(M)
    d0[0] = 1.0
    wh = d0 + MO.swept(d0, C, "N4c")
    col = d0 - C * (wh - np.roll(wh, 1))
    th = 2.0 * np.pi * np.fft.fftfreq(M)
    g = np.fft.fft(col)
    gt = g * np.exp(1j * C * th)
    sel = (th >= 0.05) & (th <= 0.2)
    slope, icpt = np.polyfit(np.log(th[sel]), np.log(1.0 - np.abs(gt[sel])), 1)
    kappa = float(np.exp(icpt))
    betas = np.linspace(0.0, 0.6, 121)
    mu_up, mu_dn = mu_table(col, betas)
    print("κ = %.5f（指数 %.3f）  μ±(β)：β = 0.1 で 上流 %.7f 下流 %.7f（exp(8κβ⁴) = %.7f）、β = 0.3 で %.5f・%.5f（%.5f）"
          % (kappa, slope, mu_up[20], mu_dn[20], np.exp(8 * kappa * 1e-4), mu_up[60], mu_dn[60], np.exp(8 * kappa * 0.3**4)))

    def bound(d, n, S, mu):
        return float(S * np.min(np.exp(betas) * np.exp(-betas * d) * np.maximum(1.0, mu) ** n))

    hit = {}
    ds = (0, 4, 8, 16, 24, 32, 64)
    res = {}
    for N in (256, 512, 1024, 2048, 4096):
        n = int(0.37 * N / C)
        for kind in ("H", "M"):
            x, S = lab_kernel(g, th, n, kind)
            up, dn = sides(x, ds)
            res[(N, kind)] = (n, S, dict(zip(ds, up)), dict(zip(ds, dn)), x)
    print("主（H）の E(d)/E(0)（上流・下流の大きい方）")
    for N in (256, 512, 1024, 2048, 4096):
        n, S, up, dn, _ = res[(N, "H")]
        E0 = max(up[0], dn[0])
        print("  N = %4d（n = %4d） " % (N, n) + "  ".join("d = %d：%.2e" % (d, max(up[d], dn[d]) / E0) for d in ds[1:]))
    hit["G1"] = all(max(res[(N, "H")][2][64], res[(N, "H")][3][64]) / max(res[(N, "H")][2][0], res[(N, "H")][3][0]) < 1e-8 for N in (1024, 2048))
    print("  (G1) %s" % ("当たり" if hit["G1"] else "外れ"))

    def e_at(N, kind, d):
        n, S, _, _, x = res[(N, kind)]
        up, dn = sides(x, (0, d))
        return max(up[1], dn[1]) / max(up[0], dn[0])
    v = [e_at(N, "H", N // 32) for N in (256, 512, 1024, 2048)]
    hit["G2"] = all(v[i + 1] < v[i] / 8.0 for i in range(3))
    print("  δ = 1/32：" + "  ".join("%.2e" % a for a in v) + "   (G2) %s" % ("当たり" if hit["G2"] else "外れ"))
    n = res[(4096, "H")][0]
    rr = []
    for d in (8, 16, 24, 32):
        f = float(np.exp(-0.375 * (d**4 / (4.0 * kappa * n)) ** (1.0 / 3.0)))
        rr.append(e_at(4096, "H", d) / f)
    hit["G3"] = all(0.2 <= a <= 5.0 for a in rr)
    print("  N = 4096、d = 8・16・24・32 の E(d)/E(0) ÷ 式：" + "  ".join("%.2f" % a for a in rr) + "   (G3) %s" % ("当たり" if hit["G3"] else "外れ"))
    g4, worst, worst_r, cnt, cnt_r, bad = True, 0.0, 0.0, 0, 0, 0
    for N in (256, 1024, 4096):
        for kind in ("H", "M"):
            n, S, up, dn, _ = res[(N, kind)]
            for d in (4, 8, 16, 32, 64):
                for E, B in ((up[d], bound(d, n, S, mu_up)), (dn[d], bound(d, n, S, mu_dn))):
                    cnt += 1
                    g4 &= E <= B
                    bad += E > B
                    worst = max(worst, E / B)
                    if E > 1e-12 * S:                     # 記録：倍精度の丸めの水準（E/S ≈ 1e-16〜1e-13）より上の値だけ
                        cnt_r += 1
                        worst_r = max(worst_r, E / B)
    hit["G4"] = g4
    print("  上限：E_± ÷ B_± の最大 = %.3e（%d 通りのうち %d 通りが上限を超える）   (G4) %s" % (worst, cnt, bad, "当たり" if g4 else "外れ"))
    print("  記録（語にしない）：E > 1e-12 S の %d 通りでは、E_± ÷ B_± の最大 = %.3f" % (cnt_r, worst_r))
    b5 = []
    for N in (256, 512, 1024, 2048, 4096):
        n = int(0.37 * N / C)
        b5.append(max(bound(N // 32, n, 1.0, mu_up), bound(N // 32, n, 1.0, mu_dn)))
    hit["G5"] = all(b5[i + 1] < b5[i] / 8.0 for i in range(4))
    print("  δ = 1/32 の上限 B/S：" + "  ".join("%.2e" % a for a in b5) + "   (G5) %s" % ("当たり" if hit["G5"] else "外れ"))
    print("  記録：固定の d = 16 の上限 B/S：" + "  ".join("N = %d：%.2e" % (N, max(bound(16, int(0.37 * N / C), 1.0, mu_up), bound(16, int(0.37 * N / C), 1.0, mu_dn))) for N in (256, 1024, 4096)))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def record():
    """記録だけ（見込み無し。結果を見た後に足した照らし合わせ。語にしない）：波数ごとの減衰と群速度、G6 の模型の記録との照らし合わせ。"""
    th, gt = symbol()
    idx = np.arange(1, M // 2)
    t, gg = th[idx], gt[idx]
    cr = -np.gradient(np.unwrap(np.angle(gg)), t)                 # 帯と一緒に動く座標での群速度（セル/ステップ）
    damp = np.abs(gg)
    rho = damp ** (1.0 / np.abs(cr))
    print("(W) 波数 θ ごと：1 ステップの減衰 |g~|、帯に対する群速度 c_r（セル/ステップ。負 = 上流へ遅れる）、1 セルあたりの減り |g~|^{1/|c_r|}")
    for q in (0.5, 1.0, 1.5, 2.0, 2.5, 2.8, 3.0):
        k = int(np.argmin(np.abs(t - q)))
        print("    θ = %.1f：|g~| = %.4f  c_r = %+.4f  1 セルあたり %.3f" % (q, damp[k], cr[k], rho[k]))
    print("    θ = π：|g~| = %.4f  c_r = %+.3f  1 セルあたり %.3f   全ての θ で c_r < 0：%s   1 セルあたりの減りの範囲（θ ≥ 0.3）：%.3f〜%.3f"
          % (damp[-1], cr[-1], rho[-1], bool((cr[t >= 0.3] < 0).all()), rho[t >= 0.3].min(), rho[t >= 0.3].max()))
    rec = json.load(open(HERE.parent.parent / "docs" / "figures" / "g6_coupling_rerun.json"))["err"]
    worst = 0.0
    for kb in ("B1", "B2"):
        for k in (2, 4, 8):
            a, b = rec["%s|%d|1000" % (kb, k)], rec["%s|%d|1e+06" % (kb, k)]
            for N in a:
                for col in a[N]:
                    if a[N][col] is not None and b[N][col] is not None:
                        worst = max(worst, abs(a[N][col] - b[N][col]) / a[N][col])
    print("(R1) 記録：密度比 1e3 と 1e6 の差（全ての形・k・N・列）の最大 = %.2f %%" % (100 * worst))
    print("(R2) 記録：固定の物理の距離 δ = 1/16（d = N/16）の、帯から d セル以上の最大の誤差と、次数（密度比 1e3）")
    for kb in ("B1", "B2"):
        for k in (2, 4, 8):
            r = rec["%s|%d|1000" % (kb, k)]
            v = [r[str(N)]["d%d" % (N // 16)] for N in (128, 256, 512, 1024)]
            print("    %s・k = %d：" % (kb, k) + "  ".join("%.2e" % a for a in v) + "   次数 " + "・".join("%.2f" % np.log2(v[i] / v[i + 1]) for i in range(3)))
    print("(R3) 記録：全領域の誤差の次数（512 → 1024、密度比 1e3）。前線の幅 ∝ h^{3/4} なら、L1 は最大より 3/4、L2 は 3/8 だけ高い")
    for kb in ("B1", "B2"):
        for k in (2, 4, 8):
            r = rec["%s|%d|1000" % (kb, k)]
            o = {c: float(np.log2(r["512"][c] / r["1024"][c])) for c in ("max", "L1", "L2")}
            print("    %s・k = %d：最大 %.2f  L1 %.2f（差 %.2f）  L2 %.2f（差 %.2f）" % (kb, k, o["max"], o["L1"], o["L1"] - o["max"], o["L2"], o["L2"] - o["max"]))
    g = np.fft.fft(np.fft.ifft(gt * np.exp(-1j * C * th)))
    print("(R4) 模型（主 H、実験室の座標）と記録（B1・k = 2・1e3）の、δ = 1/32 での E(d)/E(0)・d(N/32)/d0")
    r = rec["B1|2|1000"]
    for N in (256, 512, 1024):
        x, _ = lab_kernel(g, th, int(0.37 * N / C), "H")
        up, dn = sides(x, (0, N // 32))
        print("    N = %4d：模型 %.2e  記録 %.2e" % (N, max(up[1], dn[1]) / max(up[0], dn[0]), r[str(N)]["d%d" % (N // 32)] / r[str(N)]["d0"]))
    print("(R5) 作り直した核（主 H、実験室の座標）の ρ8・ρ16 と、記録（1 回目の (F2)・(F3) と同じ量。語は 1 回目のまま）")
    for N in (256, 512, 1024):
        x, _ = lab_kernel(g, th, int(0.37 * N / C), "H")
        up, dn = sides(x, (4, 8, 16))
        E = [max(a, b) for a, b in zip(up, dn)]
        print("    N = %4d：模型 ρ8 = %.3f ρ16 = %.4f   記録 ρ8 = %.3f ρ16 = %.4f"
              % (N, E[1] / E[0], E[2] / E[1], r[str(N)]["d8"] / r[str(N)]["d4"], r[str(N)]["d16"] / r[str(N)]["d8"]))


if __name__ == "__main__":
    import sys
    record() if "--record" in sys.argv else second() if "--second" in sys.argv else main()
