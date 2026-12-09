"""#482 順 17：二相で、運動エネルギーの収支が閉じる輸送の形（順 4〔PR #485〕の「言えない範囲」を閉じる定式化）の自己点検。
1 次元・周期の小さい模型（ソルバーは動かさない）。

形（設計の文の 1 節）  質量 m → m′ = m − Δ𝓜（Δ𝓜_i = 𝓜_i − 𝓜_{i−1}、𝓜_i は制御体積 i の上の面の質量の流束 × Δt）。
    時間の平均を **√m の重み**で取る：ũ = (√m u + √m′ u′)/(√m + √m′)。
    恒等式【証】：½m′u′² − ½mu² = ũ (m′u′ − mu) − ½ũ² (m′ − m)（制御体積ごと）。
    (F) 流束の形：m′u′ − mu = −Δ(𝓜 ĉ)、ĉ_f = ½(ũ_L + ũ_R) − ½θ_f sgn(𝓜_f)(ũ_R − ũ_L)（θ = 0：算術平均。θ = 1：提供側）。
        エネルギー：Σ(½m′u′² − ½mu²) = −Σ_f ½θ_f |𝓜_f| (ũ_R − ũ_L)²。θ = 0 なら 0。運動量は流束の形なので保存。
    (S) 高次の歪対称の形：(m′u′ − mu) − ½ũ(m′ − m) = −N(𝓜; ũ)、N(𝓜; φ) = ½[D(𝓜 ⊙ Iφ) + Iᵀ(𝓜 ⊙ Dφ)]（I：6 点の補間、D：その面の差）。
        エネルギー：0（どんな 𝓜・m′ でも）。運動量：Σ(m′u′ − mu) = ½Σũ[(m′ − m) + D𝓜_φ]（質量が整合していれば 0）。
    どちらも u′ について線形（m′ は先に決まる）。g = √m u と置くと、θ = 0 の写像は g′ = (2I + K)⁻¹(2I − K) g（K は歪対称）：直交。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`（答えの分かっている場合。読む量は出さない）
    (T1) 恒等式：乱数の m・m′・u・u′（比 1e6）で、両辺の差が丸め（相対 1e-12）。
    (T2) 単相（m = m′ = 1、𝓜 = C 一様）：(F) の θ = 0 は、中心差分の Crank–Nicolson と同じ行列（差 1e-12）。sin の並進で、エネルギーと運動量が丸め、
         時間の誤差（N = 256 固定、C = 0.8 → 0.4 → 0.2、同じ終わりの時刻）の比が [3.6, 4.4]。
    (T3) 並進の配置（`343_h1_candidate2.geom2`：双対の質量 mm と掃過の質量 out）で、m′ = mm − out + roll(out) が次のステップの mm と丸めで一致（質量の整合）。
    (T4) 読む行の全ての組が、有限の値で最後まで通る（値は出さない）。
    (T5) (S) の単相（m = m′ = 1、𝓜 = C 一様、sin の並進 0.4、N = 256）：厳密な並進との差が 2e-3 以下（差分・補間の向きと位置の確かめ）、エネルギー・運動量が丸め。
         （(S) の D は 2 点の面の差：代数の確かめ用で、高次の精度は読まない。）
  2 段目（見込みを固定してから。引数なし）
    A：乱数の配置（N = 64、密度比 1e3・1e6、質量 = 密度、質量の流束 = 提供側の密度 × 体積の流束 q、|q| ≤ c、c = 0.2・0.45、両方の向き。
       重い相から軽いセルへの流束は、軽いセルの質量の c × 密度比 倍まで）で 1 ステップ
       (A1) (F)、θ = 0：Σm′u′² − Σmu² と Σm′u′ − Σmu が丸め。 (A2) (F)、θ ∈ [0, 1] の乱数：エネルギーの変化 = −Σ½θ|𝓜|(ũ_R − ũ_L)²（丸め）。
       (A3) (S)：エネルギーが丸め。運動量の変化 = ½Σũ[(m′ − m) + D𝓜_φ]（丸め）。 (A4) 行列 2I + K の条件数（記録）。
    B：密度の板の並進（G6 の模型と同じ配置：板 [0.2, 0.6)、密度比 1e3、C = 0.4、並進 0.4 = N ステップ、初期値 sin 2πx。厳密解は並進）
       形：(B0) θ = 0（全ての面）、(B1) 界面から 4 セル以内と切れた面で θ = 1、ほかは 0、(B2) 全ての面で θ = 1。
       (B-E) エネルギー：(B0) は全てのステップで丸め（相対 1e-10）。(B1)・(B2) は単調に減る。
       (B-M) 最大値：初期値に 1e-3 の乱数を足した本で、max|u| の増え方（N = 64、4N ステップ）。
       (B-O) 誤差の次数（N = 128 → 256 → 512、乱数なし）：全領域の最大、内部（界面から 1/16 以上）。

1 段目の記録（`--tools`。2 段目の見込みの固定より前）
  最初の `--tools` で見つけて、見込みの固定の前に直した、台本の作りの誤り（4 つ）
    (i) 小さい密な求解を多スレッドで回し、混んだ機械で 2 分たっても終わらなかった → スレッドを 1 に。
    (ii) (T2) の比べる側の行列（中心差分）の符号が逆（差 0.4）。(iii) (S) の差分 D・Dv の向きが逆（np.roll の向きの取り違え。(T5) を足して確かめる形にした）。
    (iv) 乱数の配置で m′ が負になる（質量の流束を「最小の質量の 4 倍まで」と置いた）→ 質量の流束 = 提供側の密度 × 体積の流束（|q| < 0.5）に直した。
  直した後の記録：(T1) 2.2e-16。(T2) 行列の差 0、エネルギー 7.0e-14、運動量 1.1e-13、時間の誤差の比 4.00・4.00。(T3) 8.9e-16。(T4) 有限。
    (T5) 厳密解との差 6.8e-05、エネルギー 3.5e-14、運動量 9.9e-14。全て当たり。

2 段目の見込み（道具の行のコミット `dbe3b2e` の後、実行の前に固定）
  (A1) (F)、θ = 0：エネルギーと運動量の変化が丸め（相対 1e-10 以下。密度比 1e3・1e6、c = 0.2・0.45、5 通りずつ）（強：恒等式）。
  (A2) (F)、θ 乱数：エネルギーの変化 = −Σ½θ|𝓜|(ũ_R − ũ_L)²（差 1e-10 以下）（強）。
  (A3) (S)：エネルギーが丸め。運動量の変化 = ½Σũ[(m′ − m) + Δ𝓜]（質量をわざと整合させない場合も、差 1e-10 以下）。整合している時は丸め（強）。
  (A4) cond(2I + K) は、全ての組で 5 以下（中：重い相が流れ込む軽いセルは、新しい質量が重い相で決まるので、K の成分は密度比で大きくならない）。
  (B-E) θ = 0（B0）のエネルギーの変化は、全てのステップで丸め（相対 1e-10 以下）。B1・B2 は増えない（変化 ≤ 1e-12）（強）。
  (B-M) 最大値の増え方：B0 > 1.05（中：質量のノルムは保たれるが、最大値は抑えない）。B1 ≤ 1.05（弱〜中）。B2 ≤ 1.05（強：陰的な提供側の値は凸結合【証】）。
  (B-O) 次数：B2 の全領域の最大が [0.7, 1.3]（中）。B1 の全領域の最大が [0.6, 1.4]（中）。**B1 の内部（界面から 1/16 以上）は 1.6 以下**
        （中〜弱：内部に減衰が無いので、帯が出す格子の尺度の波束が内部に届く、という順 13 の 8.4 節の読み）。B0 は記録だけ。
  外れが教えること：(A*)・(B-E) 外れ → 導出か台本の誤り。(A4) 外れ → 求解が密度比で硬くなる（値を記録して、費用の節を直す）。
  (B-M)：B0 ≤ 1.05 → この配置では最大値の問題は出ない。B1 > 1.05 → 帯（k = 4）の提供側の値だけでは足りない。
  (B-O)：B1 の内部が 1.6 を超える（2 に近い）→ この配置では、8.4 節の心配（波束が内部を汚す）は出ない。

2 段目の結果（固定 `ece3637`）：(A1)〜(A4)・(B-E)・(B-M) 当たり。**(B-O) 外れ**：B2 の全領域の最大の次数 0.55・0.54（線 [0.7, 1.3] の下）、
  B1 の内部の次数 1.68・1.64（線 1.6 以下、の上）。B1 の全領域の最大 0.78・0.82 は線の内。値：(A1) 3.4e-16、(A2) 1.6e-16、(A3) 9.0e-15・1.4e-16・8.8e-17、
  (A4) cond 1.02〜1.19、最大値の増え方 B0 1.388・B1 1.043・B2 1.000。
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # 小さい密な求解を多数回：スレッドを 1 に（混んだ機械で、多スレッドは極端に遅い）
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("c2", HERE / "343_h1_candidate2.py")
C2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C2)
PI6 = np.array([3.0, -25.0, 150.0, 150.0, -25.0, 3.0]) / 256.0


def flux_matrix(M, theta):
    """v ↦ Δ(𝓜 ĉ(v))：ĉ_i = ½(v_i + v_{i+1}) − ½θ_i sgn(𝓜_i)(v_{i+1} − v_i)（面 i は制御体積 i と i+1 の間）。"""
    n = M.size
    F = np.zeros((n, n))
    sg = np.sign(M)
    for i in range(n):
        F[i, i] += M[i] * (0.5 + 0.5 * theta[i] * sg[i])
        F[i, (i + 1) % n] += M[i] * (0.5 - 0.5 * theta[i] * sg[i])
    return F - np.roll(F, 1, axis=0)                         # (Δ F v)_i = F_i − F_{i−1}


def step_flux(u, m, M, theta):
    m1 = m - (M - np.roll(M, 1))
    a, b = np.sqrt(m) / (np.sqrt(m) + np.sqrt(m1)), np.sqrt(m1) / (np.sqrt(m) + np.sqrt(m1))
    DF = flux_matrix(M, theta)
    A = np.diag(m1) + DF * b[None, :]
    u1 = np.linalg.solve(A, m * u - DF @ (a * u))
    ut = a * u + b * u1
    return u1, m1, ut, A


def ops6(n):
    I = np.zeros((n, n))                                     # 面 i（体積 i と i+1 の間）← 体積 i−2 .. i+3
    for i in range(n):
        for o in range(6):
            I[i, (i - 2 + o) % n] = PI6[o]
    D = np.roll(np.eye(n), 1, axis=1) - np.eye(n)            # 面 i：v_{i+1} − v_i（np.roll(eye, 1, axis=1) の行 i は、列 i+1 に 1）
    Dv = np.eye(n) - np.roll(np.eye(n), -1, axis=1)          # 体積 i：F_i − F_{i−1}
    return I, D, Dv


def step_skew(u, m, m1, M):
    """(m′u′ − mu) − ½ũ(m′ − m) = −N(𝓜; ũ)。"""
    n = u.size
    I, D, Dv = ops6(n)
    Nm = 0.5 * (Dv @ (M[:, None] * I) + I.T @ (M[:, None] * D))
    a, b = np.sqrt(m) / (np.sqrt(m) + np.sqrt(m1)), np.sqrt(m1) / (np.sqrt(m) + np.sqrt(m1))
    L = Nm - 0.5 * np.diag(m1 - m)                           # ũ に掛かる行列
    A = np.diag(m1) + L * b[None, :]
    u1 = np.linalg.solve(A, m * u - L @ (a * u))
    return u1, a * u + b * u1, Nm, Dv


def cayley_cond(m, m1, M):
    s = 0.5 * (np.sqrt(m) + np.sqrt(m1))
    K = flux_matrix(M, np.zeros(M.size)) - 0.5 * np.diag(M - np.roll(M, 1))     # ũ に掛かる行列（θ = 0）：Δ(𝓜 平均) − ½Δ𝓜
    K = K / s[:, None] / s[None, :]
    return float(np.abs(K + K.T).max()), float(np.linalg.cond(2.0 * np.eye(M.size) + K)), float(np.linalg.norm(K, 2))


def random_case(n, ratio, c, seed):
    """質量 = 密度（体積 1）、質量の流束 = 提供側の密度 × 体積の流束 q（|q| ≤ c < 0.5：どのセルも、出る分は質量より小さい → m′ > 0）。"""
    rng = np.random.default_rng(seed)
    m = np.where(rng.random(n) < 0.5, 1.0, 1.0 / ratio)
    q = c * (2.0 * rng.random(n) - 1.0)                       # 面 i（体積 i と i+1 の間）の体積の流束
    M = np.where(q >= 0, m, np.roll(m, -1)) * q
    assert (m - (M - np.roll(M, 1))).min() > 0
    return m, M, rng.standard_normal(n), rng


# ------------------------------------------------------------ B：密度の板の並進 ------------------------------------------------------------
def slab_run(n, form, ratio=1e3, C=0.4, travel=0.4, noise=0.0, steps=None, k=4):
    h = 1.0 / n
    a0, b0 = 0.2, 0.6
    if steps is None:
        steps = int(round(travel * n / C))
        assert abs(steps * C * h - travel) < 1e-12, "終わりの時刻が一致しない"
    u = C2.A2.exact("dual", lambda x: C2.smooth(x, a0), n, ratio, a0, b0)
    if noise:
        u = u + noise * np.random.default_rng(0).standard_normal(n)
    a, b = a0, b0
    hist, mx, m_next_gap = [], [float(np.abs(u).max())], 0.0
    for s in range(steps):
        G = C2.geom2("dual", n, ratio, C, a, b)
        mm, out = G["mm"], G["out"]
        if form == "B0":
            th = np.zeros(n)
        elif form == "B2":
            th = np.ones(n)
        else:
            xf = (np.arange(n) + 1.5) * h
            dist = np.minimum(np.abs(np.mod(xf - a + 0.5, 1.0) - 0.5), np.abs(np.mod(xf - b + 0.5, 1.0) - 0.5))
            th = (G["cut"] | (dist <= k * h + 1e-12)).astype(float)
        e0 = float((mm * u * u).sum())
        u, m1, _, _ = step_flux(u, mm, out, th)
        hist.append((float((m1 * u * u).sum()) - e0) / e0)
        mx.append(float(np.abs(u).max()))
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
        m_next_gap = max(m_next_gap, float(np.abs(C2.geom2("dual", n, ratio, C, a, b)["mm"] - m1).max() / m1.max()))
    tr = steps * C * h
    ex = C2.A2.exact("dual", lambda x: C2.smooth(x - tr, a0), n, ratio, a0 + tr, b0 + tr)
    xc = (np.arange(n) + 1.0) * h
    dist = np.minimum(np.abs(np.mod(xc - (a0 + tr) + 0.5, 1.0) - 0.5), np.abs(np.mod(xc - (b0 + tr) + 0.5, 1.0) - 0.5))
    err = np.abs(u - ex)
    return dict(hist=np.array(hist), mx=np.array(mx), gap=m_next_gap, emax=float(err.max()), eint=float(err[dist >= 1.0 / 16].max()), tr=tr)


def tools():
    ok = {}
    rng = np.random.default_rng(1)
    m, m1 = np.exp(rng.uniform(-13.8, 0, 200)), np.exp(rng.uniform(-13.8, 0, 200))
    u, u1 = rng.standard_normal(200), rng.standard_normal(200)
    ut = (np.sqrt(m) * u + np.sqrt(m1) * u1) / (np.sqrt(m) + np.sqrt(m1))
    lhs, rhs = 0.5 * m1 * u1**2 - 0.5 * m * u**2, ut * (m1 * u1 - m * u) - 0.5 * ut**2 * (m1 - m)
    d1 = float(np.abs(lhs - rhs).max() / np.abs(lhs).max())
    ok["T1"] = d1 <= 1e-12
    print("(T1) 恒等式の両辺の差（相対）%.1e  %s" % (d1, "当たり" if ok["T1"] else "外れ"))
    n = 256
    errs, dE, dP, dmat = [], 0.0, 0.0, 0.0
    for C in (0.8, 0.4, 0.2):
        steps = int(round(0.4 * n / C))
        x = (np.arange(n) + 0.5) / n
        u = np.sin(2 * np.pi * x)
        m, M = np.ones(n), C * np.ones(n)
        e0, p0 = float((u * u).sum()), float(u.sum())
        for _ in range(steps):
            u, m1_, _, A = step_flux(u, m, M, np.zeros(n))
        cd = 0.5 * (np.roll(np.eye(n), 1, axis=1) - np.roll(np.eye(n), -1, axis=1))     # (v_{i+1} − v_{i−1})/2
        dmat = max(dmat, float(np.abs(A - (np.eye(n) + 0.5 * C * cd)).max()))
        dE, dP = max(dE, abs(float((u * u).sum()) - e0) / e0), max(dP, abs(float(u.sum()) - p0))
        k_ = 2 * np.pi / n
        ref = np.sin(2 * np.pi * x - np.sin(k_) / k_ * 2 * np.pi * 0.4)        # 中心差分の半離散の厳密解（位相の速さ sin(kh)/kh）
        errs.append(float(np.abs(u - ref).max()))
    rat = (errs[0] / errs[1], errs[1] / errs[2])
    ok["T2"] = dmat <= 1e-12 and dE <= 1e-12 and dP <= 1e-11 and all(3.6 <= r <= 4.4 for r in rat)
    print("(T2) 単相：Crank–Nicolson の行列との差 %.1e、エネルギー %.1e、運動量 %.1e、時間の誤差の比 %.2f・%.2f  %s" % (dmat, dE, dP, rat[0], rat[1], "当たり" if ok["T2"] else "外れ"))
    r = slab_run(64, "B0", steps=8)
    ok["T3"] = r["gap"] <= 1e-12
    print("(T3) 質量の整合（m′ と次のステップの mm の差、相対）%.1e  %s" % (r["gap"], "当たり" if ok["T3"] else "外れ"))
    fin = True
    for ratio in (1e3, 1e6):
        for c in (0.2, 0.45):
            m, M, u, rng = random_case(64, ratio, c, 3)
            m1 = m - (M - np.roll(M, 1))
            fin &= bool(np.isfinite(step_flux(u, m, M, rng.random(64))[0]).all() and np.isfinite(step_skew(u, m, m1, M)[0]).all() and m1.min() > 0)
    for form in ("B0", "B1", "B2"):
        fin &= bool(np.isfinite(slab_run(64, form, steps=8)["mx"]).all())
    ok["T4"] = fin
    print("(T4) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T4"] else "外れ"))
    n, C = 256, 0.2
    x = (np.arange(n) + 0.5) / n
    u = np.sin(2 * np.pi * x)
    m, M = np.ones(n), C * np.ones(n)
    e0, p0 = float((u * u).sum()), float(u.sum())
    for _ in range(int(round(0.4 * n / C))):
        u, _, _, _ = step_skew(u, m, m, M)
    e5 = float(np.abs(u - np.sin(2 * np.pi * (x - 0.4))).max())
    ok["T5"] = e5 <= 2e-3 and abs(float((u * u).sum()) - e0) / e0 <= 1e-12 and abs(float(u.sum()) - p0) <= 1e-11
    print("(T5) (S) 単相・並進 0.4：厳密解との差 %.1e（線 2e-3：向きと位置の確かめ）、エネルギー %.1e、運動量 %.1e  %s"
          % (e5, abs(float((u * u).sum()) - e0) / e0, abs(float(u.sum()) - p0), "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))


def main():
    hit = {}
    wA1 = wA2 = wA3e = wA3p = wA3c = 0.0
    conds = []
    for ratio in (1e3, 1e6):
        for c in (0.2, 0.45):
            for seed in range(5):
                m, M, u, rng = random_case(64, ratio, c, seed)
                m1 = m - (M - np.roll(M, 1))
                e0, p0 = float((m * u * u).sum()), float(np.abs(m * u).sum())
                u1, _, ut, _ = step_flux(u, m, M, np.zeros(64))
                wA1 = max(wA1, abs(float((m1 * u1 * u1).sum()) - e0) / e0, abs(float((m1 * u1).sum() - (m * u).sum())) / p0)
                th = rng.random(64)
                u1, _, ut, _ = step_flux(u, m, M, th)
                diss = -float((0.5 * th * np.abs(M) * (np.roll(ut, -1) - ut) ** 2).sum())
                wA2 = max(wA2, abs(0.5 * float((m1 * u1 * u1).sum()) - 0.5 * e0 - diss) / e0)
                dM = M - np.roll(M, 1)                                  # Σ_i N(𝓜; φ)_i = −½ Σ φ_i Δ𝓜_i（I 1 = 1 なので、補間の次数に依らない）
                for m1s in (m1, m1 * (1.0 + 0.1 * rng.random(64))):    # 質量が整合している場合と、わざと整合させない場合
                    u1, ut, Nm, Dv = step_skew(u, m, m1s, M)
                    wA3e = max(wA3e, abs(float((m1s * u1 * u1).sum()) - e0) / e0)
                    pred = 0.5 * float((ut * ((m1s - m) + dM)).sum())
                    wA3p = max(wA3p, abs(float((m1s * u1).sum() - (m * u).sum()) - pred) / p0)
                    if m1s is m1:
                        wA3c = max(wA3c, abs(float((m1s * u1).sum() - (m * u).sum())) / p0)
                conds.append((ratio, c) + cayley_cond(m, m1, M))
    hit["A1"], hit["A2"], hit["A3"] = wA1 <= 1e-10, wA2 <= 1e-10, wA3e <= 1e-10 and wA3p <= 1e-10 and wA3c <= 1e-10
    hit["A4"] = all(q[3] <= 5.0 for q in conds)
    print("A（乱数、N = 64、密度比 1e3・1e6、体積の流束 |q| ≤ c、c = 0.2・0.45、5 通りずつ）")
    print("  (A1) (F) θ = 0：エネルギー・運動量の変化（相対、最大）%.1e  %s" % (wA1, "当たり" if hit["A1"] else "外れ"))
    print("  (A2) (F) θ 乱数：エネルギーの変化 − 式（相対、最大）%.1e  %s" % (wA2, "当たり" if hit["A2"] else "外れ"))
    print("  (A3) (S) 高次：エネルギー %.1e、運動量の変化 − 式 %.1e、質量が整合している時の運動量の変化 %.1e  %s" % (wA3e, wA3p, wA3c, "当たり" if hit["A3"] else "外れ"))
    for ratio in (1e3, 1e6):
        for c in (0.2, 0.45):
            v = [q for q in conds if q[0] == ratio and q[1] == c]
            print("  (A4) 記録：比 %g、c = %g：K の歪対称からのずれ %.1e、‖K‖ %.2f〜%.2f、cond(2I + K) %.2f〜%.2f"
                  % (ratio, c, max(q[2] for q in v), min(q[4] for q in v), max(q[4] for q in v), min(q[3] for q in v), max(q[3] for q in v)))
    print("B（密度の板の並進、密度比 1e3、C = 0.4）")
    res = {(n, f): slab_run(n, f) for n in (128, 256, 512) for f in ("B0", "B1", "B2")}
    assert len({round(r["tr"], 12) for r in res.values()}) == 1
    for f in ("B0", "B1", "B2"):
        h_ = res[(256, f)]["hist"]
        o = [np.log2(res[(n, f)]["emax"] / res[(2 * n, f)]["emax"]) for n in (128, 256)]
        oi = [np.log2(res[(n, f)]["eint"] / res[(2 * n, f)]["eint"]) for n in (128, 256)]
        print("  %s：1 ステップのエネルギーの変化（相対）最大 %.1e・最小 %.1e ｜ 誤差の最大 %s（次数 %.2f・%.2f） ｜ 内部（1/16 以上）%s（次数 %.2f・%.2f）"
              % (f, h_.max(), h_.min(), "・".join("%.2e" % res[(n, f)]["emax"] for n in (128, 256, 512)), o[0], o[1],
                 "・".join("%.2e" % res[(n, f)]["eint"] for n in (128, 256, 512)), oi[0], oi[1]))
        res[(f, "o")], res[(f, "oi")] = o, oi
    hit["B-E"] = (np.abs(res[(256, "B0")]["hist"]).max() <= 1e-10 and res[(256, "B1")]["hist"].max() <= 1e-12 and res[(256, "B2")]["hist"].max() <= 1e-12)
    gr = {f: slab_run(64, f, noise=1e-3, steps=256) for f in ("B0", "B1", "B2")}
    g = {f: float(gr[f]["mx"].max() / gr[f]["mx"][0]) for f in gr}
    print("  最大値の増え方（N = 64、256 ステップ、乱数 1e-3）：" + "  ".join("%s %.3f" % (f, g[f]) for f in g))
    hit["B-M"] = g["B0"] > 1.05 and g["B1"] <= 1.05 and g["B2"] <= 1.05
    hit["B-O"] = (all(0.7 <= x <= 1.3 for x in res[("B2", "o")]) and all(x <= 1.6 for x in res[("B1", "oi")]) and all(0.6 <= x <= 1.4 for x in res[("B1", "o")]))
    print("  " + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in hit.items()))


if __name__ == "__main__":
    tools() if "--tools" in sys.argv else main()
