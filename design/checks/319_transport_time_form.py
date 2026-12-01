"""design/319 17.2c（#367 の 21、監査 #420）：輸送の時間の形を S1 に合わせる候補の、代数の確かめ。1 つの双対の制御体積、2 回の掃過。
ソルバーは動かさない（`349_transport_bounds.py` の `two_sweeps` と同じ作りの、乱数の代数）。

記号   m⁰・m¹・m²：掃過の前・1 回目の後・2 回目の後の質量。O^s・I^s：掃過 s の流出・流入の質量、K^s：膨張の補正（K² = −K¹）。
       前提 (O′)：m^{s−1} − O^s + min(K^s, 0) ≥ 0。uⁿ：ステップの始めの速度、U^h：時間の中心の速度、η = U^h − uⁿ。
       q¹：1 回目の掃過の後の速度（いまの試作の、逐次の更新）。T_seq(uⁿ)：いまの試作の輸送（提供側の値、始めの値を使う補正）。
候補   C2（S1 の字義どおり：運ぶ値は全ての面で U^h、分割しない）
           m² u* = m⁰ uⁿ_F − (O¹ + O²) U^h_F + Σ I¹ U^h_g + Σ I² U^h_g
       C1（逐次の有界な輸送 + 面ごとの、保存する、制限つきの時間の中心化の補正）
           m² u* = m² T_seq(uⁿ)_F − Σ_出 𝓜_e θ_e ξ_e + Σ_入 𝓜_e θ_e ξ_e
           ξ_e = (提供側の U^h) − (T_seq が、その面で運んだ値：1 回目の面は uⁿ、2 回目の面は q¹)
           θ_e = min(θ_提供側, θ_受け取る側)、θ_X = min(m⁰, m¹, m²)_X / max(m⁰, m¹, m²)_X
期待（**実行の前に、このコミットに固定して push する**。20 万通り、密度比 1e3 と 1e6）
  (T1) 恒等式：θ を全て 1 にした C1 は、C2 と同じ値（相対 1e-10。W ≥ 0 かどうかに依らない）
  (T2) C1 の補正の係数：|u*_{C1} − T_seq(uⁿ)| ≤ 4 max|ξ|（全ての標本。θ_受け取る側・θ_提供側の残りは [0, 1] の乱数）
  (T3) C2 は、密度比で増える：uⁿ ≡ 0・q¹ ≡ 0・|η| ≤ 1 の標本で、|u*_{C2}| の最大が、密度比 1e3 で 100 以上、1e6 で 1e5 以上
       （質量が大きく変わる制御体積で、(O¹ + O²)/m² が密度比の程度になる）
  (T4) 質量が変わらない標本（m⁰ = m¹ = m²：純相の内部。K = 0、流入 = 流出）では、θ = 1 で、C1 = C2
  (T5) 一様な速度（uⁿ = U^h = 定数）では、C1・C2 とも、その定数（1e-12）
外れの読み：(T2) が外れれば、θ の作りでは有界にならない（候補 C1 は採れない）。(T3) が外れれば、C2 の危険の見立てが誤り。

結果（期待のコミット 7f8df06 の後）：(T1)〜(T4) は当たり（(T2) の最大 2.13、(T3) は 8.7e3・1.1e5）。**(T5) は、密度比 1e6 で外れ**（5.0e-12。
  いまの T_seq も 3.9e-12：丸めが密度比に比例する。線 1e-12 が、密度比を見込んでいなかった）。読みは design/319 の 17.2c 節。

実行：python design/checks/319_transport_time_form.py
"""

import numpy as np


def sample(rng, ratio, constant_mass=False):
    if constant_mass:
        m0 = rng.choice([1.0, 1.0 / ratio])
        o1, o2 = rng.random(2) * 0.25 * m0
        i1, i2, K1 = o1, o2, 0.0
    else:
        m0 = rng.choice([1.0, 1.0 / ratio, 1.0 / ratio + rng.random()])
        K1 = (rng.random() - 0.5) * m0
        o1 = rng.random() * (m0 + min(K1, 0.0))
        i1 = rng.random() * rng.choice([1.0, 1.0 / ratio])
    m1 = m0 - o1 + i1 + K1
    K2 = -K1
    if not constant_mass:
        if m1 + min(K2, 0.0) <= 0:
            return None
        o2 = rng.random() * (m1 + min(K2, 0.0))
        i2 = rng.random() * rng.choice([1.0, 1.0 / ratio])
    m2 = m1 - o2 + i2 + K2
    if m1 <= 1e-9 or m2 <= 1e-9:
        return None
    return m0, m1, m2, o1, i1, o2, i2, K1, K2


def step(s, un_F, un_g1, q1_g2, Uh_F, Uh_g1, Uh_g2, th_other):
    """Returns (T_seq, C1, C2, max|xi|, theta_F). g1: the donor of the sweep-1 inflow, g2: of the sweep-2 inflow.
    th_other: the other side's theta for the 4 faces (out1, in1, out2, in2), in [0, 1]."""
    m0, m1, m2, o1, i1, o2, i2, K1, K2 = s
    p1 = m0 * un_F - o1 * un_F + i1 * un_g1 + K1 * un_F
    q1 = p1 / m1
    tseq = (p1 - o2 * q1 + i2 * q1_g2 + K2 * un_F) / m2
    thF = min(m0, m1, m2) / max(m0, m1, m2)
    th = np.minimum(thF, th_other)
    xi = np.array([Uh_F - un_F, Uh_g1 - un_g1, Uh_F - q1, Uh_g2 - q1_g2])           # out1, in1, out2, in2
    c1 = tseq + (-o1 * th[0] * xi[0] + i1 * th[1] * xi[1] - o2 * th[2] * xi[2] + i2 * th[3] * xi[3]) / m2
    c1_full = tseq + (-o1 * xi[0] + i1 * xi[1] - o2 * xi[2] + i2 * xi[3]) / m2
    c2 = (m0 * un_F - (o1 + o2) * Uh_F + i1 * Uh_g1 + i2 * Uh_g2) / m2
    return tseq, c1, c2, np.abs(xi).max(), thF, c1_full


def main(nsamp=200000):
    ok = True

    def check(name, cond, text):
        nonlocal ok
        ok = ok and bool(cond)
        print("%s %s  %s" % (name, "当たり" if cond else "外れ", text))

    for ratio in (1e3, 1e6):
        rng = np.random.default_rng(20261201)
        t1 = t2 = t3 = t5 = 0.0
        n = 0
        while n < nsamp:
            s = sample(rng, ratio)
            if s is None:
                continue
            n += 1
            v = rng.random(6) * 2 - 1
            tseq, c1, c2, xm, thF, c1f = step(s, *v, rng.random(4))
            t1 = max(t1, abs(c1f - c2) / max(1.0, abs(c2)))
            if xm > 0:
                t2 = max(t2, abs(c1 - tseq) / xm)
            eta = rng.random(3) * 2 - 1                                              # u^n = 0, q1 = 0, U^h = eta
            _, c1z, c2z, _, _, _ = step(s, 0.0, 0.0, 0.0, eta[0], eta[1], eta[2], rng.random(4))
            t3 = max(t3, abs(c2z))
            _, c1u, c2u, _, _, _ = step(s, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7, rng.random(4))
            t5 = max(t5, abs(c1u - 0.7), abs(c2u - 0.7))
        t4 = 0.0
        for _ in range(20000):
            s = sample(rng, ratio, constant_mass=True)
            v = rng.random(6) * 2 - 1
            tseq, c1, c2, xm, thF, c1f = step(s, *v, np.ones(4))
            t4 = max(t4, abs(c1 - c2) / max(1.0, abs(c2)), abs(thF - 1.0))
        print("密度比 %g" % ratio)
        check("(T1)", t1 < 1e-10, "θ = 1 の C1 と C2 の相対の差の最大 %.1e" % t1)
        check("(T2)", t2 <= 4.0 + 1e-12, "|u*_C1 − T_seq| ÷ max|ξ| の最大 %.4f" % t2)
        check("(T3)", t3 >= (100 if ratio == 1e3 else 1e5), "uⁿ = 0・|η| ≤ 1 での |u*_C2| の最大 %.3g" % t3)
        check("(T4)", t4 < 1e-10, "質量が変わらない標本での、C1 と C2 の差・θ − 1 の最大 %.1e" % t4)
        check("(T5)", t5 < 1e-12, "一様な速度からのずれの最大 %.1e" % t5)
    print("全て当たり" if ok else "外れあり")


if __name__ == "__main__":
    main()
