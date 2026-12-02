"""#482 順 48：G1（#469 で成立した物）の範囲を広げる ―― (a) すべり壁、(b) 角、(c) 3 次元。門つき（`_template.entry`）。
土台：成立した G1 の作用素（`prototypes/g1/compact_y.py` の `build`：内部 6 次・端 3 次のコンパクトな対。`D = (Δ T)/(H_c h)`、`G = −H_v⁻¹ Dᵀ H_c`：同ファイルの 5〜6 行と 48〜52 行）と、
この台本の中の導出。試作のすべり壁（#469 の W-s）の粘性は鏡像の Padé（`prototypes/g1/walls_sbp.py` の 73〜80 行）、製造解 M1・M2 は三角関数（`prototypes/g1/formal.py` の 27 行）。

定式化（頭の注に固定する式）
  (S) すべり壁の、壁に平行な成分 u（壁の向きにはセル中心）の粘性：応力 τ = G u を内部の頂点で作り、**壁の頂点の応力を 0 と置く**（自然な境界条件）：
        L_u^slip = D_int G_int（D_int：壁の頂点を除いた発散、G_int：内部の頂点の勾配）。これは、射影の D G と同じ行列。
      【証】H_c L_u^slip = −G_intᵀ H_v,int G_int：対称・半負定値、零空間は定数だけ。壁に垂直な成分 v は、粘着壁と同じ L_v = (G D) の内部の行（壁の値 0）。
  (T) テンソル積【証】：各向きの対が H_v D_cv + D_vcᵀ H_c = 0（内部の頂点。壁の法線の速度 0）を満たせば、2・3 次元の
        D = [D_x ⊗ I ⊗ I, I ⊗ D_y ⊗ I, I ⊗ I ⊗ D_z]、重み H_u = H_v ⊗ H_c ⊗ H_c（ほかも同様）、H_p = H_c ⊗ H_c ⊗ H_c
      は、G = −H⁻¹ Dᵀ H_p = [G_x ⊗ I ⊗ I; …] を満たす（クロネッカー積の転置と積の規則だけ）。角（壁と壁）でも、追加の条件は無い。
      したがって、D G は H_p で対称・半負定値、零空間は定数、射影は冪等で発散 0、Σ H_p (D w) = 0（壁の法線の速度 0）。
  (N) 自動的には成り立たない事：運動量の制御体積（双対）の流束の発散 0。必要十分な条件は、補間 I（頂点 → 中心）について
        S = Iᵀ H_c D_vc が、内部の頂点の上で歪対称（S + Sᵀ = 0）。
      【証】双対の発散 D_cv（= −H_v⁻¹ D_vcᵀ H_c）と、随伴の補間 I′ = H_v⁻¹ Iᵀ H_c について、D_cv I = I′ D_vc ⇔ D_vcᵀ H_c I + Iᵀ H_c D_vc = 0。

2 段の実行
  1 段目 `--tools`
    (T1) (S) の性質：H_c L_u^slip の対称（相対 1e-12）、最大の固有値 ≤ 1e-9、零空間は定数（L 1 = 0、2 番目の固有値 < −1）。L_u^slip と射影の D G の差 = 0。
    (T2) (T) の恒等式（2 次元 N = 12、3 次元 N = 8〔`build` が受ける最小の大きさ。恒等式は代数なので、端の精度は要らない〕、4 辺・6 面とも壁）：G とクロネッカー積の式の差、H_p D G の対称、Σ H_p D w、射影の冪等・発散（どれも 1e-10）。
    (T3) 答えの分かっている行：粘着壁の L_u = D G（全ての頂点）の Poisson（#523 の前の記録：`design/268_g1_wall_closure.md` の 8.2 節の V3 の 6 次の対の値 3.99）と同じ読み方で、
         コンパクトな対でも傾きが [3.6, 4.4]（対称性のない解。N = 64 → 128 → 256）。
    (S1 感度) 壁の流束の誤りが見える事：すべり壁の Poisson で、壁の隣の頂点の勾配に ε h³ の誤りを足すと、数値解の変化が ε に比例（ε を 2 倍で [1.9, 2.1] 倍）し、その傾きが [3.6, 4.4]、
         ε = 100 での変化が、元の誤差より大きい（読みに現れる大きさ）。（最初の形〔最大の誤差どうしの差〕は、比が 2.21 で外れた：最大の誤差の差は ε に比例しない。数値解の差に替えた。）
    (T4) 通し（値は出さない）：読む行の全ての組を N = 16・32 で。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。1 秒未満。1 回目は `build` が N = 6 を受けず停止、2 回目は (S1 感度) が外れ〔上の注〕、3 回目：）
    (T1) すべり壁の L_u：対称 2.2e-16、最大の固有値 2.4e-12、L1 = 5.5e-12、2 番目の固有値 -9.87  当たり
    (T2) テンソル積（2 次元 N = 12、3 次元 N = 8）：2 次元 随伴 2.2e-16、対称 5.4e-17、ガウス 4.1e-18、発散 4.0e-13、冪等 1.2e-14、最大の固有値 8.8e-16、2 番目 -6.8e-02 ｜ 3 次元 随伴 1.8e-16、対称 8.5e-17、ガウス 2.1e-19、発散 5.9e-13、冪等 1.9e-14、最大の固有値 6.7e-16、2 番目 -2.1e-02  当たり
    (T3) 粘着壁の L_u（壁の値 0、対称性のない解）の傾き 3.98・3.99  当たり
    (S1 感度) 壁の隣の頂点の流束の誤り ε h³：数値解の変化の比（ε 2 倍）2.00・2.00・2.00、傾き 3.98・3.99、ε = 100 の変化 ÷ 元の誤差 11・11・11  当たり
    (T4) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (S1 感度) 当たり  (T4) 当たり
    **見えてしまった値（申告）**：(S1 感度) の「ε = 100 の変化 ÷ 元の誤差」が 3 つの格子で同じ 11 だったので、読む行 (W1)（すべり壁・対称性のない解）の傾きが、変化の傾き（3.98・3.99）と同じと分かってしまった。
      (W1) は、見込みを置く前に値を知っていた行として扱う（当たり外れに数えない）。

  2 段目（引数なし。門を通る）の見込み（道具の記録と同じコミット f52c6e3 に入れた〔手順では別のコミットにする所。実行より前である事は同じ〕。線は動かさない。傾きは N = 64 → 128 → 256 の 2 つ、最大の誤差）
    (W1)〔値を知っていた行〕すべり壁の L_u^slip、対称性のない解（u′ = 0 だが u‴ ≠ 0）：傾きが [3.6, 4.4]。
    (W2) 同、鏡像について対称な解（cos）：傾きが 2 つとも 4.5 以上（端の打ち切りの主な項が消える）。**当たれば、#469 の W-s の「傾き 4.5〜5.1」は、製造解 M1・M2 が三角関数（鏡像について対称）である事で説明できる。**
    (W3) 壁に垂直な成分 L_v：対称性のない解（v = 0 だが v″ ≠ 0）で [3.6, 4.4]、対称な解（sin）で 4.5 以上。
    (W4) 試作のすべり壁の粘性（鏡像の Padé）：対称な解で [3.6, 4.4]、**対称性のない解で [2.6, 3.4]**（鏡像の延長が 3 階微分で折れるので、4 次の式が 1 次分を失う）。
    (X2) 角（4 辺が壁の 2 次元の射影の模型、対称性のない解、N = 16・24・32・48）：最大の誤差の傾き（24 → 48）が [3.4, 4.6]（角でも「端の次数 + 1」）。
    (X3) (N) の条件：補間 I を「状態の 2 点の平均」にすると、S = Iᵀ H_c D_vc の歪対称からのずれ（内部の頂点の塊、相対）が、壁から 10 行以内で 1e-3 以上、それより内側の塊で 1e-10 以下。
         補間を「面の値 T q の 2 点の平均」（I = I₂ T）にすると、ずれが全体で 1e-10 以下（S = Tᵀ(I₂ᵀΔ)T：歪対称の合同変換）。
    読み方（先に決める）
      W2・W3 が当たり → 「すべり壁では、全体の次数は、一般には端の次数 + 1（4 次）、解が鏡像について対称な時は 5 次以上。W-s の読みは、対称性のない製造解で 4 次を見るのが筋」。
      W4 が当たり → 「試作のすべり壁の粘性（鏡像の Padé）は、対称性のない解では 3 次。SBP の対から作る L_u^slip は 4 次」。外れ → 外れた行を事実として書く。

  2 段目の実行の記録（f52c6e3 の後。門を通して流した。3 秒）
    (W1 すべり壁 L_u・対称性なし) 誤差 5.569e-07・3.583e-08・2.262e-09、傾き 3.96・3.99
    (W2 すべり壁 L_u・対称) 誤差 6.912e-06・4.036e-07・2.481e-08、傾き 4.10・4.02
    (W3 L_v・対称性なし) 誤差 1.784e-06・1.090e-07・6.722e-09、傾き 4.03・4.02
    (W3 L_v・対称) 誤差 4.343e-06・1.445e-07・4.586e-09、傾き 4.91・4.98
    (W4 鏡像の Padé・対称) 誤差 6.022e-07・3.769e-08・2.356e-09、傾き 4.00・4.00
    (W4 鏡像の Padé・対称性なし) 誤差 7.016e-04・1.759e-04・4.403e-05、傾き 2.00・2.00
    (X2) 角（4 辺が壁、N = 16・24・32・48）：誤差 2.790e-04・6.388e-05・2.200e-05・4.298e-06、傾き（24 → 48）3.89、（16 → 32）3.66
    (X3) 歪対称からのずれ（壁の近く・内側）：状態の平均 N = 32：2.54e-01・1.31e-10、N = 64：2.54e-01・1.31e-10 ｜ 面の値の平均 N = 32：5.13e-16・3.42e-16、N = 64：5.13e-16・3.42e-16
    まとめ：(W1（値を知っていた）) 当たり  (W2) 外れ  (W3) 当たり  (W4) 外れ  (X2) 当たり  (X3) 外れ
    当たり 2（W3・X2）、値を知っていた行 1（W1：当たり）、外れ 3（W2・W4・X3）。**外れの事実（先に書く）**
      (W2) すべり壁の L_u^slip は、鏡像について対称な解でも 4 次（4.10・4.02）。D の見込み（4.5 以上）は外れ。壁に垂直な成分 L_v は、対称な解で 5 次（4.91・4.98：W3）。
           ⇒ 「#469 の W-s の傾き 4.5〜5.1 は、製造解の対称性で説明できる」とは、書かない（u 型は 4 次のまま。v 型が 5 次になる事と矛盾はしない、まで）。
      (W4) 鏡像の Padé は、対称な解で 4 次（4.00・4.00：見込みどおり）、**対称性のない解で 2 次（2.00・2.00）**。D の見込み（[2.6, 3.4]：3 次）より 1 次低い。
      (X3) 状態の 2 点の平均：壁から 10 行以内のずれ 0.254（線 1e-3 以上：見込みどおり）、内側 1.31e-10（線 1e-10 以下を、わずかに超えた：壁の閉じ方の影響が、T = A⁻¹ を通じて内側に指数的に残る分）。
           面の値の 2 点の平均：5.1e-16・3.4e-16（見込みどおり）。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

import numpy as np  # noqa: E402

from prototypes.g1 import compact_y  # noqa: E402

NS = (32, 64, 128, 256)


def ops1(n):
    """コンパクトな対の 1 次元の作用素。Dint：(N × (N − 1))、Gint：((N − 1) × N)、Dfull・Gfull：壁の頂点を含む。"""
    B = compact_y.build(n)
    h = 1.0 / n
    Hc, Hv = B["Hc"], B["Hv"]
    Dint, Gint = B["Dy"], B["Gy"]
    # 壁の頂点を含む D・G（粘着壁の L_u = D G）は、build の Lu = Dfull @ Gfull から直接は取れないので、Lu をそのまま使う
    return {"h": h, "Hc": Hc, "Hv": Hv, "Dint": Dint, "Gint": Gint, "Lu_noslip": B["Lu"], "Lv": B["Lv"], "Lu_slip": Dint @ Gint}


def pade_mirror(n):
    """試作のすべり壁の粘性（鏡像の Padé）：`prototypes/g1/walls_sbp.py` の 73〜79 行と同じ式。"""
    h = 1.0 / n
    d2u = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
    d2u[0, 0] += 1.0
    d2u[-1, -1] += 1.0
    return np.linalg.solve(np.eye(n) + d2u / 12.0, d2u / h**2)


# 解（y ∈ [0, 1]）。u 型：u′ = 0（壁）。v 型：v = 0（壁）。
def u_sym(y):
    return np.cos(np.pi * y) + 0.3 * np.cos(3 * np.pi * y), -(np.pi**2) * np.cos(np.pi * y) - 0.3 * 9 * np.pi**2 * np.cos(3 * np.pi * y)


def u_ns(y):
    p = y**2 * (1 - y) ** 2
    p1 = 2 * y * (1 - y) ** 2 - 2 * y**2 * (1 - y)
    p2 = 2 * (1 - y) ** 2 - 8 * y * (1 - y) + 2 * y**2
    return p * np.exp(y) + 0.3, (p2 + 2 * p1 + p) * np.exp(y)


def v_sym(y):
    return np.sin(np.pi * y) + 0.3 * np.sin(3 * np.pi * y), -(np.pi**2) * np.sin(np.pi * y) - 0.3 * 9 * np.pi**2 * np.sin(3 * np.pi * y)


def v_ns(y):
    q, q1, q2 = y * (1 - y), 1 - 2 * y, -2.0
    return q * np.exp(2 * y), (q2 + 4 * q1 + 4 * q) * np.exp(2 * y)


def bvp_error(L, y, sol, bc=None):
    """(L − I) w = w″ − w を解き、最大の誤差を返す。bc：右辺に足す、壁の値の項（粘着壁）。"""
    w, w2 = sol(y)
    rhs = w2 - w
    if bc is not None:
        rhs = rhs - bc
    num = np.linalg.solve(L - np.eye(L.shape[0]), rhs)
    return float(np.abs(num - w).max())


def slopes(e):
    return [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


def row(kind, sol, ns=NS):
    e = []
    for n in ns:
        o = ops1(n)
        yc, yv = (np.arange(n) + 0.5) * o["h"], np.arange(1, n) * o["h"]
        if kind == "u_slip":
            L = o["Lu_slip"]
            e.append(bvp_error(L, yc, sol))
        elif kind == "u_mirror":
            e.append(bvp_error(pade_mirror(n), yc, sol))
        elif kind == "v":
            e.append(bvp_error(o["Lv"], yv, sol))
        else:
            raise ValueError(kind)
    return e


def kron_ops(n, dim):
    """4 辺（6 面）が壁の、テンソル積の発散・勾配・重み。未知数は内部の法線の速度だけ。"""
    o = ops1(n)
    Dn, Gn, Hc, Hvi = o["Dint"], o["Gint"], o["Hc"], o["Hv"][1:n]
    Ic, Iv = np.eye(n), np.eye(n - 1)

    def kr(*ms):
        out = ms[0]
        for m in ms[1:]:
            out = np.kron(out, m)
        return out

    if dim == 2:
        D = np.hstack([kr(Dn, Ic), kr(Ic, Dn)])
        Gk = np.vstack([kr(Gn, Ic), kr(Ic, Gn)])
        Hvel = np.concatenate([np.kron(Hvi, Hc), np.kron(Hc, Hvi)])
        Hp = np.kron(Hc, Hc)
    else:
        D = np.hstack([kr(Dn, Ic, Ic), kr(Ic, Dn, Ic), kr(Ic, Ic, Dn)])
        Gk = np.vstack([kr(Gn, Ic, Ic), kr(Ic, Gn, Ic), kr(Ic, Ic, Gn)])
        Hvel = np.concatenate([kr(Hvi, Hc, Hc), kr(Hc, Hvi, Hc), kr(Hc, Hc, Hvi)])
        Hp = kr(Hc, Hc, Hc)
    return D, Gk, Hvel, Hp


def tensor_defects(n, dim):
    D, Gk, Hvel, Hp = kron_ops(n, dim)
    G = -(D.T * Hp) / Hvel[:, None]
    A = D @ G
    HA = Hp[:, None] * A
    rng = np.random.default_rng(dim)
    w = rng.standard_normal(D.shape[1])
    p = np.linalg.lstsq(A, D @ w, rcond=None)[0]
    u1 = w - G @ p
    p2 = np.linalg.lstsq(A, D @ u1, rcond=None)[0]
    ev = np.linalg.eigvalsh(0.5 * (HA + HA.T))
    return {"随伴": float(np.abs(G - Gk).max() / np.abs(Gk).max()), "対称": float(np.abs(HA - HA.T).max() / np.abs(HA).max()),
            "ガウス": abs(float(Hp @ (D @ w))) / float(np.abs(w).sum()), "発散": float(np.abs(D @ u1).max()), "冪等": float(np.abs(G @ p2).max()),
            "最大の固有値": float(ev[-1]), "2 番目": float(ev[-2])}


def tools():
    ok = {}
    w1 = []
    for n in (32, 64):
        o = ops1(n)
        HL = o["Hc"][:, None] * o["Lu_slip"]
        ev = np.linalg.eigvalsh(0.5 * (HL + HL.T) / o["Hc"].mean())
        w1.append((float(np.abs(HL - HL.T).max() / np.abs(HL).max()), float(ev[-1]), float(np.abs(o["Lu_slip"] @ np.ones(n)).max()), float(ev[-2])))
    ok["T1"] = all(a <= 1e-12 and b <= 1e-9 and c <= 1e-8 and d < -1.0 for a, b, c, d in w1)
    print("(T1) すべり壁の L_u：対称 %.1e、最大の固有値 %.1e、L1 = %.1e、2 番目の固有値 %.2f  %s" % (*np.array(w1).max(0)[:3], max(x[3] for x in w1), "当たり" if ok["T1"] else "外れ"))
    t2 = {dim: tensor_defects(12 if dim == 2 else 8, dim) for dim in (2, 3)}
    ok["T2"] = all(max(v["随伴"], v["対称"], v["ガウス"], v["発散"], v["冪等"]) <= 1e-10 and v["最大の固有値"] <= 1e-9 and v["2 番目"] < -1e-3 for v in t2.values())
    print("(T2) テンソル積（2 次元 N = 12、3 次元 N = 8）：" + " ｜ ".join("%d 次元 %s" % (k, "、".join("%s %.1e" % (a, b) for a, b in v.items())) for k, v in t2.items()) + "  %s" % ("当たり" if ok["T2"] else "外れ"))
    e3 = []
    for n in (64, 128, 256):
        o = ops1(n)
        yc = (np.arange(n) + 0.5) * o["h"]
        # 粘着壁：u(0) = g0、u(1) = g1。データの項 D H_v⁻¹(e_N g_N − e_0 g_0) は、定数 1 への作用から作る（L_noslip 1 = −データの項の係数）
        w, w2 = v_ns(yc)                                             # v_ns は壁で 0：データの項は要らない
        e3.append(float(np.abs(np.linalg.solve(o["Lu_noslip"] - np.eye(n), w2 - w) - w).max()))
    s3 = slopes(e3)
    ok["T3"] = all(3.6 <= x <= 4.4 for x in s3)
    print("(T3) 粘着壁の L_u（壁の値 0、対称性のない解）の傾き %s  %s" % ("・".join("%.2f" % x for x in s3), "当たり" if ok["T3"] else "外れ"))
    d1, d2 = [], []
    for n in (64, 128, 256):
        o = ops1(n)
        dv = np.zeros(n - 1)
        dv[0] = o["h"] ** 3                                           # 壁の隣の頂点の勾配の誤り（ε = 1 あたり）
        resp = np.linalg.solve(o["Lu_slip"] - np.eye(n), -o["Dint"] @ dv)   # 数値解の変化（ε に厳密に比例）
        d1.append(float(np.abs(50.0 * resp).max()))
        d2.append(float(np.abs(100.0 * resp).max()))
    lin = [b / a for a, b in zip(d1, d2)]
    ss = slopes(d2)
    base = row("u_slip", u_ns, ns=(64, 128, 256))
    vis = [d / b for d, b in zip(d2, base)]
    ok["S1 感度"] = all(1.9 <= x <= 2.1 for x in lin) and all(3.6 <= x <= 4.4 for x in ss) and min(vis) >= 1.0
    print("(S1 感度) 壁の隣の頂点の流束の誤り ε h³：数値解の変化の比（ε 2 倍）%s、傾き %s、ε = 100 の変化 ÷ 元の誤差 %s  %s" % (
        "・".join("%.2f" % x for x in lin), "・".join("%.2f" % x for x in ss), "・".join("%.2g" % x for x in vis), "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for kind, sol in (("u_slip", u_sym), ("u_slip", u_ns), ("u_mirror", u_sym), ("u_mirror", u_ns), ("v", v_sym), ("v", v_ns)):
        fin = fin and all(math.isfinite(x) and x > 0 for x in row(kind, sol, ns=(16, 32)))
    ok["T4"] = bool(fin)
    print("(T4) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def corner_error(n):
    """4 辺が壁の 2 次元の射影の模型（対称性のない解）。最大の誤差。"""
    o = ops1(n)
    D, Gk, Hvel, Hp = kron_ops(n, 2)
    h = o["h"]
    xv, xc = np.arange(1, n) * h, (np.arange(n) + 0.5) * h

    def A(x, k):
        p = x**2 * (1 - x) ** 2
        p1 = 2 * x * (1 - x) ** 2 - 2 * x**2 * (1 - x)
        return p * np.exp(k * x), (p1 + k * p) * np.exp(k * x)

    Ax_v, dAx_v = A(xv, 1.0)
    Ax_c, dAx_c = A(xc, 1.0)
    By_v, dBy_v = A(xv, 2.0)
    By_c, dBy_c = A(xc, 2.0)
    u = np.kron(Ax_v, dBy_c)                                           # u = ψ_y（x は内部の頂点、y は中心）
    v = -np.kron(dAx_c, By_v)                                          # v = −ψ_x
    a_v, da_v = A(xv, 0.5)
    a_c, da_c = A(xc, 0.5)
    b_v, db_v = A(xv, 1.5)
    b_c, db_c = A(xc, 1.5)
    us = u + np.kron(da_v, b_c)                                        # + φ_x、φ = a(x) b(y)
    vs = v + np.kron(a_c, db_v)
    w = np.concatenate([us, vs])
    G = -(D.T * Hp) / Hvel[:, None]
    pr = np.linalg.lstsq(D @ G, D @ w, rcond=None)[0]
    proj = w - G @ pr
    return float(np.abs(proj - np.concatenate([u, v])).max())


def skew_defect(n, mode):
    """S = Iᵀ H_c D_vc（内部の頂点の塊）の、歪対称からのずれ（相対）。壁の近く（10 行以内）と、内側。"""
    B = compact_y.build(n)
    h = 1.0 / n
    Hc = B["Hc"]
    Dint = B["Dy"]                                                     # N × (N − 1)
    I2 = np.zeros((n, n + 1))
    for j in range(n):
        I2[j, j] = I2[j, j + 1] = 0.5
    if mode == "state":
        I = I2[:, 1:n]
    else:
        Dl = np.zeros((n, n + 1))
        for j in range(n):
            Dl[j, j], Dl[j, j + 1] = -1.0, 1.0
        # D_full = (Dl T)/(H_c h) から T を復元：T は Dl の 1 次の和分で決まる（T の 0 行目は e_0）
        Dfull = np.zeros((n, n + 1))
        Dfull[:, 1:n] = Dint
        # 壁の頂点の列は build が返さないので、T q の差分 = H_c h D q を、内部の頂点の状態だけに当てる（壁の値 0）
        Tq = np.zeros((n + 1, n - 1))
        Tq[1:, :] = np.cumsum((Hc * h)[:, None] * Dint, axis=0)        # (T q)_j = Σ_{c<j} H_c h (D q)_c（(T q)_0 = q_0 = 0）
        I = I2 @ Tq
    S = I.T @ (Hc[:, None] * Dint)
    A = np.abs(S + S.T)
    sc = np.abs(S).max()
    m = n - 1
    near = np.zeros((m, m), bool)
    near[:10, :] = near[-10:, :] = near[:, :10] = near[:, -10:] = True
    return float(A[near].max() / sc), float(A[~near].max() / sc)


def main():
    res = {}
    R = {}
    for name, kind, sol in (("W1 すべり壁 L_u・対称性なし", "u_slip", u_ns), ("W2 すべり壁 L_u・対称", "u_slip", u_sym), ("W3 L_v・対称性なし", "v", v_ns), ("W3 L_v・対称", "v", v_sym),
                            ("W4 鏡像の Padé・対称", "u_mirror", u_sym), ("W4 鏡像の Padé・対称性なし", "u_mirror", u_ns)):
        e = row(kind, sol, ns=(64, 128, 256))
        R[name] = slopes(e)
        print("(%s) 誤差 %s、傾き %s" % (name, "・".join("%.3e" % x for x in e), "・".join("%.2f" % x for x in R[name])))
    res["W1（値を知っていた）"] = all(3.6 <= x <= 4.4 for x in R["W1 すべり壁 L_u・対称性なし"])
    res["W2"] = all(x >= 4.5 for x in R["W2 すべり壁 L_u・対称"])
    res["W3"] = all(3.6 <= x <= 4.4 for x in R["W3 L_v・対称性なし"]) and all(x >= 4.5 for x in R["W3 L_v・対称"])
    res["W4"] = all(3.6 <= x <= 4.4 for x in R["W4 鏡像の Padé・対称"]) and all(2.6 <= x <= 3.4 for x in R["W4 鏡像の Padé・対称性なし"])
    ce = [corner_error(n) for n in (16, 24, 32, 48)]
    sl = math.log(ce[1] / ce[3]) / math.log(2.0)
    res["X2"] = 3.4 <= sl <= 4.6
    print("(X2) 角（4 辺が壁、N = 16・24・32・48）：誤差 %s、傾き（24 → 48）%.2f、（16 → 32）%.2f" % ("・".join("%.3e" % x for x in ce), sl, math.log2(ce[0] / ce[2])))
    d = {(n, m): skew_defect(n, m) for n in (32, 64) for m in ("state", "face")}
    res["X3"] = all(d[(n, "state")][0] >= 1e-3 and d[(n, "state")][1] <= 1e-10 and max(d[(n, "face")]) <= 1e-10 for n in (32, 64))
    print("(X3) 歪対称からのずれ（壁の近く・内側）：状態の平均 %s ｜ 面の値の平均 %s" % (
        "、".join("N = %d：%.2e・%.2e" % (n, *d[(n, "state")]) for n in (32, 64)), "、".join("N = %d：%.2e・%.2e" % (n, *d[(n, "face")]) for n in (32, 64))))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in res.items()))


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
