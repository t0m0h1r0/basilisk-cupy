"""design/180（V-5b）：軽い相の内部の Δt 型の機構の確かめ（F の依頼 2026-12-02、行 G2）。
これまでに除けた物：輸送の u⋆ の誤差（帰属 T）、修正の段の粘度・質量の時刻、修正の段の加速度の形（lie の形でも同じ値：a = 5.99 対 6.25）。
**仮説（D。この確かめの対象）**：これは時間積分の誤差ではない。界面の近く（折れ）の**空間**の誤差 E(h) が、界面の格子の中の位置
（1 ステップに C h ずつ進む）に依り、時間刻みがその変化を 1 周期に 1/C 点で拾うので、E ≈ h^p F(C)、F(C) ≈ F₀ + F₁ C となり、
格子を固定した Δt の列では「Δt に比例、係数 ∝ h^{p−1}」に見える。p = 2（折れが無い）なら (a)、p ≈ 1〜1.5（折れ）なら (b)。
**予測・読みは、流す前に、このコミットに固定して push する。**

(P) 帰属（lie の形：輸送 K-A → 輸送の後の状態から粘性の SDIRK2。密度比 1e3・粘度比 55。線形の重ね合わせ：`180_v5b_lte_attribution.py` と同じ方法）
    d_T = SD(T(u_ex)) − SD(厳密解の純粋な並進)：輸送の誤差の分。 d_V = SD(厳密解の純粋な並進) − u_ex(t + τ)：粘性の 1 ステップを
    厳密な場に当てた誤差（粘性の作用素の空間の打ち切り誤差〔界面の位置に依る〕と、SDIRK2 の時間の誤差）。d_T + d_V = 全部。
    変種：none・T（d_T を引く）・V（d_V を引く）・all（道具）。
    読み（軽い相の内部の語）：引いて (0) か (a)、または NOISE（粗・細とも）→「源（引くと消える）」。(b) のまま →「源でない」。それ以外 → 書かない。
    予測（中）：(P1) V は源（引くと消える）。(P2) T は源でない。
(R) 関係 s = 2^{p−1}（S1 + P1b。(密度比, 粘度比) = (1e3, 55)・(1e3, 1)・(1, 55)。領域は重い相の内部・軽い相の内部、最大のノルム）
    p：C = 0.25 を固定した、厳密解との差の次数（N = 128 → 256、T = 0.25）。 s：Δt の係数の大きさの比（粗／細。(S3) の決まり）。
    s が決まる行（語が (a)・(b)・(c)・線の間）について、|log2 s − (p − 1)| <= 0.35 なら「合う」。
    予測（弱い〜中）：s が決まる行の全てで合う。
読み（固定）  (P1)・(P2) が当たり、(R) が全ての行で合う →「この模型で、軽い相の内部の Δt 型は、時間積分の誤差ではなく、界面の近くの
    空間の誤差が界面の位置とともに変わる分を、時間刻みが拾ったもの。粘性の 1 ステップの、厳密な場に対する誤差を引くと消える」。
    どれかが外れ → 外れた行を書き、この文は書かない。
実行：python design/checks/180_v5b_position_sampling.py [--workers 12]   （1 分ほど）
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util          # noqa: E402
import math                    # noqa: E402
import pathlib                 # noqa: E402
import sys                     # noqa: E402

import numpy as np             # noqa: E402

_here = pathlib.Path(__file__)
_spec = importlib.util.spec_from_file_location("v5b", _here.with_name("180_v5b_time_form.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

T, MUH = 0.25, 2e-3
REG = ("重い相の内部", "軽い相の内部", "帯")
CASES = ((1e3, 55.0), (1e3, 1.0), (1.0, 55.0))


def exact(n, ratio, props, md, a, b, t):
    return V.HM.dual_average(lambda x: V.shape(x, a, md), n, ratio, a, b) * math.exp(-md[0] * t)


def lie(u, n, ratio, C, a, b, props, us=None):
    h = 1.0 / n
    tau = C * h
    G0, G2 = V.setup(n, ratio, C, a, b, *props), V.setup(n, ratio, C, a + C * h, b + C * h, *props)
    m2 = G2["mm"]
    if us is None:
        us = V.transport(u, G0, m2, C, "KA")
    P2 = np.diag(m2) - V.GAM * tau * G2["L"]
    U1 = np.linalg.solve(P2, m2 * us)
    return np.linalg.solve(P2, m2 * us + (1.0 - V.GAM) * tau * (G2["L"] @ U1))


def job(args):
    kind, ratio, vr, n, k, var = args
    steps = 128 * 2 ** k
    C = T * n / steps
    h = 1.0 / n
    tau = C * h
    props = (MUH, MUH / vr)
    md = V.mode(ratio, *props)
    a, b, t = V.A0, V.B0, 0.0
    u = exact(n, ratio, props, md, a, b, 0.0)
    for _ in range(steps):
        if kind == "s1":
            u, _ = V.s1_step(u, n, ratio, C, a, b, props, "P1b")
        else:
            new = lie(u, n, ratio, C, a, b, props)
            if var != "none":
                u0 = exact(n, ratio, props, md, a, b, t)
                us_ex = exact(n, ratio, props, md, a + C * h, b + C * h, t)
                sv = lie(u0, n, ratio, C, a, b, props, us=us_ex)
                dV = sv - exact(n, ratio, props, md, a + C * h, b + C * h, t + tau)
                dT = lie(u0, n, ratio, C, a, b, props) - sv
                new = new - {"T": dT, "V": dV, "all": dT + dV}[var]
            u = new
        a, b, t = a + C * h, b + C * h, t + tau
    ex = exact(n, ratio, props, md, a, b, t)
    reg = V.regions(n, a, b)
    return args, dict(u=u, a=a, b=b, err={r: float(np.abs(u - ex)[reg[r]].max()) for r in REG})


def classify(fields):
    out = {}
    for reg in REG:
        sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
        cf = [[r["u"][sel[n]] for r in fields[n]] for n in (128, 256)]
        fl = [V.DC.noise_floor(c[3], c[3]) for c in cf]
        c = V.DC.classify(cf[0], cf[1], T / 128, floors=fl, kind="max")
        out[reg] = (c["word"] + ("（s = %.2f）" % c["s"] if "s" in c else ""), c.get("s"), c["info"][1]["a"],
                    c["coarse"] == c["fine"] == "NOISE")
    return out


def main(workers):
    from concurrent.futures import ProcessPoolExecutor
    jobs = [("lie", 1e3, 55.0, n, k, v) for n in (128, 256) for k in range(4) for v in ("none", "T", "V", "all")]
    jobs += [("s1", r, v, n, k, "none") for (r, v) in CASES for n in (128, 256) for k in range(4)]
    with ProcessPoolExecutor(workers) as ex:
        res = dict(ex.map(job, jobs, chunksize=1))
    ok = True
    print("(P) lie の形、密度比 1e3・粘度比 55")
    words = {}
    for v in ("none", "T", "V", "all"):
        t = classify({n: [res[("lie", 1e3, 55.0, n, k, v)] for k in range(4)] for n in (128, 256)})
        words[v] = t
        print("   %-5s " % v + "  ".join("%s：%s a = %.3e" % (reg, t[reg][0], t[reg][2]) for reg in REG), flush=True)
    errall = max(max(res[("lie", 1e3, 55.0, n, k, "all")]["err"].values()) for n in (128, 256) for k in range(4))
    print("   道具：all で厳密解との差の最大 %.1e" % errall)

    def read(v):
        w, _, _, noise = words[v]["軽い相の内部"]
        if noise or w.startswith("(0)") or w.startswith("(a)"):
            return "源（引くと消える）"
        return "源でない（引いても残る）" if w.startswith("(b)") else "書かない"
    p1, p2 = read("V").startswith("源（"), read("T").startswith("源でない")
    print("(P1) %s：V は %s   (P2) %s：T は %s" % ("当たり" if p1 else "外れ", read("V"), "当たり" if p2 else "外れ", read("T")))
    ok &= p1 and p2 and errall <= 1e-9
    print("(R) s = 2^(p−1)（S1 + P1b）")
    rall = True
    for (r, v) in CASES:
        t = classify({n: [res[("s1", r, v, n, k, "none")] for k in range(4)] for n in (128, 256)})
        for reg in REG[:2]:
            e1, e2 = res[("s1", r, v, 128, 0, "none")]["err"][reg], res[("s1", r, v, 256, 1, "none")]["err"][reg]
            p = math.log2(e1 / e2)
            s = t[reg][1]
            if s is None:
                print("   密度比 %g 粘度比 %g %s：p = %.2f、s は決まらない（%s）：数えない" % (r, v, reg, p, t[reg][0]))
                continue
            fit = abs(math.log2(s) - (p - 1.0)) <= 0.35
            rall &= fit
            print("   密度比 %g 粘度比 %g %s：誤差 %.3e → %.3e、p = %.2f、s = %.2f（log2 s = %.2f、p − 1 = %.2f）：%s" % (
                r, v, reg, e1, e2, p, s, math.log2(s), p - 1.0, "合う" if fit else "合わない"), flush=True)
    ok &= rall
    print("(R) %s" % ("当たり：s が決まる行の全てで合う" if rall else "外れ：合わない行がある"))
    print("読み：" + ("この模型で、軽い相の内部の Δt 型は、時間積分の誤差ではなく、界面の近くの空間の誤差が界面の位置とともに変わる分を、"
                     "時間刻みが拾ったもの。粘性の 1 ステップの、厳密な場に対する誤差を引くと消える" if ok else "外れがあるので、仮説の文は書かない"))


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
