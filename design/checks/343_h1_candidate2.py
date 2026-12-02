"""H1（#343）の候補 (ii) の模型（F の指示 2026-12-02：待機を解いた。行 G6）。1 次元・1 回の掃過・格子に平行な界面・一様な並進・受動的な量。
`343_h1_alpha2.py`（K-Cp）の作りをそのまま使い、形だけを足す。**形・予測・読みは、流す前に、このコミットに固定して push する。**

候補 (ii) の形（design/343 の 4.2 節の定義を、α・α2 の結果〔位置〕と、design/268 の H2 の 3.3 節・design/180 の V-Ψ の座標で具体にした物）
  (1) **跳びの条件を座標に組み込む**：抵抗の座標 Ψ(x) = ∫^x dξ/μ。[w] = 0、[μ w_x] = 0 の場は、Ψ の関数としては折れが無い。
      再構成（運ぶ値の傾き）を、x ではなく Ψ の上で作る：制御体積・掃過の区間の位置を、Ψ の質量で重みづけた平均 <Ψ> にする。
      粘度が一様なら Ψ ∝ x で、K-Cp の位置（質量の重心）と同じ。
  (2) **分け方の一貫**：制御体積の中の 1 つの 1 次式（平均が状態に一致）から、掃過の区間の平均（出ていく分）を取ると、残る分の平均は
      同じ 1 次式の「残る部分の重心」での値になる（恒等式：𝓜 <Ψ>_S + m_残 <Ψ>_残 = m <Ψ>_G）。したがって、重い相が抜ける制御体積でも、
      係数は位置の比（O(1)）で、質量の比で増えない。**K-Cp に残していた制限 min(1, β) を外す**（外しても有界、が (2) の主張。未確認）。
  (3) 重みは候補 (i) のまま（質量の比 g：定理 A。重い行は片側）。
  形の名：KCp（α2 のまま：対照）、KCp0（(2) だけ：制限を外す）、**KPsi（(1) + (2)：候補 (ii)）**、KPsiB（(1) だけ：制限つき。記録）。
場    滑らかな場 sin 2πx（密度の跳びだけ）。折れのある場 sin(2π Ψ/Ψ_全)（粘度比 55 の跳び：傾きが界面で 55 倍に折れる）。
予測（固定。算術の双対）
  (H0) 道具：KCp が `343_h1_alpha2.step` と同じ（1e-13）。粘度一様で KPsi = KCp0（1e-12）。一様な w が保たれる（10 r ε）。
  (H1) 有界性：行列の積の質量のノルム（N = 64、C = 0.25、256 ステップの間の最大。位置 0・0.3 h）が、KCp0・KPsi とも、
       密度比 1 の値の 2 倍以内、1e6 は 1e3 の 2 倍以内（中〜弱：α2 の (E2) と同じ線）。
  (H2) 滑らかな場（C = 0.4、0.37 だけ進む）：KCp0 の最大の誤差の次数（512 → 1024）が 1.8 以上（密度比 1e3・1e6）（弱い〜中）。
  (H3) 1 ステップの局所の誤差（界面の近く、6 条件、滑らかな場、算術の双対）：KCp0 の p（512 → 1024）が 1.8 以上（中）。
  (H4) 折れのある場：KPsi の最大の誤差の次数が 1.8 以上（弱い）。KCp0（x の位置）は 1.5 未満（弱い）。
  (H5) 長い時間：密度比 1e3、位置 0、C = 0.25 の行列のノルムが、1024・4096 ステップで、256 ステップの値の 1.05 倍以内（KCp0・KPsi）（弱い）。
  (H6) 最大値の増え方（N = 64、30/C ステップ、乱れつき）：KCp0・KPsi が、密度比 1 の値の 1.05 倍以内（弱い）。
読み（固定。#343 の打ち切りの条件：質量のノルムの有界性と、界面の近くの 2 次以上）
  (H1)・(H5) が当たり、(H2) と (H4) の KPsi が当たり →「候補 (ii) は、1 次元の模型で、打ち切りの条件の両方を満たす」。
  (H1) か (H5) が外れ →「候補 (ii) は、質量のノルムで増える：不成立」。
  有界だが (H2) か (H4) の KPsi が外れ →「有界だが、2 次に届かない（値を書く）：候補 (i)・(ii) とも後ろを満たさない → 止めて F に上げる」。
実行：python design/checks/343_h1_candidate2.py   （数分。10 分を超えたら止めて A に渡す）
"""

from __future__ import annotations

import importlib.util
import itertools
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("a2", os.path.join(_here, "343_h1_alpha2.py"))
A2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A2)
HM = A2.HM
EPS = np.finfo(float).eps
KS = np.arange(-3.0, 5.0)
VR = [55.0]                                                   # viscosity ratio mu_H / mu_L of the Psi coordinate (mutable: tool rows use 1)


def psi_fun(x, a, width, vr):
    """Psi(x) = int_0^x dxi / mu, mu_H = 1 in [a, a + width) (periodic), mu_L = 1 / vr elsewhere."""
    x = np.asarray(x, float)
    hl = (np.clip(x[..., None] - a - KS, 0.0, width) - np.clip(-a - KS, 0.0, width)).sum(-1)
    return vr * x + (1.0 - vr) * hl


def rp_int(lo, hi, a, b, ratio, vr):
    """(int rho, int rho Psi) over [lo, hi] (arrays), exact: rho constant and Psi linear between the phase changes."""
    width = b - a
    br = np.concatenate([a + KS, b + KS])
    pts = np.sort(np.concatenate([lo[:, None], np.clip(br[None, :], lo[:, None], hi[:, None]), hi[:, None]], axis=1), axis=1)
    mid, ln = 0.5 * (pts[:, 1:] + pts[:, :-1]), pts[:, 1:] - pts[:, :-1]
    rho = np.where(np.mod(mid - a, 1.0) < width, 1.0, 1.0 / ratio)
    return (rho * ln).sum(1), (rho * ln * psi_fun(mid, a, width, vr)).sum(1)


def geom2(form, n, ratio, C, a, b):
    G = A2.geom(form, n, ratio, C, a, b)
    h = 1.0 / n
    vr = VR[0]
    if form == "geo":
        d = np.arange(n)
        m, P = rp_int((d + 0.5) * h, (d + 1.5) * h, a, b, ratio, vr)
        ms, Ps = rp_int((d + 1.5) * h - C * h, (d + 1.5) * h, a, b, ratio, vr)
        G["pst"], G["pss"] = P / m, Ps / ms
    else:
        i = np.arange(n + 1.0)
        _, Pc = rp_int(i * h, (i + 1) * h, a, b, ratio, vr)
        _, Ps = rp_int((i + 1) * h - C * h, (i + 1) * h, a, b, ratio, vr)
        G["pst"], G["pss"] = 0.5 * (Pc[:-1] + Pc[1:]) / G["mm"], 0.5 * (Ps[:-1] + Ps[1:]) / G["out"]
    G["ptot"] = float(psi_fun(np.array(1.0), a, b - a, vr))
    return G


def step2(w, G, C, scheme):
    mm, out = G["mm"], G["out"]
    m1 = mm - out + np.roll(out, 1)
    a_, b_ = np.roll(w, -1) - w, w - np.roll(w, 1)
    if scheme in ("KPsi", "KPsiB"):
        xg, xe, per = G["pst"], G["pss"], G["ptot"]
    else:
        xg, xe, per = G["xst"], G["xs"], 1.0
    dD, dU = np.roll(xg, -1) - xg, xg - np.roll(xg, 1)
    dD, dU = np.where(dD <= 0, dD + per, dD), np.where(dU <= 0, dU + per, dU)
    gD, gU = np.minimum(1.0, np.roll(mm, -1) / mm), np.minimum(1.0, np.roll(mm, 1) / mm)
    w0 = (2.0 - C) / 3.0
    wa, wb = gD * (w0 + (1.0 - w0) * (1.0 - gU)), gU * ((1.0 - w0) + w0 * (1.0 - gD))
    lim = np.minimum(1.0, np.maximum(mm - out, 0.0) / out) if scheme in ("KCp", "KPsiB") else 1.0
    wh = w + lim * (xe - xg) * (wa * a_ / dD + wb * b_ / dU)
    return (mm * w - out * wh + np.roll(out * wh, 1)) / m1, m1


def smooth(x, a):
    return np.sin(2 * np.pi * x)


def kinked(width):
    def f(x, a):
        return np.sin(2 * np.pi * psi_fun(x, a, width, 55.0) / float(psi_fun(np.array(1.0), a, width, 55.0)))
    return f


def lte(scheme, ratio, C, n, func_factory, form="dual"):
    h = 1.0 / n
    worst = 0.0
    for sft in A2.SHIFTS:
        a, b = 0.25 + sft * h, 0.625 + sft * h
        f = func_factory(b - a)
        G = geom2(form, n, ratio, C, a, b)
        w0 = A2.exact(form, lambda x: f(x, a), n, ratio, a, b)
        w1 = step2(w0, G, C, scheme)[0]
        ex = A2.exact(form, lambda x: f(x - C * h, a), n, ratio, a + C * h, b + C * h)
        near = G["cut"] | np.roll(G["cut"], 1)
        for e in (a, b):
            near |= np.abs(np.mod(G["xc"] - e + 0.5, 1.0) - 0.5) <= 3.5 * h
        worst = max(worst, float((np.abs(w1 - ex) / (C * h))[near].max()))
    return worst


def run(n, ratio, C, scheme, steps, a0, b0, func, form="dual"):
    h = 1.0 / n
    w = A2.exact(form, lambda x: func(x, a0), n, ratio, a0, b0)
    a, b = a0, b0
    for _ in range(steps):
        w, _ = step2(w, geom2(form, n, ratio, C, a, b), C, scheme)
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    travel = steps * C * h
    ex = A2.exact(form, lambda x: func(x - travel, a0), n, ratio, a0 + travel, b0 + travel)
    return np.abs(w - ex)


def op_norm(ratio, off, scheme, steps=256, form="dual"):
    n, C = HM.N3_, HM.C3_
    h = 1.0 / n
    a, b = (8 + off) * h, (24 + off) * h
    P = np.eye(n)
    m0 = geom2(form, n, ratio, C, a, b)["mm"]
    best, marks = 0.0, {}
    for k in range(1, steps + 1):
        G = geom2(form, n, ratio, C, a, b)
        A = np.stack([step2(col, G, C, scheme)[0] for col in np.eye(n)], axis=1)
        P = A @ P
        m1 = G["mm"] - G["out"] + np.roll(G["out"], 1)
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.sqrt(m1)[:, None] * P / np.sqrt(m0)[None, :]
            best = max(best, float(np.linalg.norm(v, 2)) if np.isfinite(v).all() else np.inf)
        if k in (256, 1024, 4096):
            marks[k] = best
        if not np.isfinite(best):
            break
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    return best, marks


def growth(scheme, ratio):
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    g_ = d_ = 0.0
    for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
        w = np.sin(2 * np.pi * np.arange(1, n + 1) * h) + noise
        one = np.ones(n)
        a, b = (8 + off) * h, (24 + off) * h
        start = peak = np.abs(w).max()
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(int(30 / C)):
                G = geom2("dual", n, ratio, C, a, b)
                w, one = step2(w, G, C, scheme)[0], step2(one, G, C, scheme)[0]
                a, b = a + C * h, b + C * h
                if a >= 1.0:
                    a, b = a - 1.0, b - 1.0
                peak = max(peak, np.abs(w).max() if np.isfinite(w).all() else np.inf)
                d_ = max(d_, np.abs(one - 1.0).max() if np.isfinite(one).all() else np.inf)
        g_ = max(g_, peak / start)
    return g_, d_


def main():
    ok = {}
    # ---- (H0)
    rng = np.random.default_rng(1)
    t1 = t2 = 0.0
    for ratio, C, off in itertools.product((1.0, 1e3, 1e6), (0.25, 0.4), (0.0, 0.3)):
        n = 64
        a, b = (8 + off) / n, (24 + off) / n
        w = rng.standard_normal(n)
        G = geom2("dual", n, ratio, C, a, b)
        t1 = max(t1, float(np.abs(step2(w, G, C, "KCp")[0] - A2.step(w, G, C, "KCp")[0]).max()))
        VR[0] = 1.0
        G1 = geom2("dual", n, ratio, C, a, b)
        t2 = max(t2, float(np.abs(step2(w, G1, C, "KPsi")[0] - step2(w, G1, C, "KCp0")[0]).max() / np.abs(w).max()))
        VR[0] = 55.0
    gr = {(s_, r): growth(s_, r) for s_ in ("KCp0", "KPsi") for r in (1.0, 1e3, 1e6)}
    one = all(gr[(s_, r)][1] <= 10 * r * EPS for s_ in ("KCp0", "KPsi") for r in (1.0, 1e3, 1e6))
    ok["H0"] = t1 <= 1e-13 and t2 <= 1e-12 and one
    print("(H0) %s  KCp の再現 %.1e、粘度一様で KPsi − KCp0 %.1e、一様な w のずれ %s" % (
        "当たり" if ok["H0"] else "外れ", t1, t2, " ".join("%.1e" % gr[k][1] for k in gr)), flush=True)
    # ---- (H1), (H5)
    nrm = {(s_, r, o): op_norm(r, o, s_)[0] for s_ in ("KCp", "KCp0", "KPsi", "KPsiB") for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)}
    for s_ in ("KCp", "KCp0", "KPsi", "KPsiB"):
        print("   %-6s 行列のノルム：位置 0 で %s、0.3 h で %s" % (s_, " / ".join("%.6g" % nrm[(s_, r, 0.0)] for r in (1.0, 1e3, 1e6)),
                                                     " / ".join("%.6g" % nrm[(s_, r, 0.3)] for r in (1.0, 1e3, 1e6))), flush=True)
    ok["H1"] = all(nrm[(s_, r, o)] <= 2.0 * nrm[(s_, 1.0, o)] for s_ in ("KCp0", "KPsi") for r in (1e3, 1e6) for o in (0.0, 0.3)) and \
        all(nrm[(s_, 1e6, o)] <= 2.0 * nrm[(s_, 1e3, o)] for s_ in ("KCp0", "KPsi") for o in (0.0, 0.3))
    print("(H1) %s" % ("当たり" if ok["H1"] else "外れ"), flush=True)
    lng = {}
    if ok["H1"]:
        for s_ in ("KCp0", "KPsi"):
            lng[s_] = op_norm(1e3, 0.0, s_, steps=4096)[1]
            print("   %-6s 長い時間（256・1024・4096 ステップ）：%s" % (s_, " ".join("%.6g" % lng[s_].get(k, float("inf")) for k in (256, 1024, 4096))), flush=True)
        ok["H5"] = all(lng[s_].get(k, np.inf) <= 1.05 * lng[s_][256] for s_ in lng for k in (1024, 4096))
    else:
        ok["H5"] = False
        print("   (H1) が外れたので、長い時間の行は流さない（外れに数える）")
    print("(H5) %s" % ("当たり" if ok["H5"] else "外れ"), flush=True)
    # ---- (H6)
    ok["H6"] = all(gr[(s_, r)][0] <= 1.05 * gr[(s_, 1.0)][0] for s_ in ("KCp0", "KPsi") for r in (1e3, 1e6))
    print("(H6) %s  最大値の増え方（密度比 1 / 1e3 / 1e6）：KCp0 %s、KPsi %s" % ("当たり" if ok["H6"] else "外れ",
          " / ".join("%.6g" % gr[("KCp0", r)][0] for r in (1.0, 1e3, 1e6)), " / ".join("%.6g" % gr[("KPsi", r)][0] for r in (1.0, 1e3, 1e6))), flush=True)
    # ---- (H3)
    VR[0] = 1.0
    L = {(s_, r, c, n): lte(s_, r, c, n, lambda wd: smooth) for s_ in ("KCp", "KCp0") for (r, c) in A2.CONDS for n in (512, 1024)}
    VR[0] = 55.0
    Lk = {(s_, r, c, n): lte(s_, r, c, n, kinked) for s_ in ("KCp0", "KPsi") for (r, c) in A2.CONDS for n in (512, 1024)}
    p = lambda D, s_, r, c: float(np.log2(D[(s_, r, c, 512)] / D[(s_, r, c, 1024)]))     # noqa: E731
    for (r, c) in A2.CONDS:
        print("   局所の誤差 密度比 %-5g C = %.2f：滑らかな場 KCp %.3g（p = %.2f）、KCp0 %.3g（p = %.2f） ｜ 折れのある場 KCp0 %.3g（p = %.2f）、KPsi %.3g（p = %.2f）" % (
            r, c, L[("KCp", r, c, 1024)], p(L, "KCp", r, c), L[("KCp0", r, c, 1024)], p(L, "KCp0", r, c),
            Lk[("KCp0", r, c, 1024)], p(Lk, "KCp0", r, c), Lk[("KPsi", r, c, 1024)], p(Lk, "KPsi", r, c)), flush=True)
    ok["H3"] = all(p(L, "KCp0", r, c) >= 1.8 for (r, c) in A2.CONDS)
    print("(H3) %s" % ("当たり" if ok["H3"] else "外れ"), flush=True)
    # ---- (H2), (H4)
    C = 0.4
    grids = (64, 128, 256, 512, 1024)
    err = {}
    cases = [("滑", smooth, 1.0, ("KCp", "KCp0")), ("折", kinked(0.4), 55.0, ("KCp0", "KPsi", "KPsiB"))]
    for name, func, vr, schemes in cases:
        VR[0] = vr
        for scheme, ratio in itertools.product(schemes, (1e3, 1e6)):
            for nn in grids:
                with np.errstate(over="ignore", invalid="ignore"):
                    e = run(nn, ratio, C, scheme, int(0.37 * nn / C), 0.2, 0.6, func)
                err[(name, scheme, ratio, nn)] = (float(e.mean()), float(e.max()))
            print("   %s %-6s 密度比 %-5g L1 %s  最大 %s" % (name, scheme, ratio, " ".join("%.2e" % err[(name, scheme, ratio, q)][0] for q in grids),
                                                   " ".join("%.2e" % err[(name, scheme, ratio, q)][1] for q in grids)), flush=True)
    VR[0] = 55.0

    def od(name, s_, r, k):
        x, y = err[(name, s_, r, 512)][k], err[(name, s_, r, 1024)][k]
        return float(np.log2(x / y)) if np.isfinite(x) and np.isfinite(y) and y > 0 else float("nan")
    o2 = [od("滑", "KCp0", r, 1) for r in (1e3, 1e6)]
    o4 = [od("折", "KPsi", r, 1) for r in (1e3, 1e6)]
    o4x = [od("折", "KCp0", r, 1) for r in (1e3, 1e6)]
    ok["H2"] = all(v >= 1.8 for v in o2)
    ok["H4"] = all(v >= 1.8 for v in o4) and all(v < 1.5 for v in o4x)
    print("(H2) %s  滑らかな場：KCp0 の最大の次数 %.2f・%.2f（L1 %.2f・%.2f）。KCp %.2f・%.2f" % (
        "当たり" if ok["H2"] else "外れ", o2[0], o2[1], od("滑", "KCp0", 1e3, 0), od("滑", "KCp0", 1e6, 0), od("滑", "KCp", 1e3, 1), od("滑", "KCp", 1e6, 1)))
    print("(H4) %s  折れのある場：KPsi の最大の次数 %.2f・%.2f（L1 %.2f・%.2f）。KCp0 %.2f・%.2f。KPsiB %.2f・%.2f" % (
        "当たり" if ok["H4"] else "外れ", o4[0], o4[1], od("折", "KPsi", 1e3, 0), od("折", "KPsi", 1e6, 0), o4x[0], o4x[1],
        od("折", "KPsiB", 1e3, 1), od("折", "KPsiB", 1e6, 1)))
    if not (ok["H1"] and ok["H5"]):
        word = "候補 (ii) は、質量のノルムで増える：不成立"
    elif ok["H2"] and all(v >= 1.8 for v in o4):
        word = "候補 (ii) は、1 次元の模型で、打ち切りの条件の両方を満たす"
    else:
        word = "有界だが、2 次に届かない（滑らかな場 %.2f・%.2f、折れのある場 %.2f・%.2f）：候補 (i)・(ii) とも後ろを満たさない → 止めて F に上げる" % (o2[0], o2[1], o4[0], o4[1])
    print("読み（固定）：" + word)
    print("当たり：" + " ".join(k for k, v in ok.items() if v) + " ／ 外れ：" + " ".join(k for k, v in ok.items() if not v))


if __name__ == "__main__":
    main()
