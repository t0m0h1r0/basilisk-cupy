"""#482 順 3（単相の Navier–Stokes：G1 の対と両立する高次の移流）の自己点検：壁つきの「随伴の補間の対」が、G1 のコンパクトな閉じ方の
重み（H_v・H_c）のままで作れるか。小さい線形の式だけ。**問い・語は、流す前に、このコミットに固定して push する。**

要るもの（design/482_3_ns_advection.md の 2 節）  補間 I_c（頂点 → 中心）と I_v = H_v^{-1} I_c^T H_c（中心 → 頂点）。移流の歪対称の形の
    エネルギーの恒等式は、この随伴の関係と、G1 の対の SBP の関係だけで成り立つ。精度のために、I_c と I_v の両方が、端で s 次・内部で高次。
ここで確かめる形（陽的な補間。内部の行は 6 点 (3, −25, 150, 150, −25, 3)/256）
    未知数：壁の側の Rc 個のセルの行（頂点 0..Rc+2 の成分）。H_c は端の 5 点（一意）、H_v は G1 の選び方の物（S-acc と S-min）で固定。
    条件：行（I_c x^k = x_c^k、k = 0..3）、列（内部の頂点 v = 1..Rc+2 で Σ_c I_c[c][v] H_c,c x_c^k = H_v,v x_v^k、k = 0..3）。
    壁の頂点の列には条件を置かない（壁の頂点への補間は使わない：そこでは運ぶ速度が 0）。
語（固定）
    「作れる（H を固定したまま）」：Rc = 6・7・8 のどれかで、残差 1e-10 以下の解があり、その解で I_c・I_v が端で 3 次式まで正確（1e-9、N = 64）、
        内部で 5 次式まで正確（1e-7）。
    「H を固定したままでは作れない」：Rc = 6・7・8 の全てで残差が 1e-10 を超える。その時は、残差の大きさと、H_v も未知数にした場合
        （Rc = 8。H_v の 6 点と H_v,0 を自由にする：補間の条件は H_v について線形）に解があるかを、記録として書く。
    予測（弱い）：作れる。
最初の実行の記録（消さない）  結果は「H を固定したままでは作れない」：残差 4.2e-2〜1.1e-1（Rc = 6・7・8、S-acc・S-min）。H_v も未知数にしても
    残差 5.7e-5 で、H_v の 1 つが負。予測は外れ。
読み（D。最初の実行の後）  補間の対が両方とも s_I 次式まで正確なら、u^T (I_c^T H_c p) = Σ_v u_v H_v (I_v p)_v を x^i・x_c^j（i, j <= s_I、i >= 1）に
    当てて、**H_c と H_v の求積が、2 s_I 次式まで一致**しなければならない。G1 の対（端 3 次）が課すのは 4 次式までの正確さだけなので、
    s_I = 3（6 次式までの一致）は入らない。s_I = 2（4 次式まで）なら、いまの重みで足りるはず。
追加の確かめ（この読みの確かめ。流す前に固定）  同じ式を k = 0..2（s_I = 2）で解く。
    語：「端 2 次なら作れる（H を固定したまま）」：Rc = 6 で残差 1e-10 以下、I_c・I_v が端で 2 次式まで正確（1e-9）、内部 5 次式まで（1e-7）。
        そうでなければ「端 2 次でも作れない：読みは外れ」。予測（中）：作れる。
    記録：H_c・H_v の求積の 5 次式・6 次式の値の差（読みの式の直の確かめ）。
追加の確かめの記録  「端 2 次なら作れる（H を固定したまま）」（残差 2.5e-14。予測：当たり）。求積（直した記録）：H_c・H_v とも 5 次式まで正確で、
    6 次式で食い違う（H_c − H_v = −2866、N = 64、h = 1）。読みと合う。
3 つ目の確かめ（流す前に固定）  **重みを同時に決める**：G1 のコンパクトな閉じ方の線形の式（`268_g1_compact_selection.system`：61 未知数・51 式）に、
    「H_v の求積の 6 次式の値 = H_c の求積の 6 次式の値」の 1 式を足して解き（S-min・S-acc と同じ 2 つの選び方）、その H_v で、補間の対
    （s_I = 3、Rc = 6・7・8）を解く。
    語：「重みを同時に決めれば作れる」：足した式つきの閉じ方が、残差 1e-10 以下・重みが全て正・A の条件数 10 以下で、かつ補間の対が
        残差 1e-10 以下・端 3 次式まで正確（1e-9）・内部 5 次式まで（1e-7）。どちらかの選び方で成り立てばよい。
        そうでなければ「この塊（H_c 5 点・H_v 6 点）では、同時に決めても作れない」（何が外れたかを書く）。予測（弱い〜中）：作れる。
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CS = _load("cs", "268_g1_compact_selection.py")
INNER = np.array([3.0, -25.0, 150.0, 150.0, -25.0, 3.0]) / 256.0     # cell c from vertices c-2 .. c+3


def system(hc, hv, Rc, free_hv=False, kmax=3):
    """Unknowns: I_c rows of the cells 0..Rc-1 (columns 0..Rc+2); optionally H_v(1..6)."""
    ncol = Rc + 3
    nb = Rc * ncol
    nu = nb + (6 if free_hv else 0)
    idx = lambda c, v: c * ncol + v                           # noqa: E731
    hcx = np.concatenate([hc, np.ones(Rc + 8)])
    hvx = np.concatenate([[0.0], hv, np.ones(Rc + 8)])        # index = vertex; the wall vertex is not used
    A, b = [], []
    for c in range(Rc):
        for k in range(kmax + 1):
            row = np.zeros(nu)
            for v in range(ncol):
                row[idx(c, v)] = float(v) ** k
            A.append(row)
            b.append((c + 0.5) ** k)
    for v in range(1, ncol):
        for k in range(kmax + 1):
            row = np.zeros(nu)
            for c in range(Rc):
                row[idx(c, v)] = hcx[c] * (c + 0.5) ** k
            fix = sum(INNER[v - c + 2] * hcx[c] * (c + 0.5) ** k for c in range(Rc, Rc + 8) if 0 <= v - c + 2 <= 5)
            rhs = hvx[v] * float(v) ** k - fix
            if free_hv and 1 <= v <= 6:
                row[nb + v - 1] = -float(v) ** k
                rhs = -fix
            A.append(row)
            b.append(rhs)
    x0 = np.zeros(nu)
    for c in range(Rc):
        for o in range(6):
            if 0 <= c - 2 + o < ncol:
                x0[idx(c, c - 2 + o)] = INNER[o]
    if free_hv:
        x0[nb:] = hv
    return np.array(A), np.array(b), x0, nb, ncol


def solve(hc, hv, Rc, free_hv=False, kmax=3):
    A, b, x0, nb, ncol = system(hc, hv, Rc, free_hv, kmax)
    dx, *_ = np.linalg.lstsq(A, b - A @ x0, rcond=None)
    x = x0 + dx
    return {"rows": x[:nb].reshape(Rc, ncol), "hv": x[nb:] if free_hv else hv, "residual": float(np.abs(A @ x - b).max()),
            "rank": int(np.linalg.matrix_rank(A)), "n_eq": len(b), "n_unknown": len(x), "deviation": float(np.linalg.norm(dx))}


def build(n, hc, hv, sol):
    Rc, ncol = sol["rows"].shape
    I = np.zeros((n, n + 1))
    for c in range(Rc, n - Rc):
        I[c, c - 2:c + 4] = INNER
    for c in range(Rc):
        I[c, :ncol] = sol["rows"][c]
        I[n - 1 - c, n - np.arange(ncol)] = sol["rows"][c]
    hcf, hvf = np.ones(n), np.ones(n + 1)
    hcf[:5], hcf[-5:] = hc, hc[::-1]
    hvf[1:7], hvf[-7:-1] = sol["hv"], sol["hv"][::-1]
    Iv = (I.T * hcf) / hvf[:, None]                            # (n+1) x n; the wall rows are not used
    return I, Iv


def accuracy(n, hc, hv, sol):
    h = 1.0 / n
    I, Iv = build(n, hc, hv, sol)
    xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    out = {}
    for k in range(6):
        ec, ev = np.abs(I @ xv ** k - xc ** k), np.abs(Iv @ xc ** k - xv ** k)[1:n]
        out[k] = (float(ec[:10].max()), float(ev[:10].max()), float(ec[n // 2 - 2:n // 2 + 2].max()), float(ev[n // 2 - 2:n // 2 + 2].max()))
    return out


def main():
    hc = CS.C6.hc_block(5)
    found = False
    for name in ("acc", "min"):
        hv = CS.select(hc, name)["hv"]
        for Rc in (6, 7, 8):
            s = solve(hc, hv, Rc)
            line = "H_v = S-%s、Rc = %d：式 %d・未知数 %d・階数 %d、残差 %.2e" % (name, Rc, s["n_eq"], s["n_unknown"], s["rank"], s["residual"])
            if s["residual"] <= 1e-10:
                acc = accuracy(64, hc, hv, s)
                good = all(max(acc[k][:2]) <= 1e-9 for k in range(4)) and all(max(acc[k][2:]) <= 1e-7 for k in range(6))
                line += "、端 3 次式まで %s（最大 %.1e）、4 次式の端の誤差 %.2e・%.2e、内部 5 次式まで %.1e" % (
                    "正確" if good else "不正確", max(max(acc[k][:2]) for k in range(4)), acc[4][0], acc[4][1], max(max(acc[k][2:]) for k in range(6)))
                found = found or (good and name == "acc")
            print(line, flush=True)
    if found:
        print("語：作れる（H を固定したまま）")
    else:
        print("語：H を固定したままでは作れない（S-acc の重みで）")
        hv = CS.select(hc, "acc")["hv"]
        s = solve(hc, hv, 8, free_hv=True)
        print("記録：H_v も未知数にした場合（Rc = 8）：残差 %.2e、H_v = %s（S-acc：%s）" % (s["residual"], np.round(s["hv"], 4).tolist(), np.round(hv, 4).tolist()))


def second():
    hc = CS.C6.hc_block(5)
    hv = CS.select(hc, "acc")["hv"]
    s = solve(hc, hv, 6, kmax=2)
    acc = accuracy(64, hc, hv, s)
    good = s["residual"] <= 1e-10 and all(max(acc[k][:2]) <= 1e-9 for k in range(3)) and all(max(acc[k][2:]) <= 1e-7 for k in range(6))
    print("[追加] s_I = 2、Rc = 6、S-acc：式 %d・未知数 %d・階数 %d、残差 %.2e、端 2 次式まで最大 %.1e、3 次式の端の誤差 %.2e・%.2e、内部 %.1e" % (
        s["n_eq"], s["n_unknown"], s["rank"], s["residual"], max(max(acc[k][:2]) for k in range(3)), acc[3][0], acc[3][1], max(max(acc[k][2:]) for k in range(6))))
    print("語：" + ("端 2 次なら作れる（H を固定したまま）" if good else "端 2 次でも作れない：読みは外れ"))
    n = 64
    hcf, hvf = np.ones(n), np.ones(n + 1)
    hcf[:5], hcf[-5:] = hc, hc[::-1]
    hvf[1:7], hvf[-7:-1] = hv, hv[::-1]
    hvf[0] = hvf[n] = CS.select(hc, "acc")["hv0"]      # 直し：最初の記録は両方の壁の頂点を落とし、右の壁の項（x_N^m）が抜けていた（記録の作りの誤り）
    xc, xv = np.arange(n) + 0.5, np.arange(n + 1.0)
    for m in range(1, 7):
        qc, qv, ex = float(hcf @ xc ** m), float(hvf @ xv ** m), n ** (m + 1) / (m + 1.0)
        print("   求積（%d 次式、壁の頂点の重み H_v,0 を含む）：H_c − 厳密 = %.3e、H_v − 厳密 = %.3e、H_c − H_v = %.3e（相対 %.1e）" % (m, qc - ex, qv - ex, qc - qv, abs(qc - qv) / ex))


def third():
    from scipy.linalg import null_space
    hc = CS.C6.hc_block(5)
    Ac, bc, Ao, bo, x0 = CS.system(hc)
    n = 64
    hcf = np.ones(n)
    hcf[:5], hcf[-5:] = hc, hc[::-1]
    xc = np.arange(n) + 0.5
    row = np.zeros(CS.NU_)
    for r in range(1, 7):
        row[CS.NB + r - 1] = float(r) ** 6 + float(n - r) ** 6
    row[-1] = float(n) ** 6
    rhs = float(hcf @ xc ** 6) - float((np.arange(7, n - 6) ** 6.0).sum())
    Ac2, bc2 = np.vstack([Ac, row / n ** 6]), np.concatenate([bc, [rhs / n ** 6]])
    ok_any = False
    for kind in ("min", "acc"):
        dx, *_ = np.linalg.lstsq(Ac2, bc2 - Ac2 @ x0, rcond=None)
        xp = x0 + dx
        if kind == "acc":
            Z = null_space(Ac2)
            z, *_ = np.linalg.lstsq(np.vstack([Ao @ Z, 1e-3 * Z]), np.concatenate([bo - Ao @ xp, 1e-3 * (x0 - xp)]), rcond=None)
            xp = xp + Z @ z
        sol = {"hc": hc, "B": xp[:CS.NB].reshape(CS.R, CS.NCOL), "hv": xp[CS.NB:CS.NB + CS.R], "hv0": float(xp[-1])}
        res = float(np.abs(Ac2 @ xp - bc2).max())
        cond = float(np.linalg.cond(CS.build(64, sol)["A"]))
        pos = min(sol["hv"].min(), sol["hv0"]) > 0
        print("[3] 閉じ方（%s + 6 次式の一致）：残差 %.1e、H_v0 = %.4f、H_v = %s、cond(A) = %.3f" % (kind, res, sol["hv0"], np.round(sol["hv"], 4).tolist(), cond), flush=True)
        for Rc in (6, 7, 8):
            s_ = solve(hc, sol["hv"], Rc)
            line = "    補間（s_I = 3、Rc = %d）：式 %d・未知数 %d・階数 %d、残差 %.2e" % (Rc, s_["n_eq"], s_["n_unknown"], s_["rank"], s_["residual"])
            if s_["residual"] <= 1e-10:
                acc = accuracy(64, hc, sol["hv"], s_)
                good = all(max(acc[k][:2]) <= 1e-9 for k in range(4)) and all(max(acc[k][2:]) <= 1e-7 for k in range(6))
                line += "、端 3 次式まで最大 %.1e、4 次式の端の誤差 %.2e・%.2e" % (max(max(acc[k][:2]) for k in range(4)), acc[4][0], acc[4][1])
                ok_any = ok_any or (good and res <= 1e-10 and pos and cond <= 10)
            print(line, flush=True)
    print("語：" + ("重みを同時に決めれば作れる" if ok_any else "この塊（H_c 5 点・H_v 6 点）では、同時に決めても作れない"))


if __name__ == "__main__":
    import sys
    if "--third" in sys.argv:
        third()
    elif "--second" in sys.argv:
        second()
    else:
        main()
