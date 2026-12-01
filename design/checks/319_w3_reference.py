"""design/319 の 16 節（V-3 の設計）：W3（V-2 の本番）の予測の外れ（粘度比 55・界面がセルの中で、傾き 0.64〜1.79）の、原因の仮説の確かめ。
1 次元・定常の小さい模型（`319_mac_viscous.layered` と同じ離散：調和の節点の粘度 + 線分の上の真の割合）。ソルバーは動かさない。

仮説 (H-基準)  12.4 節の予測（傾き 1.8 以上）の根拠の模型は、離散の解を、**行の中心の点の値**の厳密解と比べていた。
               本番の読みは、**面の平均（界面で分割した、行の上の平均）**の厳密解と比べている。界面が行の中にあり、粘度の跳びがあると、
               速度は行の中で折れるので、行の平均と中心の点の値は `O(h)`（折れの大きさ × h）だけ違う。離散の解が、点の値の側に
               2 次で合っているなら、平均との差は、**切られた 1 行だけに `O(h)`** で残る：最大のノルムで 1 次、L2 で 1.5 次。

見込み（実行の前に固定。このコミットを push してから流す）
  (W-1) 点の値との比べ：Couette は丸め（1e-12 以下）、Poiseuille は傾き 1.9〜2.1（全ての位置・粘度比）。
  (W-2) 行の平均との比べ、粘度比 55、界面がセルの中央・0.3 h：最大の傾き 0.9〜1.1、L2 の傾き 1.4〜1.6。最大の誤差のある行は、界面のある行。
  (W-3) 行の平均との比べ、界面が面の上（粘度比 55）と、粘度比 1（全ての位置）：最大・L2 とも 1.9〜2.1（Couette の粘度比 1 は丸め）。
  (W-4) 記録：切られた行の差を除いた（その行を読まない）場合の、平均との比べの最大の傾き。
  外れた場合：(W-2) が 1.8 以上なら、(H-基準) は、定常の部分については成り立たない（本番の 1 次は、非定常の部分か、別の原因）。
  限界：定常・1 次元。本番は非定常（3 つの時刻）で、密度比 1000 の組を含む。**本番の誤差の場では、確かめていない**（16 節の確かめ (ii)）。

実行：python design/checks/319_w3_reference.py        （numpy。1 秒）

足したもの（`--cells`。16.6 節の結果〔PR #407：監修・品質保証の判定の前〕の要約で、現行の 0.3 h の大きさが、D の予測 θ²/2 の 2.35〜2.63 倍、と
           知らされた後に書いた。**値を見た後の導出である**。期待は、このコミットに固定し、push してから流す）
  仮定   現行の方式の節点（面）の粘度は、**調和平均で、割合は両側のセルの体積率の平均**（`319_mac_viscous.layered` の fraction = "cells"）。
         **ライブラリの作りがこのとおりかは、このコミットの時点では、D は読んでいなかった**。後で `cases/r0_shear.py` の
         `harmonic_viscosity`（両側のセルの体積率の平均）と構成 r0（`filtered` は偽）を読んだ：仮定のとおり（design/319 の 16.6a 節。
         ライブラリの中の経路は、監修に確かめてもらう）。結果：(C-1)・(C-2)・(C-4) は当たり、(C-3) は 8 つのうち 1 つ外れ
         （Poiseuille・θ = 0.3 の 4 点の当てはめ 1.12）。
  導出   界面が、行の下の端から θ h にあるとき（θ ≤ 1/2。切られた行の体積率は θ）、行の中心までの離散の抵抗と厳密な抵抗の差から、
         離散の値 − 行の中心の点の値 = (θ/2) × 折れ × h。行の平均 − 点の値 = (θ²/2) × 折れ × h なので、
         **離散の値 − 行の平均 = θ (1 − θ)/2 × 折れ × h**（折れ = 界面での du/dy の跳び）。
         θ = 1/2 では 1/8 で、試作（線分の上の真の割合：θ²/2）と、たまたま同じ値。θ = 0.3 では 0.105 で、θ²/2 = 0.045 の 2.33 倍。
  期待   (C-1) Couette・粘度比 55、fraction = "cells"：切られた行の |離散 − 行の平均| ÷（折れ × h）が、N = 16〜128 の全てで、
               θ = 0.5 のとき 0.125 の 0.99〜1.01 倍、θ = 0.3 のとき 0.105 の 0.99〜1.01 倍（Couette の定常では、式が厳密）。
         (C-2) Poiseuille：同じ比が、N = 128 で 0.9〜1.1 倍（放物線の分の補正が `h` で小さくなる）。
         (C-3) 行の平均との比べの、最大の傾き（4 点の当てはめと、N = 64 → 128）が 0.9〜1.1。
         (C-4) 切られた行の値を、試作の形（真の割合）と比べる：θ = 0.3 で、試作 ÷ 現行の形 = 0.045/0.105 = 0.43 の 0.95〜1.05 倍（Couette）。
"""

import numpy as np


def solve(n, y_int, mu1, mu2, force, fraction="line"):
    h = 1.0 / n
    y = (np.arange(n) + 0.5) * h
    f = np.clip((y_int - np.arange(n) * h) / h, 0.0, 1.0)
    mu = np.zeros(n + 1)
    for j in range(1, n):
        th = float(np.clip((y_int - y[j - 1]) / h, 0.0, 1.0)) if fraction == "line" else 0.5 * (f[j - 1] + f[j])
        mu[j] = 1.0 / (th / mu1 + (1 - th) / mu2)
    mu[0], mu[n] = mu1, mu2
    top = 0.0 if force else 1.0
    A = np.zeros((n, n))
    b = np.full(n, force * h)
    for j in range(n):
        lo = mu[j] / h * (2.0 if j == 0 else 1.0)
        hi = mu[j + 1] / h * (2.0 if j == n - 1 else 1.0)
        A[j, j] = lo + hi
        if j > 0:
            A[j, j - 1] = -lo
        if j < n - 1:
            A[j, j + 1] = -hi
        else:
            b[j] += hi * top
    u = np.linalg.solve(A, b)

    def exact(tau0, yy):
        low = (tau0 * yy - 0.5 * force * yy**2) / mu1
        ui = (tau0 * y_int - 0.5 * force * y_int**2) / mu1
        return np.where(yy <= y_int, low, ui + (tau0 * (yy - y_int) - 0.5 * force * (yy**2 - y_int**2)) / mu2)

    def prim(tau0, yy):                                   # the integral of the exact solution from 0 to yy
        low = (0.5 * tau0 * yy**2 - force * yy**3 / 6.0) / mu1
        pi = (0.5 * tau0 * y_int**2 - force * y_int**3 / 6.0) / mu1
        ui = (tau0 * y_int - 0.5 * force * y_int**2) / mu1
        d = yy - y_int
        up = pi + ui * d + (0.5 * tau0 * d**2 - force * (yy**3 / 6.0 - y_int**3 / 6.0 - 0.5 * y_int**2 * d)) / mu2
        return np.where(yy <= y_int, low, up)
    e0, e1 = exact(0.0, np.array([1.0]))[0], exact(1.0, np.array([1.0]))[0]
    tau0 = (top - e0) / (e1 - e0)
    edges = np.arange(n + 1) * h
    avg = (prim(tau0, edges[1:]) - prim(tau0, edges[:-1])) / h
    cut = int(min(y_int / h, n - 1)) if abs(y_int / h - round(y_int / h)) > 1e-9 else -1
    if fraction != "line":                        # also return the jump of du/dy at the interface (for --cells)
        solve.kink = (tau0 - force * y_int) * (1.0 / mu2 - 1.0 / mu1)
    return u, exact(tau0, y), avg, cut, float(np.abs(exact(tau0, y)).max())


def slope(e, ns):
    e = np.array(e)
    if (e < 1e-12).all():
        return float("nan")
    return float(-np.polyfit(np.log(ns), np.log(np.maximum(e, 1e-300)), 1)[0])


def cells():
    ns = (16, 32, 64, 128)
    print("現行の形（調和 + セルの体積率の平均）：切られた行の |離散 − 行の平均| ÷（折れ × h）と、導出の値 θ(1 − θ)/2")
    for flow, force in (("Couette", 0.0), ("Poiseuille", 1.0)):
        for th in (0.5, 0.3):
            pred = th * (1.0 - th) / 2.0
            vals, em, proto = [], [], []
            for n in ns:
                yi = (n // 2 + th) / n
                u, up, ua, cut, sc = solve(n, yi, 1.0, 1.0 / 55.0, force, "cells")
                kink = abs(solve.kink)
                vals.append(abs(u[cut] - ua[cut]) / (kink / n))
                em.append(np.abs(u - ua).max())
                ul = solve(n, yi, 1.0, 1.0 / 55.0, force, "line")[0]
                proto.append(abs(ul[cut] - ua[cut]) / (kink / n))
            fit = float(-np.polyfit(np.log(ns), np.log(em), 1)[0])
            print("  %-10s θ = %.1f  導出 %.4f  模型（N = 16・32・64・128）%s  ÷ 導出 %s ｜ 最大の傾き（全 / 細）%.2f / %.2f ｜ 試作の形 ÷ 現行の形（N = 128）%.3f（θ/(1 − θ) = %.3f）"
                  % (flow, th, pred, " ".join("%.4f" % v for v in vals), " ".join("%.3f" % (v / pred) for v in vals), fit, np.log2(em[2] / em[3]),
                     proto[-1] / vals[-1], th / (1.0 - th)))
    print("ok")


if __name__ == "__main__":
    import sys
    if "--cells" in sys.argv:
        cells()
        sys.exit(0)
    ns = (16, 32, 64, 128)
    print("定常・1 次元。誤差（最大の速さで割る）と、N = 16〜128 の傾き。点：行の中心の点の値との差。平均：行の平均（界面で分割）との差")
    for flow, force in (("Couette", 0.0), ("Poiseuille", 1.0)):
        for ratio in (1.0, 55.0):
            for name, off in (("面の上", 0.0), ("セルの中央", 0.5), ("0.3 h", 0.3)):
                pm, am, al, ax, where = [], [], [], [], []
                for n in ns:
                    u, up, ua, cut, sc = solve(n, (n // 2 + off) / n, 1.0, 1.0 / ratio, force)
                    ep, ea = np.abs(u - up) / sc, np.abs(u - ua) / sc
                    pm.append(ep.max())
                    am.append(ea.max())
                    al.append(np.sqrt((ea**2).mean()))
                    where.append(int(ea.argmax()) - cut if cut >= 0 else None)
                    mask = np.ones(n, bool)
                    if cut >= 0:
                        mask[cut] = False
                    ax.append(ea[mask].max())
                print("  %-10s 粘度比 %-3g %-6s 点：最大 %.1e→%.1e 傾き %.2f ｜ 平均：最大 %.1e→%.1e 傾き %.2f、L2 の傾き %.2f、最大の行 − 界面の行 %s ｜ 切られた行を除く最大の傾き %.2f"
                      % (flow, ratio, name, pm[0], pm[-1], slope(pm, ns), am[0], am[-1], slope(am, ns), slope(al, ns), where, slope(ax, ns)))
    print("ok")
