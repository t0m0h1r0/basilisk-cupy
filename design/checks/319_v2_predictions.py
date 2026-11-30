"""design/319 の 12 節（V-2 の設計）の、予測の根拠の模型。既にある 2 つの模型（`319_mac_poiseuille.py`：#198 の線形の模型の固定 MAC 版、
`319_mac_viscous.py` の layered：1 次元の二層の定常の粘性）を、V-2 の予定の組に当てて、表にするだけ。ソルバーは動かさない。

1. #198 の増幅（界面が面の上。x のモードの最大のスペクトル半径）：N = 32・64、密度比 100・300・1000、Δt N = 0.031・0.057・0.098・0.29・0.5・1、粘度比 55・1。固定 MAC の値には、1 時間あたりの成長率（ln（半径）× N/(Δt N)）を併記する。
   Π = (F/ρ_軽) Δt²/h = 密度比 × (Δt N)²/N（F = 1、ρ_重 = 1）。固定 MAC（算術の質量）と、現行の模型（修正なし）を並べる。
   模型の省略は 8.1 節のとおり（基底の流れによる移流なし、VOF の上流の切り替えなし）。界面が面から離れた位置（+0.001・+0.01 セル）は、模型に無い。
2. 二層の定常の Couette・Poiseuille（x に一様。1 次元）：界面の位置（面の上、セルの中央、面から 0.3 h）、粘度比 1・55、
   節点の粘度（算術・調和）× 割合の取り方（セルの体積率の平均・線分の上の真の割合）。最大の誤差（相対）と次数。N = 16〜128。

3. 一様な速度の保存の、丸めの大きさ（1 次元。`349_transport_bounds.py` の run1d：重い相の帯の並進、提供側の値、質量と流束は厳密）：
   一様な w = 1 を運んだ後の max|w − 1|。密度比 1・1e3・1e6、N = 32・128、クーラン数 0.25・0.37、並進 1・10。`r ε`（密度比 × 2.2e-16）と並べる。

実行：python design/checks/319_v2_predictions.py        （numpy。数分）
"""

import importlib.util
import pathlib

import numpy as np


def _load(name):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(__file__).with_name(name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


if __name__ == "__main__":
    P = _load("319_mac_poiseuille")
    V = _load("319_mac_viscous")
    dts = (0.031, 0.057, 0.098, 0.29, 0.5, 1.0)
    print("1. #198 の増幅：1 ステップの写像のスペクトル半径の最大（界面が面の上）。固定 MAC（算術の質量） / 現行の模型（修正なし）。括弧は Π")
    for mu in ((1.0, 1.0 / 55.0), (1.0, 1.0)):
        print("  粘度比 %g" % (mu[0] / mu[1]))
        for n in (32, 64):
            for ratio in (100.0, 300.0, 1000.0):
                cells = []
                for d in dts:
                    new = P.worst(n, d, ratio=ratio, mu=mu)[0]
                    old = P._old.worst(n, d, ratio=ratio, mu=mu)[0]
                    cells.append("%.5f〔1 時間あたり %.2f〕 / %.3f (Π %.2g)" % (new, np.log(new) * n / d, old, ratio * d * d / n))
                print("    N = %-3d 密度比 %-5g " % (n, ratio) + "  ".join(cells))
    print("  T まで（t = 8）に、種 1e-12 が 1e-6 に届くのに要る半径（ステップ数 = 8 N/(Δt N)）：")
    for n in (32, 64):
        print("    N = %d: " % n + "  ".join("Δt N = %g：%.5f" % (d, np.exp(np.log(1e6) / (8 * n / d))) for d in dts))
    print("2. 二層の定常（1 次元）：最大の誤差（相対）。N = 16・32・64・128 と、次数")
    ns = (16, 32, 64, 128)
    for flow, force in (("Couette", 0.0), ("Poiseuille", 1.0)):
        for muratio in (1.0, 55.0):
            for pos_name, off in (("面の上", 0.0), ("セルの中央", 0.5), ("面から 0.3 h", 0.3)):
                for mean, fraction in (("harmonic", "segment"), ("arithmetic", "segment"), ("harmonic", "cells"), ("arithmetic", "cells")):
                    e = [V.layered(n, 0.5 + off / n, 1.0, 1.0 / muratio, force, mean, fraction) for n in ns]
                    o = V.orders(e)
                    print("    %-10s 粘度比 %-3g %-12s %-10s %-8s 誤差 %s  次数 %s" % (
                        flow, muratio, pos_name, mean, fraction, " ".join("%.1e" % x for x in e), " ".join("%.2f" % x for x in o)))
    print("3. 一様な速度の保存の丸め（1 次元、提供側の値）：max|w − 1|。並進 1 → 10")
    T = _load("349_transport_bounds")
    for form in ("dual", "cell"):
        for ratio in (1.0, 1e3, 1e6):
            worst = [0.0, 0.0]
            for n in (32, 128):
                for C in (0.25, 0.37):
                    for i, travel in enumerate((1.0, 10.0)):
                        w = T.run1d(n, ratio, C, form, "donor", int(travel * n / C), 0.3 + 0.3 / n, 0.7 + 0.3 / n, lambda x: np.full_like(x, 1.0))[1]
                        worst[i] = max(worst[i], float(np.abs(w - 1.0).max()))
            print("    %-5s 密度比 %-6g 最大 %.2e → %.2e   （r ε = %.1e。比 %.2f → %.2f）" % (
                form, ratio, worst[0], worst[1], ratio * 2.2e-16, worst[0] / (ratio * 2.2e-16), worst[1] / (ratio * 2.2e-16)))

