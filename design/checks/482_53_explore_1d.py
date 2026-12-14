"""#482 順 53：**探索（見込みを置いていない。採否の読みには使わない）**。1 次元の二相の模型（`482_46b_two_phase_1d.py` の `M1D`。格子にそろった界面）で、
s = 密度比 × クーラン数 に依らずに 2 次になりそうな形を探した記録。門つき（`_template.entry`）。確かめは、別の模型（`482_53_oblique_lattice.py`）で、見込みを固定して行う。

試した形（輸送 dm = 時間について細かい提供側の値、d1 = 1 ステップ）
  R2h：対称な鎖で、段の質量を、各半分の区間の「質量の逆数の時間平均の逆数」（質量の履歴を厳密に積分）にした物。 R2H：同じ物を、ステップ全体の平均で。
  BEu：輸送と粘性を分けない・陰的（保存の形、厳密な掃過の質量、終わりの値）。 CNu：分けない・台形（保存の形、厳密な掃過の質量）。
読み：逐次の差の次数 p_k = log2(‖u_k − u_{k+1}‖ / ‖u_{k+1} − u_{k+2}‖)、τ = h/(2j)、j = 1〜256、n = 16、粘度比 1、a = 0。

道具の行：(T1) 係数が動かない時（密度比 1）、R2・CNu は 2 次（[1.9, 2.1]）、BEu は 1 次（[0.9, 1.1]）。
          (S1 感度) 密度比 1000 にすると、R2（dm）の次数の最小が 1.5 未満に下がる（`482_46c` の記録の向き）。

実行の記録（探索。値を見てから書いた）
    r=10 R2/dm: 次数 1.37 1.70 1.89 1.97 1.99 2.00 2.00 ｜ P1b/dm: 1.17 1.46 1.68 1.83 1.92 1.96 1.98 ｜ CNu/d1: 1.81 1.85 1.92 1.97 1.99 2.00 2.00 ｜ BEu/d1: 0.84〜1.00 ｜ R2/d1・P1b/d1: 1.16 → 1.00
    r=100 R2/dm: 0.81 0.85 0.98 1.24 1.55 1.79 1.93 ｜ P1b/dm: 0.94 0.98 1.05 1.16 1.35 1.58 1.77 ｜ CNu/d1: 2.16 1.52 1.22 1.28 1.52 1.76 1.91 ｜ R2/d1・P1b/d1: 1.18 → 1.01
    r=1000 R2/dm: 1.27 0.91 0.53 0.64 0.75 0.88 1.12 ｜ P1b/dm: 1.25 1.23 0.89 0.64 0.77 0.91 1.04 ｜ CNu/d1: 1.60 1.94 1.71 1.05 0.85 0.93 1.12 ｜ R2/d1・P1b/d1: 1.18 → 1.01
    参照（R2・dm・j = 512）との誤差での次数（j = 1〜64）：r=1000 R2h: 1.24 1.22 1.15 1.05 0.99 1.04 ｜ R2H: 1.26 1.24 1.19 1.15 1.18 1.29（r=10 では R2 と同じく 2 に近づく）
  事実：(1) 質量の履歴を厳密に積分して段の質量に使っても（R2h・R2H）、s が大きい間は 1 次のまま。
        (2) 輸送と粘性を分けない台形（CNu）も、s の中間の帯（3〜60）で 1 次に近づく（s が非常に大きい所では 1.6〜1.9）。分けない陰的（BEu）は、もともと 1 次。
        (3) 輸送が 1 ステップの提供側の値（d1）だと、どの形も 1.0〜1.2 で、差の大きさは密度比に依らない（j = 128 で 2.0e-4〜2.1e-4）：輸送そのものの時間の誤差が主。
"""

from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_spec = importlib.util.spec_from_file_location("m46b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "482_46b_two_phase_1d.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
GAMMA, CC = B.GAMMA, B.CC


class MX(B.M1D):
    def meff(self, t0, t1):
        """質量の逆数の時間平均の逆数（m は区分的に 1 次なので、小さい区間ごとに ∫dt/m を厳密に）。"""
        nm = max(1, int(round((t1 - t0) / self.delta)))
        ms = np.array([self.mass(t0 + (t1 - t0) * k / nm) for k in range(nm + 1)])
        m0, m1 = ms[:-1], ms[1:]
        d = m1 - m0
        with np.errstate(divide="ignore", invalid="ignore"):
            I = np.where(np.abs(d) > 1e-14 * m0, np.log(m1 / m0) / np.where(d == 0, 1, d), 1.0 / m0)
        return nm / I.sum(0)

    def sd_m(self, m, t, s):
        S = np.linalg.solve(np.diag(m) + GAMMA * s * self.K(t), np.diag(m))
        return S @ (self.eye + CC * (S - self.eye))

    def step(self, form, t, tau, Tm, eta=1.0):
        if form == "R2h":
            return self.sd_m(self.meff(t + 0.5 * tau, t + tau), t + tau, 0.5 * tau) @ Tm @ self.sd_m(self.meff(t, t + 0.5 * tau), t, 0.5 * tau)
        if form == "R2H":
            me = self.meff(t, t + tau)
            return self.sd_m(me, t + tau, 0.5 * tau) @ Tm @ self.sd_m(me, t, 0.5 * tau)
        if form in ("BEu", "CNu"):
            m0, m1, mf = self.mass(t), self.mass(t + tau), self.swept(t, tau)
            Fl = -np.diag(np.roll(mf, -1)).astype(float)
            Fl[self.i, (self.i - 1) % self.n] += mf
            if form == "BEu":
                return np.linalg.solve(np.diag(m1) - Fl + tau * self.K(t + tau), np.diag(m0))
            return np.linalg.solve(np.diag(m1) - 0.5 * (Fl - tau * self.K(t + tau)), np.diag(m0) + 0.5 * (Fl - tau * self.K(t)))
        return super().step(form, t, tau, Tm, eta)


def succ(ratio, form, kind, js=(1, 2, 4, 8, 16, 32, 64, 128, 256), n=16, micro=1024):
    md = MX(n, ratio, 1.0, 0.0)
    md.delta = md.h / micro
    us = [md.run(form, j, kind) for j in js]
    d = [md.err(us[k], us[k + 1]) for k in range(len(js) - 1)]
    return d, B.orders(d)


def tools():
    ok = {}
    o = {f: succ(1.0, f, k, js=(1, 2, 4, 8, 16))[1] for f, k in (("R2", "dm"), ("CNu", "d1"), ("BEu", "d1"))}
    ok["T1"] = all(1.9 <= x <= 2.1 for f in ("R2", "CNu") for x in o[f]) and all(0.9 <= x <= 1.1 for x in o["BEu"][-1:])
    print("(T1) 係数が動かない時：" + "、".join("%s %s" % (f, "・".join("%.2f" % x for x in v)) for f, v in o.items()) + "  %s" % ("当たり" if ok["T1"] else "外れ"))
    o2 = succ(1000.0, "R2", "dm", js=(1, 2, 4, 8, 16, 32))[1]
    ok["S1 感度"] = min(o2) < 1.5
    print("(S1 感度) 密度比 1000 の R2（dm）の次数 %s  %s" % ("・".join("%.2f" % x for x in o2), "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    for ratio in (10.0, 100.0, 1000.0):
        for form, kind in (("R2", "dm"), ("P1b", "dm"), ("R2h", "dm"), ("R2H", "dm"), ("CNu", "d1"), ("BEu", "d1"), ("R2", "d1"), ("P1b", "d1")):
            d, o = succ(ratio, form, kind)
            print("（探索）r=%g %s/%s：差（j = 1・128）%.2e・%.2e、次数 %s" % (ratio, form, kind, d[0], d[-1], " ".join("%.2f" % x for x in o)))


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
