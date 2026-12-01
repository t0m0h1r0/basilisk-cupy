"""design/319 の 16.2 節（種の決まり、第 2 版）の、参照の実装と自己試験（17.3 節の Y0-5）。ソルバーは動かさない。
`319_v2_reading.py` の読み（`verdict`：語・`g`・σ の線・絶対の条件）は、変えずに呼ぶ。足すのは、種の大きさの決め方と、前提の雑音の線だけ。

決まり（16.2 節）
  1. 雑音の水準 n0（種 0 の本の最初の区間の最大）。読みに使うのは n0′ = max(n0, 64 ε U_ref)（ε = 2.22e-16）。
  2. 探りの本（種 s_p = 1e-8、最初の区間だけ）で、応答の係数 c = m_1(s_p)/s_p を測る。
  3. 種 s1 = max(100 n0′, 90 n0′/c)、s2 = 10 s1。
  4. 上限：s2 ≤ 1e-7、かつ c s2 ≤ 1e-7。満たせなければ「この種では読めない」。
  6. 前提：種つきの 2 本とも m_1 ≥ 30 n0′。満たさなければ INVALID（流し直しはしない）。
  読みは、`319_v2_reading.verdict` に n0′ を渡したもの。

自己試験の期待（実行の前に固定。このコミットを push してから流す）
  (T1) n0 = 1.11e-16・2.22e-16 → n0′ はどちらも 1.4211e-14（64 ε）。n0 = 3.11e-15 → 1.4211e-14。n0 = 1e-11 → 1e-11。
  (T2) 種：(n0, c) = (2.22e-16, 3.0e-4) → s1 = 4.263e-09。(2.22e-16, 6.4e-4) → 1.998e-09。(3.11e-15, 0.3) → 4.263e-12。
       (2.22e-16, 20) → 1.421e-12（100 n0′ の側）。4 つとも「読める」。(2.22e-16, 1.0e-4) → s2 = 1.279e-07 で「この種では読めない」。
       (1e-11, 200) → s1 = 1e-9、c s2 = 2e-6 で「この種では読めない」（応答が絶対の条件に近すぎる）。
  (T3) V-2 の N = 64・粘度比 1 の型の合成の本（xu = c s e^{−t/0.05} + n0 × [0.7, 1.9] の乱数、c = 4.5e-4、n0 = 2.22e-16）：
       旧い決まりの種（1e-11・1e-10）を、旧い読み（n0 のまま）で読む → 「INVALID」（本番の再現）。
       第 2 版の種を、n0′ で読む → 「伸びない」。
  (T4) 同じ c で、応答が率 0.3 で伸びる合成の本（xu = c s e^{0.3 t} + 雑音）を、第 2 版の種・n0′ で読む → 「食い違い」
       （種に依らない成長はあるが、値が床 1e-9 の下なので、床つきの g は 1：(vii) の表の 3 行目）。
  (T5) 探りの本（種 1e-8、c = 4.5e-4 の合成）から測った c が、4.5e-4 の 1 % 以内。
  (T6) `319_v2_reading.py` の、もとの自己試験が、変えずに通る（別に流す）。

実行：python design/checks/319_v3_seed_rule.py
"""

import importlib.util
import pathlib

import numpy as np

_spec = importlib.util.spec_from_file_location("rd", pathlib.Path(__file__).with_name("319_v2_reading.py"))
RD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RD)

EPS = np.finfo(float).eps
S_PROBE, S2_MAX, RESP_MAX = 1e-8, 1e-7, 1e-7


def n0_prime(n0, uref=1.0):
    return max(float(n0), 64.0 * EPS * uref)


def response_coefficient(probe, s_probe=S_PROBE, t_end=8.0):
    """c = m_1 / s_p from the probe run (t, xu); only the first interval [0, t_end / 8] is used."""
    t, xu = np.asarray(probe[0], float), np.asarray(probe[1], float)
    return float(xu[t <= t_end / 8.0 * (1.0 + 1e-9)].max()) / s_probe


def seeds(n0, c, uref=1.0):
    """Returns (s1, s2, readable)."""
    n0p = n0_prime(n0, uref)
    s1 = max(100.0 * n0p, 90.0 * n0p / c)
    s2 = 10.0 * s1
    return s1, s2, bool(s2 <= S2_MAX * (1.0 + 1e-12) and c * s2 <= RESP_MAX * (1.0 + 1e-12))


def verdict(run1, run2, n0, t_end=8.0, uref=1.0):
    """The reading of 319_v2_reading with the noise line n0′. INVALID is final (no rerun)."""
    return RD.verdict(run1, run2, n0_prime(n0, uref), t_end)


def _decay(c, seed, k, n0, rate=-1.0 / 0.05, t_end=8.0):
    t = np.linspace(0.0, t_end, 1601)
    rng = np.random.default_rng(20261201 + k)
    xu = c * seed * np.exp(rate * t) + n0 * rng.uniform(0.7, 1.9, t.size)
    return t, xu, 2.0 * seed + 0.0 * t


if __name__ == "__main__":
    print("(T1) n0′：" + "  ".join("%.3e → %.4e" % (v, n0_prime(v)) for v in (1.11e-16, 2.22e-16, 3.11e-15, 1e-11)))
    assert all(abs(n0_prime(v) - 64 * EPS) < 1e-30 for v in (1.11e-16, 2.22e-16, 3.11e-15)) and n0_prime(1e-11) == 1e-11
    want = {(2.22e-16, 3.0e-4): (4.263e-09, True), (2.22e-16, 6.4e-4): (1.998e-09, True), (3.11e-15, 0.3): (4.263e-12, True),
            (2.22e-16, 20.0): (1.421e-12, True), (2.22e-16, 1.0e-4): (1.279e-08, False), (1e-11, 200.0): (1e-9, False)}
    for (n0, c), (s1w, okw) in want.items():
        s1, s2, ok = seeds(n0, c)
        print("(T2) n0 = %.3g、c = %.3g：s1 = %.3e、s2 = %.3e、c s2 = %.2e、%s" % (n0, c, s1, s2, c * s2, "読める" if ok else "この種では読めない"))
        assert abs(s1 / s1w - 1.0) < 2e-3 and ok == okw, (n0, c, s1, ok)
    c, n0 = 4.5e-4, 2.22e-16
    old = RD.verdict(_decay(c, 1e-11, 1, n0), _decay(c, 1e-10, 2, n0), n0)[0]
    s1, s2, ok = seeds(n0, c)
    new = verdict(_decay(c, s1, 3, n0), _decay(c, s2, 4, n0), n0)[0]
    print("(T3) 旧い決まり（種 1e-11・1e-10、n0 のまま）：%s（期待 INVALID）。第 2 版（種 %.2e・%.2e、n0′）：%s（期待 伸びない）" % (old, s1, s2, new))
    assert old == "INVALID" and new == "伸びない"
    grow = verdict(_decay(c, s1, 5, n0, rate=0.3), _decay(c, s2, 6, n0, rate=0.3), n0)[0]
    print("(T4) 率 0.3 で伸びる本、第 2 版の種：%s（期待 食い違い）" % grow)
    assert grow == "食い違い"
    cm = response_coefficient(_decay(c, S_PROBE, 7, n0)[:2])
    print("(T5) 探りの本から測った c：%.4e（期待 4.5e-4 の 1 %% 以内）" % cm)
    assert abs(cm / c - 1.0) < 0.01
    print("ok")
