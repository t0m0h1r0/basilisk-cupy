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

第 2 版（品質保証の判定、PR #396：重大 1・軽微 2、監修の軽微 1。期待は、実行の前に固定：このコミットを push してから流す）
  直すこと  非有限（NaN・inf）の種 0 の本・探りの本は、`319_v2_reading` と同じく**「不成立（発散）」を最優先で返す**（第 1 版は、探りの本の NaN が
            「この種では読めない」に、種 0 の本の NaN が「INVALID」に化けた）。探りの本が最初の区間の終わり（t_end/8）に届いていない・点が無い
            場合は「確かめられない（未完了）」。入口は `plan(n0, probe)`：(状態, s1, s2, c) を返す。
  この実装が見ないもの（**読みの道具の側で、別に当てる**：監修の軽微）：求解の収束、記録の点の数（予定のステップ数との一致）、
            段 5（速度の種への切り替え）、段 7（検出の力の注記）。
  足した自己試験の期待
  (T7)  探りの本に NaN → plan の状態「不成立（発散）」。inf も同じ。種 0 の本が NaN（n0 = nan）→ plan も verdict も「不成立（発散）」。
  (T8)  探りの本を t = 0.5 で切る（t_end/8 = 1 に届かない）→「確かめられない（未完了）」。点が 0 個 → 同じ。
  (T9)  m_1 が 30 n0 と 30 n0′ の間の本（n0 = 2.22e-16、m_1 = 20 n0′ = 2.8e-13）→ verdict は「INVALID」（生の n0 を渡すと通ってしまう組）。
  (T10) 探りの本：(i) 最初の区間の中に山がある（t = 0.4 で最大 3 c s_p、t = 0 では c s_p）→ c は 3 × 4.5e-4 の 1 % 以内。
        (ii) 最初の区間の後に伸びる（t > 1 で 100 倍）→ c は 4.5e-4 の 1 % 以内（最初の区間だけを使う）。
  (T11) (T2) の s2 が s1 の 10 倍（6 通り。相対 1e-12）。
  (T12) U_ref = 5：n0′ = 320 ε = 7.105e-14。seeds(2.22e-16, 3.0e-4, uref = 5) の s1 = 2.132e-08（uref = 1 の 5 倍）。

第 3 版（監修・品質保証の軽微、対象 46cb896。期待は、実行の前に固定：このコミットを push してから流す）
  直すこと  `plan` は、n0′ > 1e-9（雑音が高い）を、発散・未完了の次に見て、**「確かめられない（雑音）」**を返す（`319_v2_reading` と同じ語。
            種つきの本を流さずに F に上げる：段 5 に回さない、大きな種を返さない）。
  (T13) plan(2e-9, 探りの本) → 「確かめられない（雑音）」、s1・s2 は None。
  (T14) plan を通した上限：c = 1.0e-4 の探りの本（n0 = 2.22e-16）→ 「この種では読めない」。c = 4.5e-4 → 「読める」、s1 = 2.842e-09。
  (T15) plan を通した U_ref：plan(2.22e-16, c = 4.5e-4 の探りの本, uref = 5) の s1 = 1.421e-08（uref = 1 の 5 倍）。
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


DIVERGED, UNFINISHED, UNREADABLE, READABLE = "不成立（発散）", "確かめられない（未完了）", "この種では読めない", "読める"
NOISY, N0_MAX = "確かめられない（雑音）", 1e-9


def response_coefficient(probe, s_probe=S_PROBE, t_end=8.0):
    """(c, state): c = m_1 / s_p from the probe run (t, xu); only the first interval [0, t_end / 8] is used.
    state is DIVERGED for non-finite values, UNFINISHED if the probe does not reach t_end / 8, else None."""
    t, xu = np.asarray(probe[0], float), np.asarray(probe[1], float)
    if not (np.isfinite(t).all() and np.isfinite(xu).all()):
        return float("nan"), DIVERGED
    t1 = t_end / 8.0
    if t.size == 0 or t.max() < t1 * (1.0 - 1e-9):
        return float("nan"), UNFINISHED
    return float(xu[t <= t1 * (1.0 + 1e-9)].max()) / s_probe, None


def plan(n0, probe, uref=1.0, s_probe=S_PROBE, t_end=8.0):
    """The entry point before the seeded runs: (state, s1, s2, c). Non-finite inputs come first, as in 319_v2_reading."""
    c, state = response_coefficient(probe, s_probe, t_end)
    if not np.isfinite(n0) or state == DIVERGED:
        return DIVERGED, None, None, c
    if state == UNFINISHED:
        return UNFINISHED, None, None, c
    if n0_prime(n0, uref) > N0_MAX:                # the noise is too high: no seeded runs (as 319_v2_reading)
        return NOISY, None, None, c
    if not c > 0.0:
        return UNREADABLE, None, None, c
    s1, s2, ok = seeds(n0, c, uref)
    return (READABLE if ok else UNREADABLE), s1, s2, c


def seeds(n0, c, uref=1.0):
    """Returns (s1, s2, readable)."""
    n0p = n0_prime(n0, uref)
    s1 = max(100.0 * n0p, 90.0 * n0p / c)
    s2 = 10.0 * s1
    return s1, s2, bool(s2 <= S2_MAX * (1.0 + 1e-12) and c * s2 <= RESP_MAX * (1.0 + 1e-12))


def verdict(run1, run2, n0, t_end=8.0, uref=1.0):
    """The reading of 319_v2_reading with the noise line n0′. INVALID is final (no rerun).
    A non-finite n0 (the unseeded run diverged) is DIVERGED, before anything else."""
    if not np.isfinite(n0):
        return DIVERGED, {}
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
        assert abs(s2 / (10.0 * s1) - 1.0) < 1e-12                                  # (T11)
    c, n0 = 4.5e-4, 2.22e-16
    old = RD.verdict(_decay(c, 1e-11, 1, n0), _decay(c, 1e-10, 2, n0), n0)[0]
    s1, s2, ok = seeds(n0, c)
    new = verdict(_decay(c, s1, 3, n0), _decay(c, s2, 4, n0), n0)[0]
    print("(T3) 旧い決まり（種 1e-11・1e-10、n0 のまま）：%s（期待 INVALID）。第 2 版（種 %.2e・%.2e、n0′）：%s（期待 伸びない）" % (old, s1, s2, new))
    assert old == "INVALID" and new == "伸びない"
    grow = verdict(_decay(c, s1, 5, n0, rate=0.3), _decay(c, s2, 6, n0, rate=0.3), n0)[0]
    print("(T4) 率 0.3 で伸びる本、第 2 版の種：%s（期待 食い違い）" % grow)
    assert grow == "食い違い"
    cm, st = response_coefficient(_decay(c, S_PROBE, 7, n0)[:2])
    print("(T5) 探りの本から測った c：%.4e（期待 4.5e-4 の 1 %% 以内）" % cm)
    assert st is None and abs(cm / c - 1.0) < 0.01
    t, xu, _ = _decay(c, S_PROBE, 8, n0)
    for name, bad in (("NaN", np.where(t > 0.3, np.nan, xu)), ("inf", np.where(t > 0.3, np.inf, xu))):
        st = plan(n0, (t, bad))[0]
        print("(T7) 探りの本に %s：%s（期待 %s）" % (name, st, DIVERGED))
        assert st == DIVERGED
    st1, st2 = plan(float("nan"), (t, xu))[0], verdict(_decay(c, s1, 3, n0), _decay(c, s2, 4, n0), float("nan"))[0]
    print("(T7) 種 0 の本が NaN（n0 = nan）：plan %s、verdict %s（期待 どちらも %s）" % (st1, st2, DIVERGED))
    assert st1 == DIVERGED and st2 == DIVERGED
    st3, st4 = plan(n0, (t[t <= 0.5], xu[t <= 0.5]))[0], plan(n0, (t[:0], xu[:0]))[0]
    print("(T8) 探りの本を t = 0.5 で切る：%s。点が 0 個：%s（期待 どちらも %s）" % (st3, st4, UNFINISHED))
    assert st3 == UNFINISHED and st4 == UNFINISHED
    n0p = n0_prime(n0)
    mid = lambda seed_m1, k: (t, seed_m1 * np.exp(-t / 0.05) + n0 * np.random.default_rng(k).uniform(0.7, 1.9, t.size), 1e-9 + 0 * t)   # noqa: E731
    v9 = verdict(mid(20 * n0p, 11), mid(200 * n0p, 12), n0)[0]
    raw9 = RD.verdict(mid(20 * n0p, 11), mid(200 * n0p, 12), n0)[0]
    print("(T9) m_1 = 20 n0′（30 n0 と 30 n0′ の間）：%s（期待 INVALID）。生の n0 を渡した場合：%s（INVALID にならないことの確かめ）" % (v9, raw9))
    assert v9 == "INVALID" and raw9 != "INVALID"
    peak = c * S_PROBE * (1.0 + 2.0 * np.exp(-((t - 0.4) / 0.05) ** 2))
    late = c * S_PROBE * np.where(t > 1.0, 100.0, 1.0)
    c10a, c10b = response_coefficient((t, peak))[0], response_coefficient((t, late))[0]
    print("(T10) 山のある探りの本の c：%.4e（期待 %.4e の 1 %% 以内）。後で伸びる探りの本の c：%.4e（期待 %.4e の 1 %% 以内）" % (c10a, 3 * c, c10b, c))
    assert abs(c10a / (3 * c) - 1.0) < 0.01 and abs(c10b / c - 1.0) < 0.01
    s1u = seeds(2.22e-16, 3.0e-4, uref=5.0)[0]
    print("(T12) U_ref = 5：n0′ = %.4e（期待 7.105e-14）、s1 = %.4e（期待 2.132e-08）" % (n0_prime(2.22e-16, 5.0), s1u))
    assert abs(n0_prime(2.22e-16, 5.0) / 7.105e-14 - 1.0) < 1e-3 and abs(s1u / 2.132e-08 - 1.0) < 1e-3
    st13 = plan(2e-9, (t, xu))
    print("(T13) n0 = 2e-9：%s、s1 = %s（期待 %s、None）" % (st13[0], st13[1], NOISY))
    assert st13[0] == NOISY and st13[1] is None and st13[2] is None
    low = _decay(1.0e-4, S_PROBE, 21, n0)[:2]
    st14a, st14b = plan(n0, low), plan(n0, (t, xu))
    print("(T14) plan：c = 1e-4 の探りの本 → %s（期待 %s）。c = 4.5e-4 → %s、s1 = %.4e（期待 %s、2.842e-09）" % (st14a[0], UNREADABLE, st14b[0], st14b[1], READABLE))
    assert st14a[0] == UNREADABLE and st14b[0] == READABLE and abs(st14b[1] / 2.842e-09 - 1.0) < 2e-3
    st15 = plan(n0, (t, xu), uref=5.0)
    print("(T15) plan、U_ref = 5：s1 = %.4e（期待 1.421e-08）" % st15[1])
    assert abs(st15[1] / 1.421e-08 - 1.0) < 2e-3
    print("ok")
