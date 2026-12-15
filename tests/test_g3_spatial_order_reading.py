"""prototypes/g3_reading/spatial_order.py（docs/notes/171 の読みの台本）：合成の誤差の表の上の既知の答えの行（K-c・K-d）。
方式の名：二相の輸送の誤差の表の読み方。CCD ではない。輸送は流さない（合成の表だけ）。"""
import math

import pytest

from prototypes.g3_reading import spatial_order as S

NS = [32, 64, 128, 256]


def _rq(*a, **k):
    k.setdefault('time_ok', None); k.setdefault('allow_unchecked', k['time_ok'] is None)
    return S.read_quantity(*a, **k)


def _re(*a, **k):
    k.setdefault('time_ok', None); k.setdefault('allow_unchecked', k['time_ok'] is None)
    return S.read_from_es(*a, **k)


def table(a_coef, b_coef, p_t, p_s=2.0, dt0=0.2, nd=4):
    """e(N, Δt) = a h^p_s + b Δt^p_t（h = 1/N）。N ごとに Δt を半分にしていく nd 個。"""
    return [[a_coef * (1.0 / N) ** p_s + b_coef * (dt0 / 2 ** k) ** p_t for k in range(nd)] for N in NS]


def test_kc_extrapolation_recovers_space_part_and_time_order():
    for p in (1.0, 2.0):
        for N, ser in zip(NS, table(1.0, 3.0, p)):
            ex = S.extrapolate_dt(ser)
            assert ex["ok"] and ex["p"] == pytest.approx(p, abs=1e-9)
            assert ex["e_s"] == pytest.approx((1.0 / N) ** 2, rel=1e-9)
        w, why, o1, o2, es = _rq(NS, table(1.0, 3.0, p))
        assert w == S.WORD_2 and o2 == pytest.approx(2.0, abs=1e-6)


def test_kc_dt_proportional_to_h_is_not_an_order():
    """Δt ∝ h（E5 の形）で時間 1 次が残ると、合成の傾きは 1 に引かれる：1 次と読まれる（=空間の次数ではない）。
    外挿を使うと 2 次と読む。"""
    c = 0.5                                   # Δt = c h
    comb = [1.0 * (1.0 / N) ** 2 + 3.0 * (c / N) for N in NS]
    sl = S.slopes(NS, comb)
    w, _ = S.word(sl[-2], sl[-1])
    assert w == S.WORD_1                      # 合成の読みは「1 次」（空間は 2 次なのに）
    assert _rq(NS, table(1.0, 3.0, 1.0))[0] == S.WORD_2
    comb2 = [1.0 * (1.0 / N) ** 2 + 3.0 * (c / N) ** 2 for N in NS]   # 時間 2 次なら、合成も 2 次
    sl2 = S.slopes(NS, comb2)
    assert S.word(sl2[-2], sl2[-1])[0] == S.WORD_2


def test_kc_first_order_space_reads_first_order():
    assert _rq(NS, table(1.0, 3.0, 2.0, p_s=1.0))[0] == S.WORD_1


def test_extrapolation_sufficiency_and_failure_words():
    ser3 = table(1.0, 3.0, 1.0, nd=3)
    assert _rq(NS, ser3)[0] == S.WORD_X            # Δt が 3 通りだけ：十分性が測れない
    bad = [[1.0, 2.0, 4.0, 8.0] for _ in NS]                   # 誤差が Δt を半分にすると増える
    assert _rq(NS, bad)[0] == S.WORD_X
    coarse = [1e-3 + 2 * d + 30 * d * d for d in (0.8, 0.4, 0.2, 0.1)]       # 1 次と 2 次が混ざる・漸近の前：外挿の差が大きい
    assert S.extrapolate_dt(coarse)["ok"] is False
    assert _rq(NS, [coarse] * 4)[0] == S.WORD_X
    assert _rq([32, 64, 128], table(1.0, 3.0, 1.0)[:3])[0] == S.WORD_X   # 格子が 3 つ
    tiny = [[1e-14 * (1 + 0.5 ** k) for k in range(4)] for _ in NS]
    assert _rq(NS, tiny)[0] == S.WORD_X            # 丸めの大きさ


def test_word_boundaries():
    assert S.word(1.9, 1.8)[0] == S.WORD_2
    assert S.word(1.9, 1.79)[0] == S.WORD_X
    assert S.word(1.0, 1.3)[0] == S.WORD_1 and S.word(1.0, 0.7)[0] == S.WORD_1
    assert S.word(1.0, 1.31)[0] == S.WORD_X and S.word(1.0, 0.69)[0] == S.WORD_X
    assert S.word(1.0, 2.0)[0] == S.WORD_X                      # |o2 - o1| > 0.4
    assert S.word(None, 2.0)[0] == S.WORD_X
    assert S.slopes([1, 2], [1.0, 0.0]) == [None] and S.slopes([1, 2], [1.0, 0.25]) == [pytest.approx(2.0)]


def test_ref_sufficiency():
    assert S.ref_ok(1.0, 0.1) and not S.ref_ok(1.0, 0.11) and not S.ref_ok(1.0, None)
    refs = [1e-9, 1e-9, 1e-9, 1e-9]
    ok = _rq(NS, table(1.0, 3.0, 1.0), refs=refs)
    assert ok[0] == S.WORD_2
    # 最後の N で参照が粗い（e_s=(1/256)^2≈1.5e-5 に対して d_ref=1e-5 は 0.1 e_s を超える）：読めない
    ng = _rq(NS, table(1.0, 3.0, 1.0), refs=[1e-9, 1e-9, 1e-9, 1e-5])
    assert ng[0] == S.WORD_X and "参照" in ng[1]


def test_kd_phases_and_times_overall_word():
    good = table(1.0, 3.0, 1.0)
    first = table(1.0, 3.0, 1.0, p_s=1.0)
    words = {}
    for ph in (0, 1, 2):
        for tm in ("T/4", "T/2", "T"):
            words[(ph, tm)] = _rq(NS, good)[0]
    assert S.overall(words)[0] == "(M2) の線に届く"
    words[(1, "T/2")] = _rq(NS, first)[0]          # 1 つの位相・1 つの時刻だけ 1 次
    w, which = S.overall(words)
    assert w == "(M2) の線に届かない" and which == [(1, "T/2")]
    words2 = {k: _rq(NS, good)[0] for k in words}
    nonmono = [[1.0, 3.0, 2.0, 5.0] for _ in NS]
    words2[(2, "T")] = _rq(NS, nonmono)[0]
    assert S.overall(words2) == (S.WORD_X, [(2, "T")])         # 位相で散る：読めない
    both = dict(words2); both[(0, "T/4")] = S.WORD_1
    assert S.overall(both)[0] == "(M2) の線に届かない"         # 1 次が在れば、読めないより優先
    assert S.overall({})[0] == S.WORD_X


def test_intermediate_time_not_collapsed():
    """中間の時刻が T と同じ語に潰れない：T/2 だけ別の表で 1 次。"""
    at_T = _rq(NS, table(1.0, 3.0, 1.0))[0]
    at_half = _rq(NS, table(1.0, 3.0, 1.0, p_s=1.0))[0]
    assert at_T == S.WORD_2 and at_half == S.WORD_1


def _series_from_space_errors(es, p_t=1.0, b=3.0, dt0=0.2, nd=4):
    return [[e + b * (dt0 / 2 ** k) ** p_t for k in range(nd)] for e in es]


def test_last_two_pairs_are_read_not_the_first():
    """漸近の前の最初の対（傾き 1.3）は読まない：最後の 2 対（1.6・1.95）で「2 次以上」。"""
    es = [1e-2]
    for s in (1.3, 1.6, 1.95):
        es.append(es[-1] / 2 ** s)
    w, why, o1, o2, _ = _rq(NS, _series_from_space_errors(es))
    assert (o1, o2) == (pytest.approx(1.6, abs=1e-6), pytest.approx(1.95, abs=1e-6)) and w == S.WORD_2


def test_floor_is_a_word_not_an_order():
    """丸めの大きさの誤差は、傾きが 2 に見えても「読めない」。"""
    es = [1e-14 * (32.0 / N) ** 2 for N in NS]
    w, why, *_ = _rq(NS, _series_from_space_errors(es, b=1e-14))
    assert w == S.WORD_X and "丸め" in why


def test_flat_series_needs_no_extrapolation_and_from_es_entry():
    """時間の誤差が丸めの下（Δt に依らない系列：K-1・細かい格子）：外挿なしで読む。完全に平らでも「読めない」にならない。"""
    flat = [[(1.0 / N) ** 2] * 4 for N in NS]
    ex = S.extrapolate_dt(flat[0])
    assert ex["ok"] and ex["e_s"] == flat[0][0] and ex.get("flat") is True
    assert _rq(NS, flat)[0] == S.WORD_2
    near_flat = [[(1.0 / N) ** 2 * (1 + 0.005 * 2.0 ** -k) for k in range(4)] for N in NS]
    assert S.extrapolate_dt(near_flat[0]).get("flat") is True            # 変化 ≤ 0.01 e
    notflat = [[(1.0 / N) ** 2 * (1 + 0.2 * 2.0 ** -k) for k in range(4)] for N in NS]
    assert S.extrapolate_dt(notflat[0]).get("flat") is None              # 変化が 0.01 e を超える：外挿の枝
    es = [(1.0 / N) ** 2 for N in NS]
    assert _re(NS, es)[0] == S.WORD_2
    assert _re(NS, [(1.0 / N) for N in NS])[0] == S.WORD_1
    assert _re(NS[:3], es[:3])[0] == S.WORD_X
    assert _re(NS, [1e-14 * (32.0 / N) ** 2 for N in NS])[0] == S.WORD_X
    assert _re(NS, es, refs=[1e-9, 1e-9, 1e-9, 1e-5])[0] == S.WORD_X


def test_only_the_last_three_grids_are_checked():
    """読むのは最後の 2 対＝最後の 3 つの N：最初の N（漸近の前）の参照・外挿の十分性が欠けても、語は変わらない（G の指摘）。"""
    good = table(1.0, 3.0, 1.0)
    assert _rq(NS, good, refs=[1.0, 1e-9, 1e-9, 1e-9])[0] == S.WORD_2          # N=32 だけ参照が粗い
    first_bad = [[1.0, 2.0, 4.0, 8.0]] + good[1:]                                          # N=32 の Δt 系列が壊れている
    assert _rq(NS, first_bad)[0] == S.WORD_2
    last_bad = good[:3] + [[1.0, 2.0, 4.0, 8.0]]
    assert _rq(NS, last_bad)[0] == S.WORD_X                                    # 使う N が壊れていれば読めない
    es = [(1.0 / N) ** 2 for N in NS]
    assert _re(NS, es, refs=[1.0, 1e-9, 1e-9, 1e-9])[0] == S.WORD_2
    assert _re(NS, es, refs=[1e-9, 1.0, 1e-9, 1e-9])[0] == S.WORD_X
    assert _re(NS, [1e-14 * 0 + 1.0, 1e-14, 1e-14 / 4, 1e-14 / 16])[0] == S.WORD_X     # 使う N が丸めの下


def test_read_from_es_reads_the_last_two_pairs_not_the_first():
    es = [1e-2]
    for s in (1.3, 1.6, 1.95):
        es.append(es[-1] / 2 ** s)
    w, why, o1, o2, used = _re(NS, es)
    assert w == S.WORD_2 and (o1, o2) == (pytest.approx(1.6, abs=1e-6), pytest.approx(1.95, abs=1e-6))
    assert used == es[-3:]


def test_time_gate():
    """時刻の門：測る時刻が一致していない列（check_time_alignment が OK でない）は、次数の見かけを作り得るので「読めない」。"""
    good = table(1.0, 3.0, 1.0)
    assert _rq(NS, good, time_ok=[True] * 4)[0] == S.WORD_2
    w, why, *_ = _rq(NS, good, time_ok=[True, True, False, True])
    assert w == S.WORD_X and "時刻の門" in why
    assert _rq(NS, good, time_ok=[False, True, True, True])[0] == S.WORD_2      # 使わない最初の N は問わない
    es = [(1.0 / N) ** 2 for N in NS]
    assert _re(NS, es, time_ok=[True] * 4)[0] == S.WORD_2
    assert _re(NS, es, time_ok=[True, True, True, False])[0] == S.WORD_X


def test_missing_time_gate_is_not_silently_skipped():
    """time_ok を渡さない呼びは「読めない」（門が黙って外れない：C の軽微）。明示の allow_unchecked だけが通す。"""
    good = table(1.0, 3.0, 1.0)
    w, why, *_ = S.read_quantity(NS, good)
    assert w == S.WORD_X and "時刻の門" in why
    es = [(1.0 / N) ** 2 for N in NS]
    assert S.read_from_es(NS, es)[0] == S.WORD_X
    assert S.read_quantity(NS, good, allow_unchecked=True)[0] == S.WORD_2
    assert S.read_from_es(NS, es, allow_unchecked=True)[0] == S.WORD_2


def test_time_gate_does_not_read_status_words_as_truthy():
    """記録の状態の語を渡す読み方（"OK" だけが通る）：'INVALID'・'確かめられない'・None・1 は門を通さない（G の指摘）。"""
    good = table(1.0, 3.0, 1.0)
    es = [(1.0 / N) ** 2 for N in NS]
    assert S.read_quantity(NS, good, time_ok=["OK"] * 4)[0] == S.WORD_2
    assert S.read_from_es(NS, es, time_ok=["OK"] * 4)[0] == S.WORD_2
    for bad in ("INVALID", "確かめられない", None, 1, "ok", "", "OK "):
        assert S.read_quantity(NS, good, time_ok=["OK", "OK", bad, "OK"])[0] == S.WORD_X, bad
        assert S.read_from_es(NS, es, time_ok=["OK", "OK", "OK", bad])[0] == S.WORD_X, bad
    assert S.read_from_es(NS, es, time_ok=["INVALID", "OK", "OK", "OK"])[0] == S.WORD_2      # 使わない最初の N は問わない
