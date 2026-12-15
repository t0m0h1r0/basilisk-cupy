"""G3「空間 2 次以上の読み方」の読みの台本（docs/notes/171_g3_spatial_order_reading_spec.md の 2 節の実装）。

方式の名：二相の輸送（試作の MAC・VOF・提供側〔donor〕の輸送）の**誤差の表の読み方**。CCD ではない。
この台本は輸送を流さない：誤差の表（量ごと・格子ごと・Δt ごと）を受けて、次の事だけをする。
  - 各 N で Δt を 4 通り（Δt, Δt/2, Δt/4, Δt/8）にした誤差から、時間の誤差を外挿で除いた空間の誤差 e_s(N) と、
    時間の次数 p_t を測る（p_t の期待値は使わない：G2 の語に依る〔空欄〕）。外挿の十分性＝最後の 2 つの外挿の差 ≤ 0.1 e_s。
  - Δt の影響が 0.01 e 以下の系列（K-1・細かい格子）は外挿せず最小 Δt の値を使う（「外挿なし」の枝）。
  - 参照解を使う時の十分性（d_ref ≤ 0.1 e）。
  - 最後の 2 対の傾き (o_2, その前 o_1) から、語（空間 2 次以上／空間 1 次のまま／読めない）。
  - 量（領域 × ノルム × 位相 × 時刻）の全体から、(M2) の線の語（届く／届かない／読めない）。
注：仕様の「Δt を 3 通り以上」の内、外挿の十分性を測るには 4 通りが要る（外挿 2 つの差）。3 通りだけの時は十分性が測れず「読めない」。
"""
import math

WORD_2 = "空間 2 次以上"
WORD_1 = "空間 1 次のまま"
WORD_X = "読めない"
SUFF = 0.1          # 外挿・参照の十分性の線（e に対する比）
FLAT = 0.01         # 「外挿なし」の線（Δt を半分にした e の変化 ≤ 0.01 e）
LINE_2 = 1.8        # (M2) の傾きの線
LINE_1 = (0.7, 1.3)  # 1 次の幅
STEADY = 0.4        # |o_2 - o_1| の線


def slopes(ns, errs):
    """log(e_i / e_{i+1}) / log(N_{i+1} / N_i)。誤差が 0 以下なら None。"""
    out = []
    for i in range(len(ns) - 1):
        a, b = errs[i], errs[i + 1]
        if a is None or b is None or a <= 0 or b <= 0:
            out.append(None)
        else:
            out.append(math.log(a / b) / math.log(ns[i + 1] / ns[i]))
    return out


def extrapolate_dt(errs):
    """errs＝[e(Δt), e(Δt/2), e(Δt/4), (e(Δt/8))]：同じ N の誤差（Δt を半分にしていく）。
    e = e_s + c Δt^p を 3 点ずつで解く。返す：dict(e_s, p, e_s_prev, ok, reason)。4 点が無いと十分性が測れない（ok=False）。"""
    if len(errs) >= 2 and errs[-1] > 0 and abs(errs[-1] - errs[-2]) <= FLAT * errs[-1]:
        # 時間の誤差が空間の誤差に比べて効いていない（Δt を半分にして e の変化 ≤ 0.01 e）：外挿しない（仕様 2.1 の「外挿なし」の枝）
        return {"ok": True, "e_s": errs[-1], "p": None, "reason": "外挿なし（Δt の影響が 0.01 e 以下）", "flat": True}
    if len(errs) < 3:
        return {"ok": False, "reason": "Δt が 3 通り未満"}

    def three(a, b, c):
        d1, d2 = a - b, b - c
        if d1 * d2 <= 0 or d2 == 0:
            return None
        r = d1 / d2
        if r <= 1.0 + 1e-12:
            return None
        p = math.log2(r)
        es = c - d2 / (2.0 ** p - 1.0)
        return es, p

    last = three(*errs[-3:])
    if last is None:
        return {"ok": False, "reason": "Δt の誤差が単調に減らない（外挿できない）"}
    es, p = last
    if len(errs) < 4:
        return {"ok": False, "e_s": es, "p": p, "reason": "Δt が 3 通りだけ：外挿の十分性が測れない"}
    prev = three(*errs[-4:-1])
    if prev is None:
        return {"ok": False, "e_s": es, "p": p, "reason": "前の外挿ができない"}
    es_prev = prev[0]
    ok = es > 0 and abs(es - es_prev) <= SUFF * abs(es)
    return {"ok": bool(ok), "e_s": es, "p": p, "e_s_prev": es_prev, "reason": "" if ok else "外挿の差が 0.1 e_s を超える"}


def ref_ok(e_used, d_ref):
    """参照の十分性：使う誤差ごとに d_ref ≤ 0.1 e。"""
    return d_ref is not None and e_used > 0 and d_ref <= SUFF * e_used


def word(o1, o2):
    """読みの表（仕様 2.4）。o1＝その前の対、o2＝最後の対。"""
    if o1 is None or o2 is None:
        return WORD_X, "傾きが出せない"
    if abs(o2 - o1) > STEADY:
        return WORD_X, "|o2 - o1| = %.2f > %.1f" % (abs(o2 - o1), STEADY)
    if o2 >= LINE_2:
        return WORD_2, ""
    if LINE_1[0] <= o2 <= LINE_1[1]:
        return WORD_1, ""
    return WORD_X, "o2 = %.2f が 1.3〜1.8 か 0.7 未満" % o2


def gate_ok(v):
    """時刻の門の 1 つの値：True か、記録の状態の語 "OK" だけが通る。"INVALID"・"確かめられない"・None・1 などは通さない
    （真偽の値として読まない：G の指摘 7734803561）。"""
    return v is True or v == "OK"


def read_quantity(ns, series, floor=1e-12, refs=None, time_ok=None, *, allow_unchecked=False):
    """1 つの量（領域 × ノルム × 位相 × 時刻）の読み。ns＝[N…]（4 つ以上）、series＝N ごとの Δt 系列の誤差（Δt を半分にしていく
    リスト。外挿を使う）。refs＝N ごとの参照の差 d_ref（参照解の時）。**読むのは最後の 2 対＝最後の 3 つの N だけ**：
    それ以外の N（漸近の前）の外挿・参照の十分性は問わない（仕様 2.2・2.3）。返す：(語, 理由, o1, o2, e_s〔最後の 3 つの N〕)。"""
    if len(ns) < 4:
        return WORD_X, "格子が 4 つ未満", None, None, None
    use = list(range(len(ns) - 3, len(ns)))
    if time_ok is None and not allow_unchecked:
        return WORD_X, "時刻の門が渡されていない（time_ok）：実際の読みは、流しの time_alignment の結果を渡す", None, None, None
    if time_ok is not None and not all(gate_ok(time_ok[i]) for i in use):
        # 時刻の門：各 Δt の列で、測る時刻が物理の時刻として一致している事（A の土台の check_time_alignment の結果：記録の
        # time_alignment == "OK"）。1 つでも OK でなければ、次数の見かけを作り得るので読まない。
        return WORD_X, "時刻の門：測る時刻が一致していない（N=%s）" % [ns[i] for i in use if not gate_ok(time_ok[i])], None, None, None
    es = []
    for i in use:
        ex = extrapolate_dt(series[i])
        if not ex["ok"]:
            return WORD_X, "N=%s：%s" % (ns[i], ex["reason"]), None, None, None
        es.append(ex["e_s"])
    return _read_last3([ns[i] for i in use], es, floor, None if refs is None else [refs[i] for i in use])


def _read_last3(ns3, es3, floor, refs3):
    if refs3 is not None:
        for N, e, d in zip(ns3, es3, refs3):
            if not ref_ok(e, d):
                return WORD_X, "N=%s：参照が十分でない" % N, None, None, None
    if any(e is None or e <= floor for e in es3):
        return WORD_X, "誤差が丸めの大きさ以下", None, None, None
    sl = slopes(ns3, es3)
    w, why = word(sl[-2], sl[-1])
    return w, why, sl[-2], sl[-1], list(es3)


def read_from_es(ns, es, floor=1e-12, refs=None, time_ok=None, *, allow_unchecked=False):
    """外挿済みの空間の誤差 e_s(N)（A の土台の `separate` の出力など）を直接読む入口。最後の 3 つの N だけを使う（read_quantity と同じ）。"""
    if len(ns) < 4:
        return WORD_X, "格子が 4 つ未満", None, None, None
    if time_ok is None and not allow_unchecked:
        return WORD_X, "時刻の門が渡されていない（time_ok）：実際の読みは、流しの time_alignment の結果を渡す", None, None, None
    if time_ok is not None and not all(gate_ok(v) for v in time_ok[-3:]):
        return WORD_X, "時刻の門：測る時刻が一致していない", None, None, None
    return _read_last3(list(ns[-3:]), list(es[-3:]), floor, None if refs is None else list(refs[-3:]))


def overall(words):
    """(M2) の線の全体の語。words＝{量の名: 語}。全て「空間 2 次以上」→ 届く、1 つでも「空間 1 次のまま」→ 届かない（その量）、
    それ以外（読めないが 1 つでも在り、1 次のままが無い）→ 読めない。"""
    ones = sorted(k for k, w in words.items() if w == WORD_1)
    if ones:
        return "(M2) の線に届かない", ones
    xs = sorted(k for k, w in words.items() if w == WORD_X)
    if xs:
        return WORD_X, xs
    if words and all(w == WORD_2 for w in words.values()):
        return "(M2) の線に届く", []
    return WORD_X, ["量が無い"]
