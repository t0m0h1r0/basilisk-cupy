"""#145 F 7450636231 (pillar 1, G1 as CCD; D 7450668020 = #518 60, head 69a4e5c; F's decisions, #145 F latest): the
CCD version of G1's periodic stage -- prototypes/g1/periodic.py with ONLY its two symbols replaced:
  T (volume average -> face average, each component along its own direction): T_CCD = I - (h^2/24) D2_CCD
  the viscosity: D2_CCD along each direction
D2_CCD is the library's CCD (basilisk_cupy.discretization.ccd.ccd_matrices(n, h, periodic, periodic): the coupled
f' / f'' system, its f'' rows), called through prototypes.opclass.call (the gate probes the returned object); its symbol
is read off the returned circulant matrix. The state, the constraint D0 T q = 0, the adjoint gradient G = -(D0 T)^T,
the time form (SDIRK2, every stage coupled), the manufactured solutions M1 / M2 and the readings are G1's (#469's P,
prototypes/g1/formal.py and formal_run.py), unchanged.

Runs (the main reading = #469's P, the same dt and lines; F's decision 1):
  CCD  M1, M2: space N = 32, 64, 128, 256 at T/32768; premise N = 256 at T/16384 (M1); time N = 64 at T/16..128 (M1, M2)
  CD   (G1 as it is, prototypes/g1/periodic.symbols): M2 N = 64 and M1 N = 16 at T/32768 (E5, E6); M1 N = 16 CCD too
Tool row (F's decision 2): the gate reads the run's call of ccd_matrices as CCD; otherwise nothing is run / read.
Words (#469's): space -- the premise (a) d/3 <= 0.01 e(256) first ("確かめられない（時間の誤差）"), (b) |s3 - s2| <= 0.2 and
s3 <= 4.3 ("確かめられない（漸近の前）"), then s3 >= 3.8 -> "空間 4 次以上（周期）"; time -- both ratios in [3.3, 4.7] ->
"時間 2 次"; divergence -- every run <= 1e-12. The premise is read BEFORE any slope (D's note, #518 60.3).
M1s (D's auxiliary row, #518 60.3, head d4239b9): CCD and CD, M1, N = 16, 24, 32, 48 at T/16384, and CCD N = 48 at
T/8192 (the premise); words m1s_words (PRED_M1S: D's text and A's reading apart). The main reading's words do not
change with M1s (F).
M2s (D's auxiliary row, #518 60.4, head 4404aaf; #145 D 7452204736): only the new runs -- CCD M2 N = 256 at T/16384
(the premise) and the control CD M2 N = 32, 128, 256 at T/32768 -- with ``--m2s <main record>``; the runs already
recorded (CCD M2 N = 32 .. 256 and CD M2 N = 64 at T/32768) are read from the main record (docs/figures/
g1_ccd_periodic.json, its run_commit), not run again (D: "流し直さなくてよい"; F). Words m2s_words (PRED_M2S).
T6 (#145 F: PR-1; B 7454244860 3; D's #518 75.2, head 891d57a): the projection pair's T as an argument (T4 = the
CCD-derived I - (h^2/24) D2 of #552, T6 = D's symbol from one coupled solve's (f', f'')); the T6 rows (``--t6``): CCD
M2, N = 32, 48, 64, 96, 128 (32768 steps; 65536 at 128) and the premise N = 128 at 32768. Words t6_words (PRED_T6).
Tool rows (t6_tools): the T4 / T6 symbols against D's numbers, T6 >= 1, and the T4 path on this base reproducing
the main record's CCD M2 N = 64 error.
Usage: python -m prototypes.g1.ccd_periodic <outdir> <out.json>
       python -m prototypes.g1.ccd_periodic <outdir> <out.json> --m2s <main record.json>
       python -m prototypes.g1.ccd_periodic <outdir> <out.json> --t6 <main record.json>
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

from prototypes import opclass as OC
from prototypes.g1 import periodic as P

T32, T16 = 32768, 16384
NS = (32, 64, 128, 256)
LINE_DIV = 1e-12

# D's prediction (#518 60.2, head 69a4e5c; #145 D 7450668020): D's text and A's reading apart (F, #422)
PRED = {
    "E1": {"D": "60.2 E1：離散の発散 max|D₀T_CCD q| ≤ 1e-12（丸め）。堅い", "A": "全ての本の div_max ≤ 1e-12"},
    "E2": {"D": "60.2 E2：N = 64、Δt を半分にした差の比 2 つ（M1・M2）が両方 [3.3, 4.7]：「時間 2 次」。堅い",
           "A": "M1・M2 の時間の本（T/16〜T/128）の比 2 つが [3.3, 4.7]"},
    "E3": {"D": "60.2 E3：M1 の空間の次数 6（± 0.4）。ただし CD と同じ読み（64 → 128 の傾き、前提 1 %）では前提が成り立たず"
                "「確かめられない（時間の誤差）」になる、が見込み。読み",
           "A": "主の読みの語が「確かめられない（時間の誤差）」なら当たり（傾きは記録）"},
    "E4": {"D": "60.2 E4：M2 の空間の次数 4（64 → 128 の傾き 3.8〜4.2）。N = 128 の前提は際どい。前提が外れたら読まない。読み",
           "A": "M2 の傾き s2（64 → 128）が [3.8, 4.2]。前提（M1 の物、#469 と同じ）が外れたら確かめられない"},
    "E5": {"D": "60.2 E5：同じ N での CCD 版の誤差 ÷ CD の G1 の誤差（M2、N = 64、同じ Δt）0.1〜0.45。読み",
           "A": "M2・N = 64・T/32768 の誤差の比が [0.1, 0.45]"},
    "E6": {"D": "60.2 E6：M1 での同じ比（N = 16、同じ Δt）0.1 以下。読み", "A": "M1・N = 16・T/32768 の誤差の比 ≤ 0.1"},
}


_G1_SYMBOLS = P.symbols                           # the CD G1's own symbols (kept: run_P patches P.symbols)


# M1s (D's auxiliary row, #518 60.3, head d4239b9; #145 D 7450702616), copied: D's text and A's reading apart
M1S_NS = (16, 24, 32, 48)
M1S_STEPS = 16384
M1S_FORMULA = {16: 5.77e-7, 24: 5.07e-8, 32: 9.02e-9, 48: 7.92e-10}      # D's E_s (+ E_t), 60.3's table
PRED_M1S = {
    "M1s-1": {"D": "60.3 M1s-1：前提：N = 48 で、ステップ数 8192 と 16384 の誤差の差 ÷ 16384 の誤差。見込み 0.071、線 ≤ 0.10"
                   "（外れたら次数を読まない）",
              "A": "|e(48, 8192) − e(48, 16384)| / e(48, 16384) ≤ 0.10"},
    "M1s-2": {"D": "60.3 M1s-2：空間の次数：傾き 24 → 32、32 → 48（log(e_粗/e_細)/log(N_細/N_粗)）6.0・6.0、線 両方 6 ± 0.3",
              "A": "CCD の M1、16384 ステップの 2 つの傾きが共に [5.7, 6.3]"},
    "M1s-3": {"D": "60.3 M1s-3：誤差の大きさ（N = 16・24・32・48）5.8e-7・5.1e-8・9.0e-9・8.1e-10、線 式の 0.6〜1.6 倍",
              "A": "e(N) / 式の値（5.77e-7・5.07e-8・9.02e-9・7.92e-10）が 4 つとも [0.6, 1.6]"},
    "M1s-4": {"D": "60.3 M1s-4：同じ本での CD の G1 の傾き 4.0・4.0（N = 16 の誤差 6.2e-5）、線 4 ± 0.3。対照",
              "A": "CD の M1、16384 ステップの 2 つの傾き（24 → 32、32 → 48）が共に [3.7, 4.3]"},
    "退化": {"D": "60.3：誤差が 1e-11 より小さい本は読まない", "A": "M1s の本の誤差のどれかが 1e-11 未満なら、その形の傾きを読まない"},
}


# M2s (D's auxiliary row, #518 60.4, head 4404aaf; #145 D 7452204736), copied: D's text and A's reading apart
M2S_NS = (32, 64, 128, 256)
M2S_FORMULA = {"CCD": {32: 6.47e-6, 64: 4.09e-7, 128: 2.57e-8, 256: 1.60e-9},
               "CD": {32: 5.0e-5, 64: 3.1e-6, 128: 1.9e-7, 256: 1.2e-8}}
PRED_M2S = {
    "M2s-1": {"D": "60.4 M2s-1：前提：N = 256 で、ステップ数 16384 と 32768 の誤差の差 ÷ 32768 の誤差。見込み 0.002、"
                   "線 ≤ 0.03（外れたら次数を読まない）",
              "A": "|e(256, 16384) − e(256, 32768)| / e(256, 32768) ≤ 0.03（CCD・M2）"},
    "M2s-2": {"D": "60.4 M2s-2：空間の次数：傾き 64 → 128、128 → 256。見込み 4.00・4.00、線 両方 4 ± 0.2（記録：3.986・3.996）",
              "A": "CCD の M2、32768 ステップの 2 つの傾き（log₂ の比）が共に [3.8, 4.2]"},
    "M2s-3": {"D": "60.4 M2s-3：誤差の大きさ（N = 32・64・128・256）6.47e-6・4.09e-7・2.57e-8・1.60e-9、線 式の 0.9〜1.1 倍",
              "A": "e(N) / 式の値が 4 つとも [0.9, 1.1]"},
    "M2s-4": {"D": "60.4 M2s-4：対照：CD の G1 の傾きと大きさ 4.0・4.0。5.0e-5・3.1e-6・1.9e-7・1.2e-8、線 4 ± 0.2、式の 0.9〜1.1 倍",
              "A": "CD の M2、32768 ステップの 2 つの傾き（64 → 128、128 → 256）が共に [3.8, 4.2]、e(N) / 式が 4 つとも [0.9, 1.1]"},
    "M2s-5": {"D": "60.4 M2s-5：CCD ÷ CD（同じ N・Δt）0.13、線 0.10〜0.16",
              "A": "N = 32・64・128・256 の 4 つとも、e_CCD / e_CD が [0.10, 0.16]"},
    "退化": {"D": "60.4：誤差が 1e-11 より小さい本は読まない", "A": "その形の本の誤差のどれかが 1e-11 未満なら、その形の語を読まない"},
    "注意": {"D": "60.4：M2s-2・3 と M2s-5 の N = 64 は、値が記録に既に在る（後付けの照合）。先に固定した見込みとして新しく読むのは、"
                  "M2s-1 と、M2s-4 の N = 32・128・256",
             "A": "語には、後付けの照合か新しく読む物かを並べて書く（m2s_words の new）"},
}


# T6 (D's #518 75.2, head 891d57a; T6-3 / T6-1 revised by D #566 7454489630, head 056d0f5; the numbers and the reading
# by D #566 7455253454 (#518 e24d964) and F's decision on #566: plan 1 -- read N <= 96, N = 128 a record row without a
# word), copied: D's text and A's reading apart
T6_NS = (32, 48, 64, 96)
T6_STEPS = {32: 32768, 48: 32768, 64: 32768, 96: 32768}
T6_PREMISE = (96, 16384)
T6_REF = ((128, 32768), (128, 65536))         # run and recorded (e - D's value, per step), no word (plan 1)
T6_FORMULA = 8.09e-3                          # D (056d0f5): E_s = 8.09e-3 theta^6 (signed; v is the largest): recorded
T6_D_ERR = {32: 4.557271e-7, 48: 4.039819e-8, 64: 7.221436e-9, 96: 6.444176e-10}   # D's closed form with the time
#                     step (7455253454 sec. 1; design/checks/482_111b_t6_modal.py, #518 e24d964), 32768 steps: read
T6_D_REF = {(128, 32768): 1.222573e-10, (128, 65536): 1.150173e-10, (96, 16384): 6.733538e-10}   # same: recorded
T6_CLASS = "CCD から導いた作用素"                # the gate's class of the T6 runs' D0 T (#567, opclass TABLE)
T6_BAND = (0.9, 1.1)                          # A's reading: e(N) / D's value (the M2s-3 type)
PRED_T6 = {
    "T6-0": {"D": "75.2：T₆ の相対の誤差 ÷ θ⁶ = +8.9e-5〜+9.2e-5（θ = 0.05〜0.39 で一定）：6 次。T₆ の記号は全ての波数で 1 以上（正）。"
                  "T₄ の相対の誤差 ÷ θ⁴ = −1.2152e-3",
             "A": "道具の行：同じ θ で T₆ の比が [8.9e-5, 9.2e-5]、全ての格子で T₆ ≥ 1、T₄ の比が −1.2152e-3 ± 1e-6"},
    "T6-1": {"D": "75.2：時間の誤差の上限は Δt ≤ √(E_s/0.415)（N = 64 で 1.4e-4：ステップ数 3600 以上）。"
                  "#566 7455253454（案 1。前の 7454489630 の 0.063〜0.066 は丸めを入れない N = 128 の値で、これに置き換える）："
                  "|e(96, 16384) − e(96, 32768)| ÷ e(96, 32768) ≤ 0.1。見込み 0.045（丸めの帯 1.3e-16 × ステップ数 で 0.035〜0.055）。"
                  "足す本は (96, 16384) の 1 本",
             "A": "全ての本がこの上限を満たすステップ数。前提：|e(96, 16384) − e(96, 32768)| ÷ e(96, 32768) ≤ 0.1"
                  "（外れたら次数を読まない）"},
    "T6-2": {"D": "75.2：T₆ + CCD の D₂ で、M2 の空間の誤差は 6 次。傾き 6（線 6 ± 0.3）。"
                  "#566 7455253454（案 1）：傾き 48 → 64 と 64 → 96（どちらも 32768 ステップ）が [5.7, 6.3]。見込み 5.985・5.960",
             "A": "M2、32768 ステップ、N = 48 → 64 → 96 の 2 つの傾き（log の比）が共に [5.7, 6.3]"},
    "T6-3": {"D": "#566 7454489630（75.2 節 head 056d0f5、「9e-3（0.8〜1.0e-2）」を取り下げ）：E_s = 8.09e-3 θ⁶（符号つき。最大は v）。"
                  "倍率つきの E_s/θ⁶：N = 32・48・64・96・128 で 7.94e-3・8.02e-3・8.05e-3・8.07e-3・8.08e-3。"
                  "u の成分が最大になる・e(N)/θ⁶ が N で 5 % を超えて動く、なら D の式が外れ。"
                  "後付けの範囲：符号つきの 8.09e-3 と格子の点の倍率は C の数（7454424777）を見た後に出した",
             "A": "N = 32・48・64・96 の全てで e(N) ÷ D の値（T6-3 の数）が [0.9, 1.1]。e(N)/θ⁶ と、その N による動き（最大 ÷ 最小 − 1）は記録"},
    "T6-3 の数": {"D": "#566 7454489630（足し）：写す数は台本（design/checks/482_111b_t6_modal.py、#518 head f731c75）の誤差 "
                       "4.5572e-7・4.0389e-8・7.2118e-9・6.3477e-10・1.1260e-10（N = 32・48・64・96・128）。式の 8.09e-3 θ⁶ ではなく、この数を。"
                       "台本はモードごとの半離散の、時間について厳密な解（時間の刻みは無い）",
                  "A": "（7455253454 の数に置き換えた：下の行）"},
    "T6-3 の数（案 1）": {"D": "#566 7455253454 1 節：時間の刻みつきの閉じた式の誤差（丸めは入らない）。(32, 32768) 4.557271e-7、"
                              "(48, 32768) 4.039819e-8、(64, 32768) 7.221436e-9、(96, 32768) 6.444176e-10、(96, 16384) 6.733538e-10、"
                              "(128, 32768) 1.222573e-10、(128, 65536) 1.150173e-10。T6-3：N = 32・48・64・96 の e ÷ この値が [0.9, 1.1]。"
                              "見込み 1.00（丸めの帯で ±0.7 %）",
                        "A": "T6_D_ERR（N ≤ 96、32768）と T6_D_REF（そのほか）に写した。T6-3 は T6_D_ERR で読む"},
    "N = 128": {"D": "#566 7455253454（案 1）：N = 128 の 2 本（32768・65536）は流して記録するが、語は付けない。"
                     "e − 閉じた式 を、T₆ の本の丸めの積もりの測りとして残す",
                "A": "(128, 32768)・(128, 65536) を流し、e・e − T6_D_REF・それ ÷ ステップ数 を記録。語は無い。読まない理由（流す前）："
                     "7455253454 3 節で、N = 128 の前提・96 → 128 の傾き・比は、丸めの積もりの符号だけで当たり外れが変わりうる"
                     "（余白 0.02〜2.6 %）。測りたい物（空間 6 次・時間の誤差が小さい事）は N = 32〜96 で読む（F の決め、E 7455263941）"},
    "退化": {"D": "（M2s と同じ型）誤差が 1e-11 より小さい本は読まない", "A": "どれかの本の誤差が 1e-11 未満なら、T6-2・T6-3 を読まない"},
}


def runs_t6():
    return ([("CCD", "M2", n, T6_STEPS[n]) for n in T6_NS] + [("CCD", "M2", T6_PREMISE[0], T6_PREMISE[1])]
            + [("CCD", "M2", n, s) for n, s in T6_REF])


def t6_words(r, invalid=()):
    """r: {(n, steps): error} of the T6 M2 runs; invalid: the keys whose div_max is over the line (not in r)."""
    w = {}
    n0, s0 = T6_PREMISE

    def gone(keys):                          # E 7455176955 minor 3: an invalid run is not "missing"
        return "確かめられない（本が無効）" if any(k in invalid for k in keys) else "確かめられない（本が欠けている）"
    e, eh = r.get((n0, T6_STEPS[n0])), r.get((n0, s0))
    pr = abs(eh - e) / e if (e and eh) else None
    w["T6-1"] = {"value": pr, "word": gone([(n0, T6_STEPS[n0]), (n0, s0)]) if pr is None else
                 ("当たり" if pr <= 0.1 else "外れ")}
    es = [r.get((n, T6_STEPS[n])) for n in T6_NS]
    if any(x is None for x in es):
        w["T6-2"] = w["T6-3"] = {"word": gone([(n, T6_STEPS[n]) for n in T6_NS])}
        return w
    if min(es) < 1e-11:
        w["T6-2"] = w["T6-3"] = {"word": "確かめられない（退化）", "errors": es}
        return w
    sl = [math.log(es[i] / es[i + 1]) / math.log(T6_NS[i + 1] / T6_NS[i]) for i in (len(T6_NS) - 3, len(T6_NS) - 2)]
    co = [x / (2 * math.pi / n) ** 6 for x, n in zip(es, T6_NS)]
    rt = [x / T6_D_ERR[n] for x, n in zip(es, T6_NS)]
    w["T6-3"] = {"word": "当たり" if all(T6_BAND[0] <= q <= T6_BAND[1] for q in rt) else "外れ", "errors": es,
                 "over_D": rt, "coef": co, "spread": max(co) / min(co) - 1.0}
    if w["T6-1"]["word"] != "当たり":
        w["T6-2"] = {"word": "確かめられない（前提）", "slopes": sl}
    else:
        w["T6-2"] = {"word": "当たり" if all(abs(x - 6) <= 0.3 for x in sl) else "外れ", "slopes": sl}
    return w


def t6_ref_rows(r):
    """N = 128 (plan 1): no word -- e, e - D's closed form, and that per step (the T6 runs' roundoff measure)."""
    out = {}
    for n, s in T6_REF:
        e = r.get((n, s))
        out["%d_%d" % (n, s)] = None if e is None else {"error": e, "minus_D": e - T6_D_REF[(n, s)],
                                                       "per_step": (e - T6_D_REF[(n, s)]) / s}
    return out


def symbols_ok(r6min, r6max, r4, pos):
    """T6-0: D's numbers -- T6's relative error / theta^6 in [8.9e-5, 9.2e-5], T4's / theta^4 = -1.2152e-3 +- 1e-6,
    T6 >= 1."""
    return bool(8.9e-5 <= r6min and r6max <= 9.2e-5 and abs(r4 + 1.2152e-3) <= 1e-6 and pos)


def t6_tools(main_record=None, n_sym=128):
    """T6-0 (D's symbol numbers), T6 >= 1 on every grid run, and the T4 path reproducing the main record (N = 64)."""
    th = 2 * np.pi * np.fft.fftfreq(n_sym)
    ex = np.where(th != 0, (th / 2) / np.sin(np.where(th != 0, th, 1.0) / 2), 1.0)
    T4, T6 = t_symbol(n_sym, "T4"), t_symbol(n_sym, "T6")
    ks = [k for k in range(1, n_sym // 2) if 0.05 - 1e-9 <= th[k] <= 0.39 + 1e-9]
    r6 = [float((T6[k] - ex[k]) / ex[k] / th[k] ** 6) for k in ks]
    r4 = float((T4[ks[0]] - ex[ks[0]]) / ex[ks[0]] / th[ks[0]] ** 4)
    pos = all(float(t_symbol(n, "T6").min()) >= 1.0 - 1e-14 for n in T6_NS + (128,))
    a, b = symbols_t6(64), symbols_ccd(64, "T6")             # the run's path (direct) = the probed path (call)
    same = sorted(a) == sorted(b) and all(np.array_equal(a[k], b[k]) for k in a)
    out = {"T6_ratio": [min(r6), max(r6)], "T4_ratio": r4, "T6_ge_1": pos, "paths_equal": bool(same),
           "ok_symbols": symbols_ok(min(r6), max(r6), r4, pos) and bool(same)}
    if main_record is not None:
        e = run_P(64, T32, "M2", "CCD", "T4")["error"]
        want = main_record["space_M2"]["errors"][1]
        out["base_T4_n64"] = {"error": e, "record": want, "rel": abs(e - want) / want}
        out["ok_base"] = bool(abs(e - want) <= 1e-12 * want)
    return out


def m2s_words(r):
    """r: {(form, n, steps): error} (M2). The words of M2s-1..5 (A's reading of D's 60.4)."""
    w = {}
    e, eh = r.get(("CCD", 256, T32)), r.get(("CCD", 256, T16))
    prem = abs(eh - e) / e if (e and eh) else None
    w["M2s-1"] = {"value": prem, "new": True,
                  "word": "確かめられない（本が欠けている）" if prem is None else ("当たり" if prem <= 0.03 else "外れ")}

    def get(form):
        xs = [r.get((form, n, T32)) for n in M2S_NS]
        if any(x is None for x in xs):
            return None, xs
        return [math.log2(xs[i] / xs[i + 1]) for i in (1, 2)], xs     # the pairs 64 -> 128, 128 -> 256

    def size(form, es):
        q = [x / M2S_FORMULA[form][n] for x, n in zip(es, M2S_NS)]
        return q, all(0.9 <= x <= 1.1 for x in q)
    sc, ec = get("CCD")
    sd, ed = get("CD")
    if sc is None:
        w["M2s-2"] = w["M2s-3"] = {"word": "確かめられない（本が欠けている）"}
    elif min(ec) < 1e-11:
        w["M2s-2"] = w["M2s-3"] = {"word": "確かめられない（退化）", "errors": ec}
    else:
        q, ok = size("CCD", ec)
        w["M2s-3"] = {"word": "当たり" if ok else "外れ", "errors": ec, "over_formula": q, "new": False}
        if w["M2s-1"]["word"] != "当たり":
            w["M2s-2"] = {"word": "確かめられない（前提）", "slopes": sc, "new": False}
        else:
            w["M2s-2"] = {"word": "当たり" if all(abs(x - 4) <= 0.2 for x in sc) else "外れ", "slopes": sc, "new": False}
    if sd is None:
        w["M2s-4"] = {"word": "確かめられない（本が欠けている）"}
    elif min(ed) < 1e-11:
        w["M2s-4"] = {"word": "確かめられない（退化）", "errors": ed}
    else:
        q, ok = size("CD", ed)
        w["M2s-4"] = {"word": "当たり" if (ok and all(abs(x - 4) <= 0.2 for x in sd)) else "外れ", "slopes": sd,
                      "errors": ed, "over_formula": q, "new": "N = 32・128・256"}
    if sc is None or sd is None or min(ec + ed) < 1e-11:
        w["M2s-5"] = {"word": "確かめられない（本が欠けている・退化）"}
    else:
        rt = [a / b for a, b in zip(ec, ed)]
        w["M2s-5"] = {"word": "当たり" if all(0.10 <= x <= 0.16 for x in rt) else "外れ", "ratios": rt,
                      "new": "N = 32・128・256"}
    return w


def runs_m2s():
    return [("CCD", "M2", 256, T16)] + [("CD", "M2", n, T32) for n in (32, 128, 256)]


def read_m2s(outdir, main_record, tool):
    """The M2s words: the new runs from ``outdir``, the recorded ones from the main record (its run_commit)."""
    res = {"tool": {x: tool[x] for x in ("status", "class")}, "main_record_run_commit": main_record.get("run_commit")}
    if tool["status"] != "OK" or tool["class"] != "CCD":
        res["word"] = "読まない（門が CCD と判定しない）"
        return res
    r = {("CCD", n, T32): e for n, e in zip(NS, main_record["space_M2"]["errors"])}
    r[("CD", 64, T32)] = main_record["compare"]["M2_n64"]["cd"]
    rec_invalid = [k for k, v in main_record["div_max"].items() if "_M2_" in k and v > LINE_DIV]
    new, invalid, missing = {}, {}, []
    for k in runs_m2s():
        p = os.path.join(outdir, name(*k)) + ".json"
        if not os.path.exists(p):
            missing.append(name(*k))
            continue
        j = json.load(open(p))
        new[name(*k)] = {"error": j["error"], "div_max": j["div_max"]}
        if j["div_max"] > LINE_DIV:
            invalid[name(*k)] = j["div_max"]
            continue
        r[(k[0], k[2], k[3])] = j["error"]
    res.update({"new_runs": new, "invalid": invalid, "missing": missing, "record_invalid": rec_invalid})
    if rec_invalid:
        res["word"] = "読まない（記録の本が無効）"
        return res
    res["M2s"] = m2s_words(r)
    return res


def m1s_words(r):
    """r: {(form, n, steps): error}. The words of M1s-1..4 (A's reading of D's 60.3)."""
    w = {}
    e48, e48h = r.get(("CCD", 48, M1S_STEPS)), r.get(("CCD", 48, M1S_STEPS // 2))
    prem = abs(e48h - e48) / e48 if (e48 and e48h) else None
    w["M1s-1"] = {"value": prem, "word": "確かめられない（本が欠けている）" if prem is None else
                  ("当たり" if prem <= 0.10 else "外れ")}

    def slopes(form):
        e = [r.get((form, n, M1S_STEPS)) for n in M1S_NS]
        if any(x is None for x in e):
            return None, e
        return [math.log(e[i] / e[i + 1]) / math.log(M1S_NS[i + 1] / M1S_NS[i]) for i in (1, 2)], e
    sc, ec = slopes("CCD")
    sd, ed = slopes("CD")
    if sc is None:
        w["M1s-2"] = w["M1s-3"] = {"word": "確かめられない（本が欠けている）"}
    elif any(x < 1e-11 for x in ec):
        w["M1s-2"] = w["M1s-3"] = {"word": "確かめられない（退化）", "errors": ec}
    elif w["M1s-1"]["word"] != "当たり":
        w["M1s-2"] = {"word": "確かめられない（前提）", "slopes": sc}
        w["M1s-3"] = {"word": "当たり" if all(0.6 <= e / M1S_FORMULA[n] <= 1.6 for e, n in zip(ec, M1S_NS)) else "外れ",
                      "errors": ec}
    else:
        w["M1s-2"] = {"word": "当たり" if all(abs(x - 6) <= 0.3 for x in sc) else "外れ", "slopes": sc}
        w["M1s-3"] = {"word": "当たり" if all(0.6 <= e / M1S_FORMULA[n] <= 1.6 for e, n in zip(ec, M1S_NS)) else "外れ",
                      "errors": ec, "over_formula": [e / M1S_FORMULA[n] for e, n in zip(ec, M1S_NS)]}
    if sd is None:
        w["M1s-4"] = {"word": "確かめられない（本が欠けている）"}
    elif any(x < 1e-11 for x in ed):
        w["M1s-4"] = {"word": "確かめられない（退化）", "errors": ed}
    else:
        w["M1s-4"] = {"word": "当たり" if all(abs(x - 4) <= 0.3 for x in sd) else "外れ", "slopes": sd, "errors": ed}
    return w


def ccd_d2_symbol(n):
    """The symbol (eigenvalues in numpy's FFT order) of D2_CCD from the library's returned matrix, via opclass.call."""
    return ccd_symbols(n)[1]


def ccd_symbols(n, via_call=True):
    """(d1, d2): the symbols of the library's periodic CCD D1, D2 (one coupled solve). via_call: through opclass.call
    (the gate probes ccd_matrices: class CCD); False only inside symbols_t6, whose own call the gate probes instead
    (one operator per record: a nested probed call would make the record 混成)."""
    from basilisk_cupy.discretization import ccd
    f = OC.call if via_call else (lambda g, *a: g(*a))
    D1, D2 = f(ccd.ccd_matrices, n, 1.0 / n, "periodic", "periodic")[:2]
    return np.fft.fft(D1[:, 0]), np.fft.fft(D2[:, 0])     # circulant: the FFT of the first column


def t_symbol(n, tmode="T4", via_call=True):
    """The projection pair's T (volume average -> point value), from the CCD symbols of n points (h = 1/n):
      T4 = 1 - (h^2/24) d2                                (CCD-derived, 4th order; #552)
      T6 = 15/8 - (7/16) kappa1 cot(theta/2) - kappa2/32  (D's #518 75.2: the library's FCCD 6th-order face gradient
           applied to the primitive; kappa1 = h Im d1 (~ theta), kappa2 = -h^2 d2 (~ theta^2); one coupled solve's
           (f', f'') pair; theta = 0: 1)."""
    h = 1.0 / n
    d1, d2 = ccd_symbols(n, via_call)
    if tmode == "T4":
        return 1.0 - (h * h / 24.0) * d2.real
    th = 2 * np.pi * np.fft.fftfreq(n)
    k1 = h * d1.imag
    k2 = -(h * h) * d2.real
    with np.errstate(divide="ignore", invalid="ignore"):
        cot = np.where(th != 0, np.cos(th / 2) / np.sin(th / 2), 0.0)
    T = 15.0 / 8.0 - (7.0 / 16.0) * k1 * cot - k2 / 32.0
    return np.where(th != 0, T, 1.0)


def symbols_ccd(n, tmode="T4", via_call=True):
    """G1's symbols (prototypes/g1/periodic.symbols) with T (``tmode``: T4 or T6) and the viscosity from D2_CCD."""
    S = _G1_SYMBOLS(n)
    d2 = ccd_symbols(n, via_call)[1].real          # real for the symmetric periodic CCD
    T1 = t_symbol(n, tmode, via_call)
    th = 2 * np.pi * np.fft.fftfreq(n)
    X = lambda a: a[:, None] + 0 * th[None, :]     # noqa: E731
    Y = lambda a: a[None, :] + 0 * th[:, None]     # noqa: E731
    S.update({"Tx": X(T1), "Ty": Y(T1), "L": X(d2) + Y(d2)})
    return S


def symbols_t6(n):
    """G1's symbols with T6 (the T6 runs' P.symbols, called through opclass.call): the gate's table reads its D0 T
    (prototypes.opclass._g1_adapter) as "CCD から導いた作用素" (staggered-T6). The library's ccd_matrices inside is called
    directly; the T4 record's gate (tool_row) reads that call as CCD, and t6_tools checks the two paths agree."""
    return symbols_ccd(n, "T6", via_call=False)


def run_P(n, steps, sol, form, tmode="T4"):
    """prototypes/g1/formal.run_P with the symbols of ``form`` ("CCD" or "CD"); ``tmode``: the CCD form's T."""
    from prototypes.g1 import formal as F
    saved = P.symbols
    try:
        if form != "CCD":
            P.symbols = _G1_SYMBOLS
        elif tmode == "T6":
            P.symbols = lambda m: OC.call(_t6_entry(), m)                # formal.run_P: P.symbols(n)
        else:
            P.symbols = lambda m: symbols_ccd(m, tmode)
        r = F.run_P(n, steps, sol)
    finally:
        P.symbols = saved
    return r


def runs():
    out = []
    for sol in ("M1", "M2"):
        out += [("CCD", sol, n, T32) for n in NS]
        out += [("CCD", sol, 64, s) for s in (16, 32, 64, 128)]
    out += [("CCD", "M1", 256, T16), ("CCD", "M1", 16, T32), ("CD", "M2", 64, T32), ("CD", "M1", 16, T32)]
    out += [(f, "M1", n, M1S_STEPS) for f in ("CCD", "CD") for n in M1S_NS]          # M1s (D 60.3)
    out += [("CCD", "M1", 48, M1S_STEPS // 2)]                                          # M1s-1's premise
    return out


def name(form, sol, n, s):
    return "%s_%s_n%d_T%d" % (form, sol, n, s)


def tool_row():
    """F's decision 2: the gate on the run's call (ccd_matrices through call; only D2 is used): CCD."""
    with OC.trace() as tr:
        symbols_ccd(64)
    rec = OC.space_record(tr)
    return {"status": OC.gate_space(rec, "CCD")[0], "class": rec["space_operator_class"], "record": rec}


def _t6_entry():
    """symbols_t6 from the imported module: under ``python -m`` this file runs as __main__, whose symbols_t6 would be
    recorded as __main__:symbols_t6 (not in the gate's table; the first launch stopped on it, #566)."""
    import importlib
    return importlib.import_module("prototypes.g1.ccd_periodic").symbols_t6


def tool_row_t6(n=64):
    """The T6 runs' gate: their symbols_t6 call through opclass.call, read as "CCD から導いた作用素"."""
    with OC.trace() as tr:
        OC.call(_t6_entry(), n)
    rec = OC.space_record(tr)
    return {"status": OC.gate_space(rec, T6_CLASS)[0], "class": rec["space_operator_class"], "record": rec}


def _do(a):
    outdir, (form, sol, n, s) = a
    p = os.path.join(outdir, name(form, sol, n, s))
    t0 = time.time()
    r = run_P(n, s, sol, form)
    np.savez(p + ".tmp.npz", u=r["field"][0], v=r["field"][1])
    os.replace(p + ".tmp.npz", p + ".npz")
    with open(p + ".json.tmp", "w") as fh:
        json.dump({k: v for k, v in r.items() if k != "field"}, fh)
    os.replace(p + ".json.tmp", p + ".json")
    print("run=%s %.0fs" % (name(form, sol, n, s), time.time() - t0), flush=True)
    return p


def _do_t6(a):
    outdir, (form, sol, n, s) = a
    p = os.path.join(outdir, name(form, sol, n, s).replace("CCD", "CCDT6"))
    t0 = time.time()
    r = run_P(n, s, sol, form, "T6")
    with open(p + ".json.tmp", "w") as fh:
        json.dump({k: v for k, v in r.items() if k != "field"}, fh)
    os.replace(p + ".json.tmp", p + ".json")
    print("run=%s %.0fs" % (os.path.basename(p), time.time() - t0), flush=True)
    return p


def read(outdir, tool):
    R = {}
    for k in runs():
        p = os.path.join(outdir, name(*k))
        if os.path.exists(p + ".json"):
            R[k] = json.load(open(p + ".json"))
            z = np.load(p + ".npz")
            R[k]["field"] = (z["u"], z["v"])
    res = {"missing": [name(*k) for k in runs() if k not in R], "tool": {x: tool[x] for x in ("status", "class")}}
    if tool["status"] != "OK" or tool["class"] != "CCD":
        res["word"] = "読まない（門が CCD と判定しない）"
        return res
    invalid = {name(*k): r["div_max"] for k, r in R.items() if r["div_max"] > LINE_DIV}
    res["invalid"] = invalid
    dif = lambda a, b: float(max(np.abs(a[q] - b[q]).max() for q in (0, 1)))   # noqa: E731
    a_, b_ = R.get(("CCD", "M1", 256, T32)), R.get(("CCD", "M1", 256, T16))
    prem = None
    if a_ and b_:
        d = dif(a_["field"], b_["field"])
        prem = {"d": d, "d_over_3": d / 3, "e256": a_["error"], "ok": bool(d / 3 <= 0.01 * a_["error"])}
    res["premise_a"] = prem
    for sol in ("M1", "M2"):
        ks = [("CCD", sol, n, T32) for n in NS]
        if any(k not in R for k in ks) or prem is None:
            res["space_" + sol] = {"word": "確かめられない（本が欠けている）"}
            continue
        e = [R[k]["error"] for k in ks]
        s = [math.log2(e[i] / e[i + 1]) for i in range(3)]
        pb = abs(s[2] - s[1]) <= 0.2 and s[2] <= 4.3
        bad = [name(*k) for k in ks if name(*k) in invalid]
        w = space_word(s, prem["ok"], bad)
        res["space_" + sol] = {"errors": e, "slopes": s, "premise_b": bool(pb), "word": w}
    for sol in ("M1", "M2"):
        tk = [("CCD", sol, 64, x) for x in (16, 32, 64, 128)]
        if all(k in R for k in tk):
            d = [dif(R[tk[i]]["field"], R[tk[i + 1]]["field"]) for i in range(3)]
            rt = [d[0] / d[1], d[1] / d[2]]
            bad = any(name(*k) in invalid for k in tk)
            res["time_" + sol] = {"differences": d, "ratios": rt, "word": time_word(rt, bad)}
    cmp_ = {}
    for sol, n in (("M2", 64), ("M1", 16)):
        a, b = R.get(("CCD", sol, n, T32)), R.get(("CD", sol, n, T32))
        if a and b:
            cmp_["%s_n%d" % (sol, n)] = {"ccd": a["error"], "cd": b["error"], "ratio": a["error"] / b["error"]}
    res["compare"] = cmp_
    res["div_max"] = {name(*k): r["div_max"] for k, r in R.items()}
    res["div_word"] = "離散の発散は丸めの程度" if not invalid and not res["missing"] else "無効の本がある・欠け"
    res["hits"] = hits(res)
    m1s = {(k[0], k[2], k[3]): r["error"] for k, r in R.items() if k[1] == "M1" and k[3] in (M1S_STEPS, M1S_STEPS // 2)
           and k[2] in M1S_NS}
    res["M1s"] = m1s_words(m1s)
    res["M1s_invalid"] = [name(f, "M1", n, s) for (f, n, s) in m1s if name(f, "M1", n, s) in invalid]
    return res


def space_word(s, premise_ok, bad):
    """#469's space word (the premise first, then (b) |s3 - s2| <= 0.2 and s3 <= 4.3, then s3 >= 3.8). The same lines as
    before this function (E 7451219517: a function so its edges are tested; the run's words are unchanged)."""
    if bad:
        return "確かめられない（本が無効：%s）" % ", ".join(bad)
    if not premise_ok:
        return "確かめられない（時間の誤差）"
    if not (abs(s[2] - s[1]) <= 0.2 and s[2] <= 4.3):
        return "確かめられない（漸近の前）" + ("：打ち消しの可能性" if s[2] > 4.3 else "")
    return "空間 4 次以上（周期）" if s[2] >= 3.8 else "空間 4 次ではない"


def time_word(rt, bad):
    """#469's time word: both ratios in [3.3, 4.7]."""
    if bad:
        return "確かめられない（本が無効）"
    return "時間 2 次" if all(3.3 <= x <= 4.7 for x in rt) else "時間 2 次ではない"


def hits(res):
    """D's E1-E6 (A's reading of each, PRED[*]["A"])."""
    h = {}
    h["E1"] = "当たり" if res.get("div_word") == "離散の発散は丸めの程度" else "外れ"
    tw = [res.get("time_" + s, {}).get("word") for s in ("M1", "M2")]
    h["E2"] = "当たり" if all(w == "時間 2 次" for w in tw) else ("外れ" if all(tw) else "確かめられない")
    w3 = res.get("space_M1", {}).get("word")
    h["E3"] = "当たり" if w3 == "確かめられない（時間の誤差）" else "外れ"
    m2 = res.get("space_M2", {})
    if not res.get("premise_a") or not res["premise_a"]["ok"] or "slopes" not in m2:
        h["E4"] = "確かめられない（前提）"
    else:
        h["E4"] = "当たり" if 3.8 <= m2["slopes"][1] <= 4.2 else "外れ"
    c = res.get("compare", {})
    h["E5"] = ("当たり" if 0.1 <= c["M2_n64"]["ratio"] <= 0.45 else "外れ") if "M2_n64" in c else "確かめられない"
    h["E6"] = ("当たり" if c["M1_n16"]["ratio"] <= 0.1 else "外れ") if "M1_n16" in c else "確かめられない"
    return h


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    argv = sys.argv[1:] if argv is None else argv
    outdir, out = argv[0], argv[1]
    m2s = argv[2:3] == ["--m2s"]
    main_record = json.load(open(argv[3])) if m2s else None
    os.makedirs(outdir, exist_ok=True)
    tool = tool_row()
    if tool["status"] != "OK" or tool["class"] != "CCD":
        json.dump({"tool": tool, "word": "流さない（門が CCD と判定しない）"}, open(out, "w"), ensure_ascii=False, default=str)
        print("stage=stopped", flush=True)
        return 1
    t6 = argv[2:3] == ["--t6"]
    if t6:
        main_record = json.load(open(argv[3]))
        tt = t6_tools(main_record)
        g6 = tool_row_t6()
        print("TOOLS T6 symbols=%s base_T4=%s gate=%s %s" % (tt["ok_symbols"], tt["ok_base"], g6["status"],
                                                           tt["T6_ratio"]), flush=True)
        if not (tt["ok_symbols"] and tt["ok_base"] and g6["status"] == "OK" and g6["class"] == T6_CLASS):
            json.dump({"tool": tool, "tool_t6": g6, "t6_tools": tt, "word": "読まない（道具の行）"}, open(out, "w"),
                      ensure_ascii=False, default=float, indent=1)
            print("stage=stopped (tools)", flush=True)
            return 1
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
            list(ex.map(_do_t6, [(outdir, k) for k in sorted(runs_t6(), key=lambda k: -k[2] ** 2 * k[3])]))
        r, bad = {}, set()
        for k in runs_t6():
            p = os.path.join(outdir, name(*k).replace("CCD", "CCDT6")) + ".json"
            if os.path.exists(p):
                j = json.load(open(p))
                if j["div_max"] <= LINE_DIV:
                    r[(k[2], k[3])] = j["error"]
                else:
                    bad.add((k[2], k[3]))
        res = {"tool": {x: tool[x] for x in ("status", "class")}, "tool_t6": {x: g6[x] for x in ("status", "class")},
               "tool_t6_record": g6["record"], "t6_tools": tt, "T6": t6_words(r, bad), "N128": t6_ref_rows(r), "invalid": ["%d_%d" % k for k in sorted(bad)], "pred_T6": PRED_T6,
               "errors": {"%d_%d" % k: v for k, v in r.items()}, "tool_record": tool["record"],
               "main_record_run_commit": main_record.get("run_commit")}
        json.dump(res, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print("T6 " + " ".join("%s=%s" % (k, v["word"]) for k, v in res["T6"].items()), flush=True)
        print("stage=done", flush=True)
        return 0
    todo = runs_m2s() if m2s else runs()
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
        list(ex.map(_do, [(outdir, k) for k in sorted(todo, key=lambda k: -k[2] ** 2 * k[3])]))
    if m2s:
        res = read_m2s(outdir, main_record, tool)
        res["pred_M2s"] = PRED_M2S
        res["tool_record"] = tool["record"]
        json.dump(res, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print("M2S " + " ".join("%s=%s" % (k, v["word"]) for k, v in res.get("M2s", {}).items()), flush=True)
        print("stage=done", flush=True)
        return 0
    res = read(outdir, tool)
    res["pred"] = PRED
    res["pred_M1s"] = PRED_M1S
    res["tool_record"] = tool["record"]
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
