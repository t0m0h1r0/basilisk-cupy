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
"時間 2 次"; divergence -- every run <= 1e-12. M1s (D's auxiliary row) is NOT here (D adds it first; F).
Usage: python -m prototypes.g1.ccd_periodic <outdir> <out.json>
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


def ccd_d2_symbol(n):
    """The symbol (eigenvalues in numpy's FFT order) of D2_CCD from the library's returned matrix, via opclass.call."""
    from basilisk_cupy.discretization import ccd
    D1, D2 = OC.call(ccd.ccd_matrices, n, 1.0 / n, "periodic", "periodic")[:2]
    return np.fft.fft(D2[:, 0])                    # circulant: the FFT of the first column


def symbols_ccd(n):
    """G1's symbols (prototypes/g1/periodic.symbols) with T and the viscosity from D2_CCD."""
    S = _G1_SYMBOLS(n)
    h = 1.0 / n
    d2 = ccd_d2_symbol(n).real                     # real for the symmetric periodic CCD
    T1 = 1.0 - (h * h / 24.0) * d2
    th = 2 * np.pi * np.fft.fftfreq(n)
    X = lambda a: a[:, None] + 0 * th[None, :]     # noqa: E731
    Y = lambda a: a[None, :] + 0 * th[:, None]     # noqa: E731
    S.update({"Tx": X(T1), "Ty": Y(T1), "L": X(d2) + Y(d2)})
    return S


def run_P(n, steps, sol, form):
    """prototypes/g1/formal.run_P with the symbols of ``form`` ("CCD" or "CD")."""
    from prototypes.g1 import formal as F
    saved = P.symbols
    try:
        P.symbols = symbols_ccd if form == "CCD" else _G1_SYMBOLS   # formal.run_P calls P.symbols(n)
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
    return out


def name(form, sol, n, s):
    return "%s_%s_n%d_T%d" % (form, sol, n, s)


def tool_row():
    """F's decision 2: the gate on the run's call (ccd_matrices through call; only D2 is used): CCD."""
    with OC.trace() as tr:
        symbols_ccd(64)
    rec = OC.space_record(tr)
    return {"status": OC.gate_space(rec, "CCD")[0], "class": rec["space_operator_class"], "record": rec}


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
    os.makedirs(outdir, exist_ok=True)
    tool = tool_row()
    if tool["status"] != "OK" or tool["class"] != "CCD":
        json.dump({"tool": tool, "word": "流さない（門が CCD と判定しない）"}, open(out, "w"), ensure_ascii=False, default=str)
        print("stage=stopped", flush=True)
        return 1
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4"))) as ex:
        list(ex.map(_do, [(outdir, k) for k in sorted(runs(), key=lambda k: -k[2] ** 2 * k[3])]))
    res = read(outdir, tool)
    res["pred"] = PRED
    res["tool_record"] = tool["record"]
    json.dump(res, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
