"""#145 G1: the minimal wall experiment's runs, tool rows and readings (prototypes/g1/wall_t6.py; D #518 78.5 / 77.6 and
D #145 7457199828; F's decisions on #145: slip walls, D's coefficient table, K3's line [3.6, 5.3], the narrow form a
record row). Copied BEFORE the run: D's text and A's reading apart (PRED); A's lines name their constants (#422
7457086203: a test checks the numbers in A's text against the constants).

Runs (#469's W group, T = 0.5, SDIRK2): C10 (main) and L (control) M1 / M2 space N = 32, 64, 128, 256 at T/16384;
C10 M1 premise N = 256 at T/8192; C10 and L M1 time N = 64 at T/16, 32, 64, 128; C5 (record) M2 space at T/16384.
Usage: OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 WORKERS=2 python -m prototypes.g1.wall_t6_run <outdir> <out.json> [--tools]
(the GPU for the steps as #469; the per-mode stage inverses on the CPU: N = 256 about 10 s with 4 threads)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

T16 = 16384
NS = (32, 64, 128, 256)
TIME_STEPS = (16, 32, 64, 128)
LINE_W = {32: 1e-12, 64: 1e-12, 128: 3e-12, 256: 6e-12}       # #469's divergence lines
K3_BAND = (3.6, 5.3)                                           # D 7457199828 (F): the main form's last two slopes
K3_CONTROL = (1.7, 2.3)
K4_BAND = (3.3, 4.7)                                           # #469's time ratios
K5_LINE = {128: 0.01, 256: 0.002}                              # main / control (D 7457199828)
PREMISE = 0.01                                                 # #469 (a): d/3 <= 0.01 e(256)
COEF_TOL = 1e-3                                                # F: A's construction vs D's table (absolute)
M4_D, M4_TOL = 1.595561, 1e-4                                  # D 7457199828 (1): the 4th-moment residual
HV_L_D = (0.4636788231, 1.0228870682, 1.0255327716, 0.9820464766, 1.0085407751, 0.9960899447, 1.0017815983,
          0.9991887100)                                        # D (3): (L)'s Hv / h, the wall vertex and 1..7
KNOWN_N32 = {"C10": 6.6222e-5, "L": 9.8181e-4}                 # D (new): the slip model, M1, N = 32 (1 x-mode)
KNOWN_TOL = 0.02                                               # A's line for that known answer (relative)
L_TOL = 1e-9                                                   # (L)'s Hv / h against D's numbers

PRED_SOURCE = "D：#518 78.5 節（head 42615b6）・77.5〜77.6 節、#145 7457199828（滑る壁の模型と線の直し）。A：その読み（この台本の行）"
PRED = {
    "K1": {"D": "離散の発散：丸め（主・対照とも。模型 ≤ 4.5e-13）",
           "A": "全ての本で div_max ≤ LINE_W（#469：N = 32・64 で 1e-12、128 で 3e-12、256 で 6e-12）"},
    "K2": {"D": "質量のノルム：増えない（粘性は質量の内積で対称、外れ 3e-16）",
           "A": "N = 64、Δt = T/16384 と T/16 の段の写像の、質量の重みのノルムが全ての x のモードで ≤ 1 + 1e-10"},
    "K3": {"D": "空間の次数（最後の 2 対 64 → 128 → 256）：主は 4 以上 [3.6, 5.3]（滑る壁の模型 M1 4.86・4.79、M2 4.87・4.97）。"
                "対照は [1.7, 2.3]（模型 1.95・1.97、1.93・1.96）。前の上の端 4.6 は粘着壁の模型から置いた物で、5.3 に直した",
           "A": "C10 の M1・M2、T/16384 の最後の 2 つの傾きが共に K3_BAND = [3.6, 5.3]。L は共に K3_CONTROL = [1.7, 2.3]。"
                "前提：|e(256, T/8192) − e(256, T/16384)| の場の差 ÷ 3 ≤ PREMISE = 0.01 × e(256)（#469 の (a)）。外れたら次数を読まない"},
    "K4": {"D": "時間の次数：2（主・対照とも。模型は次数を読んでいない）",
           "A": "N = 64、T/16〜128 の場の差の比 2 つが共に K4_BAND = [3.3, 4.7]（#469 の読み）、C10・L の M1"},
    "K5": {"D": "主の誤差 ÷ 対照の誤差：N = 128 で 0.01 以下、N = 256 で 0.002 以下（模型 M2 2.2e-3・2.7e-4）",
           "A": "C10 ÷ L（同じ製造解・格子・Δt）が N = 128 で ≤ K5_LINE[128] = 0.01、N = 256 で ≤ K5_LINE[256] = 0.002、"
                "M1・M2 の両方。N = 64 は記録"},
    "C5": {"D": "最小の幅の形（K = R = 5）は 3 本目の記録の行（F）。滑る壁の模型 M2 8.7975e-5・2.9733e-6・1.8005e-7・1.1773e-8",
           "A": "M2 の誤差と傾きを記録。語は無い"},
    "大きさ": {"D": "誤差の大きさは模型の参考（x が 1 モード）。いまの G1 の壁の対（#469）との比は置かない",
              "A": "記録だけ"},
}


def runs():
    out = []
    for form in ("C10", "L"):
        out += [(form, sol, n, T16) for sol in ("M1", "M2") for n in NS]
        out += [(form, "M1", 64, s) for s in TIME_STEPS]
    out += [("C10", "M1", 256, 8192)]
    out += [("C5", "M2", n, T16) for n in NS]
    return out


def name(form, sol, n, s):
    return "%s_%s_n%d_T%d" % (form, sol, n, s)


def amplification(n, steps, form):
    """K2: the largest mass-weighted norm of the homogeneous SDIRK2 step over the x modes (u, v block)."""
    from prototypes.g1.periodic import GAM, T_END
    from prototypes.g1 import wall_t6 as W
    dt = T_END / steps
    gd = GAM * dt
    inv, _ = W.build(n, gd, form)
    _, _, _, _, hc, hv = W.y_ops(n, form)
    w = np.sqrt(np.r_[hc, hv])
    m = 2 * n - 1
    worst = 0.0
    for a in inv:
        P = a[:m, :m]
        S = P @ (np.eye(m) + (1 - GAM) * dt * (P - np.eye(m)) / gd)
        worst = max(worst, float(np.linalg.norm(w[:, None] * S / w[None, :], 2)))
    return worst


def coef_ok(dev, m4, residual):
    return bool(dev <= COEF_TOL and abs(m4 - M4_D) <= M4_TOL and residual <= 1e-10)


def known_ok(errors):
    return bool(set(errors) == set(KNOWN_N32) and all(abs(errors[f] / v - 1) <= KNOWN_TOL for f, v in KNOWN_N32.items()))


def l_weights_ok(hv):
    return bool(np.abs(np.asarray(hv)[:len(HV_L_D)] - np.array(HV_L_D)).max() <= L_TOL)


TOOL_ROWS = ("coef", "gate", "L_weights", "known", "gpu_cpu", "border")


def tools_ok(out):
    """Every tool row (E #573 7457410997: none may be left out)."""
    return bool(all(k in out and out[k]["ok"] for k in TOOL_ROWS))


def tools():
    """The tool rows (run alone with --tools first)."""
    from prototypes.g1 import wall_t6 as W
    from prototypes.g1 import walls_sbp as WS
    from prototypes import opclass as OC
    out = {}
    T = W.load_table()                                     # the SHA-256 is checked inside
    d = W.design(10, 10)
    dev = max(float(np.abs(d[k] - T[k]).max()) for k in ("alpha", "beta", "gamma"))
    out["coef"] = {"dev": dev, "hv_dev": float(np.abs(d["hv"] - T["hv"]).max()), "m4": d["m4"],
                   "residual": d["residual"], "ok": coef_ok(dev, d["m4"], d["residual"])}
    g = {f: OC.classify_t6_wall(W.PAIRS[f](64)) for f in ("C10", "C5")}
    gr = W.gate_rows()
    out["gate"] = {"classify": {f: v[0] for f, v in g.items()}, "status": gr["status"], "class": gr["class"],
                   "record": gr["record"], "ok": bool(gr["status"] == "OK" and all(v[0] == "CCD から導いた作用素"
                                                                                for v in g.values()))}
    hv = W.pair_l(64)["Hv"][:8]
    out["L_weights"] = {"hv": hv.tolist(), "ok": l_weights_ok(hv)}
    kn = {f: W.run(32, 4096, "M1", f)["error"] for f in KNOWN_N32}
    out["known"] = {"errors": kn, "ok": known_ok(kn)}
    rel = []
    saved = WS.build
    try:
        WS.build = lambda m, b, border_all=False: W.build(m, b, "C10", border_all)
        for n in (32, 64):
            gpu, cpu = W.run(n, 8, "M1", "C10"), WS.run(n, 8)
            rel.append(max(float(np.abs(gpu["field"][q] - cpu["field"][q]).max() / np.abs(cpu["field"][q]).max())
                           for q in (0, 1)))
    finally:
        WS.build = saved
    out["gpu_cpu"] = {"rel": rel, "ok": bool(max(rel) <= 1e-10)}
    bd = {}
    rng = np.random.default_rng(0)
    for n in (32, 64):
        inv, C = W.build(n, 0.01, "C10")
        m = 2 * n - 1
        lam = res = 0.0
        for kx in range(n):
            x = inv[kx] @ np.concatenate([rng.standard_normal(m), np.zeros(n + 1)])
            lam, res = max(lam, abs(x[-1])), max(res, float(np.abs(C[kx] @ x[:m]).max()))
        bd[n] = {"lambda": lam, "Cx": res}
    out["border"] = {"rows": bd, "ok": bool(all(v["lambda"] <= 1e-12 and v["Cx"] <= LINE_W[n] for n, v in bd.items()))}
    out["ok"] = tools_ok(out)
    return out


def _slopes(e):
    return [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


def words(R, amp):
    """R: {(form, sol, n, steps): {"error", "div_max", "field"}} (fields as arrays); amp: {(form, steps): norm}."""
    w = {}
    invalid = sorted(name(*k) for k, r in R.items() if r["div_max"] > LINE_W[k[2]])
    missing = sorted(name(*k) for k in runs() if k not in R)
    w["K1"] = {"word": "当たり" if not invalid and not missing else ("確かめられない（欠け）" if not invalid else "外れ"),
               "invalid": invalid, "missing": missing}
    w["K2"] = {"word": ("当たり" if amp and max(amp.values()) <= 1 + 1e-10 else "外れ") if amp else "確かめられない（欠け）",
               "norms": {"%s_%d" % k: v for k, v in (amp or {}).items()}}
    dif = lambda a, b: float(max(np.abs(a[q] - b[q]).max() for q in (0, 1)))   # noqa: E731
    a, b = R.get(("C10", "M1", 256, T16)), R.get(("C10", "M1", 256, 8192))
    prem = None if not (a and b) else {"d_over_3": dif(a["field"], b["field"]) / 3, "e256": a["error"]}
    if prem:
        prem["ok"] = bool(prem["d_over_3"] <= PREMISE * prem["e256"])
    w["premise"] = prem
    for form, band in (("C10", K3_BAND), ("L", K3_CONTROL)):
        for sol in ("M1", "M2"):
            ks = [(form, sol, n, T16) for n in NS]
            key = "K3_%s_%s" % (form, sol)
            if any(k not in R for k in ks) or prem is None:
                w[key] = {"word": "確かめられない（本が欠けている）"}
                continue
            e = [R[k]["error"] for k in ks]
            s = _slopes(e)
            bad = [name(*k) for k in ks if name(*k) in invalid]
            if bad:
                word = "確かめられない（本が無効）"
            elif not prem["ok"]:
                word = "確かめられない（時間の誤差）"
            else:
                word = "当たり" if all(band[0] <= x <= band[1] for x in s[1:]) else "外れ"
            w[key] = {"word": word, "errors": e, "slopes": s}
    for form in ("C10", "L"):
        tk = [(form, "M1", 64, s) for s in TIME_STEPS]
        if any(k not in R for k in tk):
            w["K4_" + form] = {"word": "確かめられない（本が欠けている）"}
            continue
        d = [dif(R[tk[i]]["field"], R[tk[i + 1]]["field"]) for i in range(3)]
        rt = [d[0] / d[1], d[1] / d[2]]
        w["K4_" + form] = {"word": "当たり" if all(K4_BAND[0] <= x <= K4_BAND[1] for x in rt) else "外れ",
                           "differences": d, "ratios": rt}
    for sol in ("M1", "M2"):
        q = {}
        for n in (64, 128, 256):
            a, b = R.get(("C10", sol, n, T16)), R.get(("L", sol, n, T16))
            q[n] = None if not (a and b) else a["error"] / b["error"]
        if q[128] is None or q[256] is None:
            w["K5_" + sol] = {"word": "確かめられない（本が欠けている）", "ratios": q}
        else:
            w["K5_" + sol] = {"word": "当たり" if all(q[n] <= K5_LINE[n] for n in K5_LINE) else "外れ", "ratios": q}
    c5 = [R.get(("C5", "M2", n, T16)) for n in NS]
    w["C5"] = {"word": "記録", "errors": [None if r is None else r["error"] for r in c5],
               "slopes": _slopes([r["error"] for r in c5]) if all(c5) else None}
    return w


def _do(a):
    from prototypes.g1 import wall_t6 as W
    outdir, (form, sol, n, s) = a
    p = os.path.join(outdir, name(form, sol, n, s))
    r = W.run(n, s, sol, form)                             # never read back (E #573: the output place starts empty)
    np.savez(p + ".tmp.npz", u=r["field"][0], v=r["field"][1])
    os.replace(p + ".tmp.npz", p + ".npz")
    with open(p + ".json.tmp", "w") as fh:
        json.dump({k: v for k, v in r.items() if k != "field"}, fh)
    os.replace(p + ".json.tmp", p + ".json")
    print("run=%s %.0fs" % (name(form, sol, n, s), r["seconds"]), flush=True)
    return p


def main(argv=None):
    from concurrent.futures import ProcessPoolExecutor
    argv = sys.argv[1:] if argv is None else argv
    outdir, out = argv[0], argv[1]
    os.makedirs(outdir, exist_ok=True)
    if argv[2:3] != ["--tools"] and os.listdir(outdir):
        print("stage=stopped (the output place is not empty: no run is read back)", flush=True)
        return 2
    t0 = time.time()
    tl = tools()
    print("TOOLS coef=%s(%.1e) gate=%s L_weights=%s known=%s gpu_cpu=%s border=%s" % (
        tl["coef"]["ok"], tl["coef"]["dev"], tl["gate"]["ok"], tl["L_weights"]["ok"], tl["known"]["ok"],
        tl["gpu_cpu"]["ok"], tl["border"]["ok"]), flush=True)
    rec = {"pred": PRED, "pred_source": PRED_SOURCE, "tools": tl, "tool_seconds": time.time() - t0, "read_back": 0}
    if argv[2:3] == ["--tools"] or not tools_ok(tl):
        ok = tools_ok(tl)
        if not ok:
            rec["words"] = {"all": "読まない（道具の行）"}
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print("stage=tools" if ok else "stage=stopped (tools)", flush=True)
        return 0 if ok else 1
    todo = sorted(runs(), key=lambda k: -k[2] ** 2 * k[3])
    import multiprocessing
    # spawn, not fork: the tool rows have initialised CUDA in this process, and a forked child cannot use it
    # (the first launch of d293d35 stopped here with cudaErrorInitializationError, #573)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2")), mp_context=multiprocessing.get_context("spawn")) as ex:
        list(ex.map(_do, [(outdir, k) for k in todo]))
    amp = {(f, s): amplification(64, s, f) for f in ("C10", "L") for s in (T16, 16)}
    R = {}
    for k in runs():
        p = os.path.join(outdir, name(*k))
        if os.path.exists(p + ".json"):
            R[k] = json.load(open(p + ".json"))
            z = np.load(p + ".npz")
            R[k]["field"] = (z["u"], z["v"])
    rec["words"] = words(R, amp)
    rec["errors"] = {name(*k): r["error"] for k, r in R.items()}
    rec["div_max"] = {name(*k): r["div_max"] for k, r in R.items()}
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % (k, v["word"]) for k, v in rec["words"].items() if isinstance(v, dict)
                              and "word" in v), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
