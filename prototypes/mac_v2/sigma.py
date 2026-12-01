"""#319 V-2, design/319 12.14 (the user's directive 14, 2): W4's growth rate per physical time sigma = ln(gamma) / dt
and the record classification A-D, from the production records (no new runs). A record outside the verdict: it reads
nothing back into 12.5 / V-2's conclusion (``v2main read`` does not call it).

Per W4-type run (W4, W4r, W4p: the seeded run s1 of the reading's last attempt, n0 of the seed-0 run):
  sigma_fit   the least-squares slope of ln m_k against the interval centres, m_k the intervals' max of the
              x-uniformity on [0, 8] in 8 equal intervals (no floor), over the intervals k = 2..8 with m_k >= 30 n0 only;
              fewer than 3 such intervals: not readable ("noise" when every k = 2..8 is below 30 n0). A broken run uses
              only the intervals completed before it broke (the intervals not re-cut). Gaps among the used intervals
              are recorded (``contiguous``).
  sigma_all   the slope over every complete k = 2..8 (the (vii) slope's quantity), recorded.
  gamma       exp(sigma_fit dt).
  sigma_step  ln(gamma_step) / dt, gamma_step the median over t >= 2 of the interface face's q_y mode-8 amplitude's
              one-step factor; recorded beside sigma_fit, the two not reconciled (``differ`` when sigma_fit > 0.05 and
              they differ by more than 20 %).
  sigma_fit_16  for a run to t = 16: the same on [0, 16] in 8 equal intervals (a separate record).
W4m (the moving interface; no mode-8 factor recorded): sigma_fit of the seeded run (n0 from the seed-0 run's first
interval) on [0, 8] by the same rule, and sigma h / V (the growth per crossing of one cell); the record's series is
sub-sampled (every k-th step) for runs over 2000 steps, so its interval maxima are those of the samples.

Classification (12.14, per configuration N, density ratio, viscosity ratio, interface position, over the measured
dt N; the boundary 0.05 per unit time, the (vii) slope's):
  A  every dt: sigma_fit <= 0.05 or noise.
  B  some sigma_fit > 0.05, the two smallest dt <= 0.05 (or noise), sigma falling as dt falls.
  C  gamma - 1 falling as dt falls, sigma at the smallest dt > 0.05 and > 1/2 of sigma at the largest dt.
  D  otherwise (a dt not readable other than noise, not monotone, ...).

    python -m prototypes.mac_v2.sigma [--records docs/figures/mac_v2_main.json] [--out docs/figures/mac_v2_sigma.json]
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

SIGMA_B = 0.05          # 12.14: the (vii) slope's boundary, per unit time
NOISE_FACTOR = 30.0     # m_k >= 30 n0
READ_T = 8.0
DTN_ORDER = (1.0, 0.5, 0.29, 0.098, 0.057, 0.031, 0.0098)


def _blew_time(blew):
    if not blew:
        return None
    try:
        return float(blew.split("t = ")[1].split(",")[0])
    except (IndexError, ValueError):
        return None


def fit(t, x, n0, t_read=READ_T, t_last=None):
    """sigma_fit, sigma_all and the intervals used on [0, t_read] in 8 equal intervals (12.14).
    t_last: the last recorded time (a broken run: only intervals ending at or before it)."""
    t, x = np.asarray(t, float), np.asarray(x, float)
    edges = np.linspace(0.0, t_read, 9)
    tc = 0.5 * (edges[:-1] + edges[1:])
    t_last = float(t.max()) if t_last is None and t.size else (t_last if t_last is not None else 0.0)
    m = np.full(8, np.nan)
    for k in range(8):
        sel = (t >= edges[k]) & (t <= edges[k + 1] * (1 + 1e-12))
        if edges[k + 1] <= t_last * (1 + 1e-9) and sel.any():
            m[k] = float(x[sel].max())
    complete = [k for k in range(1, 8) if np.isfinite(m[k])]
    used = [k for k in complete if m[k] >= NOISE_FACTOR * n0 and m[k] > 0]
    out = {"m": [None if not np.isfinite(v) else float(v) for v in m], "complete": [k + 1 for k in complete],
           "used": [k + 1 for k in used], "contiguous": bool(used == list(range(used[0], used[-1] + 1))) if used
           else None}
    out["sigma_all"] = (float(np.polyfit(tc[complete], np.log(np.maximum(m[complete], 1e-300)), 1)[0])
                        if len(complete) >= 3 else None)
    if len(used) >= 3:
        out["sigma_fit"] = float(np.polyfit(tc[used], np.log(m[used]), 1)[0])
        out["status"] = "ok"
    else:
        out["sigma_fit"] = None
        out["status"] = "noise" if len(complete) == 7 and not used else "unreadable"
        # recorded only (12.14 has no rule for it): the seed decays into the noise within fewer than 3 intervals
        out["later_noise"] = bool(used and len(complete) == 7 and all(m[k] < NOISE_FACTOR * n0 for k in complete
                                                                      if k > used[-1]))
    return out


def sigma_step(series, dt, t_from=2.0):
    fac = [s[4] for s in series if s[0] >= t_from and s[4] is not None and s[4] > 0 and math.isfinite(s[4])]
    if not fac:
        return None
    return float(math.log(float(np.median(fac))) / dt)


def one_w4(rec):
    """12.14's quantities of one seeded W4-type record."""
    cfg = rec.get("cfg", {})
    out = {"key": rec.get("key"), "dtn": cfg.get("dtn"), "reading": rec.get("reading"), "n0": rec.get("n0")}
    att = (rec.get("attempts") or [None])[-1]
    s0 = rec.get("S0") or {}
    if not att or not isinstance(att.get("S1"), dict) or rec.get("n0") is None:
        out["status"] = "no seeded run" + (" (seed-0 run broke: %s)" % s0.get("blew") if s0.get("blew") else "")
        out["blew_t"] = _blew_time(s0.get("blew"))
        return out
    a = att["S1"]
    s = a["series"]
    t = [x[0] for x in s]
    xu = [x[1] for x in s]
    dt = a["dt"]
    out["dt"], out["blew"], out["blew_t"] = dt, a.get("blew"), _blew_time(a.get("blew"))
    t_last = t[-1] if t else 0.0
    if a.get("blew"):                       # the step that broke is not a completed state
        t_last = t[-2] if len(t) > 1 else 0.0
    f8 = fit(t, xu, rec["n0"], READ_T, t_last)
    out.update({k: f8.get(k) for k in ("status", "sigma_fit", "sigma_all", "used", "contiguous", "m", "later_noise")})
    out["gamma_minus_1"] = math.expm1(f8["sigma_fit"] * dt) if f8["sigma_fit"] is not None else None
    out["sigma_step"] = sigma_step(s, dt)
    sf, ss = out["sigma_fit"], out["sigma_step"]
    out["differ"] = bool(sf is not None and ss is not None and sf > SIGMA_B and abs(ss - sf) > 0.2 * abs(sf))
    if a.get("t_end", READ_T) > READ_T + 1e-9:
        f16 = fit(t, xu, rec["n0"], a["t_end"], t_last)
        out["sigma_fit_16"], out["status_16"] = f16["sigma_fit"], f16["status"]
    return out


def _value(r):
    """The value of one dt in the classification: a number, "noise" or None (not readable)."""
    if r.get("status") == "ok":
        return r["sigma_fit"]
    return "noise" if r.get("status") == "noise" else None


def classify(cols):
    """cols: [(dtn, record)] of one configuration. Returns (class, reason)."""
    cols = sorted(cols, key=lambda c: -c[0])                   # the largest dt first
    vals = [_value(r) for _, r in cols]
    if any(v is None for v in vals):
        if all(v is not None or r.get("later_noise") for v, (_, r) in zip(vals, cols)):
            return "D", ("読めない時間刻みがある：種の成分が 3 区間に満たずに雑音の水準へ下がった"
                         "（12.14 節に扱いの決まりが無い。D の判断を待つ）")
        return "D", "読めない時間刻みがある（雑音の水準以外）"
    low = [v == "noise" or v <= SIGMA_B for v in vals]
    if all(low):
        return "A", "全ての時間刻みで σ ≤ 0.05（または雑音の水準）"
    num = [(-1e300 if v == "noise" else v) for v in vals]
    if len(vals) >= 2 and low[-1] and low[-2] and all(num[i + 1] <= num[i] for i in range(len(num) - 1)):
        return "B", "大きい時間刻みで σ > 0.05、最も小さい 2 つで ≤ 0.05、時間刻みとともに下がる"
    g1 = [r.get("gamma_minus_1") for _, r in cols]
    if (all(isinstance(v, float) for v in vals) and all(x is not None for x in g1)
            and all(g1[i + 1] <= g1[i] for i in range(len(g1) - 1))
            and vals[-1] > SIGMA_B and vals[-1] > 0.5 * vals[0]):
        return "C", "γ − 1 は下がるが、最も小さい時間刻みの σ > 0.05 かつ最も大きい時間刻みの 1/2 より大きい"
    return "D", "A〜C のどれにも当たらない"


def w4m_row(runs, n, V):
    r0, r1 = runs.get("W4m|%s|%s|0.0" % (V, n)), runs.get("W4m|%s|%s|1e-09" % (V, n))
    out = {"n": n, "V": V}
    if not (r0 and r1 and r0.get("series") and r1.get("series")):
        out["status"] = "records missing"
        return out
    t0 = np.array([x[0] for x in r0["series"]])
    n0 = float(np.array([x[1] for x in r0["series"]])[t0 <= READ_T / 8 + 1e-12].max())
    s = r1["series"]
    t_last = s[-1][0] if not r1.get("blew") else (s[-2][0] if len(s) > 1 else 0.0)
    f8 = fit([x[0] for x in s], [x[1] for x in s], n0, READ_T, t_last)
    out.update({"n0": n0, "status": f8["status"], "sigma_fit": f8["sigma_fit"], "sigma_all": f8["sigma_all"],
                "used": f8["used"], "contiguous": f8["contiguous"], "blew": r1.get("blew"),
                "sigma_per_cell_crossing": f8["sigma_fit"] / n / V if f8["sigma_fit"] is not None else None})
    return out


def table(runs):
    per, configs = {}, {}
    for k, r in runs.items():
        fam = k.split("|")[0]
        if fam not in ("W4", "W4r", "W4p") or not isinstance(r, dict) or "cfg" not in r:
            continue
        c = r["cfg"]
        one = one_w4(dict(r, key=k))
        per[k] = one
        ck = ("W4p" if fam == "W4p" else "W4", c["n"], c["ratio"], c["visc"], c["offset"])
        configs.setdefault(ck, []).append((c["dtn"], one))
    rows = []
    for ck in sorted(configs, key=str):
        cols = configs[ck]
        cl, why = classify(cols)
        rows.append({"config": dict(zip(("row", "n", "ratio", "visc", "offset"), ck)), "class": cl, "reason": why,
                     "columns": {str(d): {"gamma_minus_1": r.get("gamma_minus_1"), "sigma_fit": r.get("sigma_fit"),
                                          "status": r.get("status"), "sigma_step": r.get("sigma_step"),
                                          "differ": r.get("differ"), "blew_t": r.get("blew_t"),
                                          "contiguous": r.get("contiguous"), "sigma_fit_16": r.get("sigma_fit_16"),
                                          "sigma_all": r.get("sigma_all"), "later_noise": r.get("later_noise")}
                                 for d, r in sorted(cols, key=lambda c: -c[0])}})
    w4m = [w4m_row(runs, n, V) for n in sorted({int(k.split("|")[2]) for k in runs if k.startswith("W4m|")})
           for V in (0.1, 0.02)]
    return {"rows": rows, "W4m": w4m, "runs": per}


def markdown(t):
    cols = [d for d in DTN_ORDER]
    head = "| 配置（N、密度比、粘度比、位置） | " + " | ".join("Δt N = %g" % d for d in cols) + " | 分類 |"
    lines = [head, "| --- " * (len(cols) + 2) + "|"]
    for r in t["rows"]:
        c = r["config"]
        cells = []
        for d in cols:
            v = r["columns"].get(str(d))
            if v is None:
                cells.append("")
            elif v["status"] == "ok":
                cells.append("%.2g / %.3g%s%s" % (v["gamma_minus_1"], v["sigma_fit"],
                                                   "（σ_歩 %.3g と違う）" % v["sigma_step"] if v["differ"] else "",
                                                   "（区間が連続しない）" if v["contiguous"] is False else ""))
            else:
                cells.append({"noise": "雑音の水準", "unreadable": "読めない（後は雑音）" if v.get("later_noise")
                              else "読めない"}.get(v["status"], v["status"])
                             + ("（崩れ t = %.3g）" % v["blew_t"] if v.get("blew_t") is not None else ""))
        lines.append("| %s %d、%g、%g、%g | %s | %s |" % (c["row"], c["n"], c["ratio"], c["visc"], c["offset"],
                                                     " | ".join(cells), r["class"]))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="docs/figures/mac_v2_main.json")
    ap.add_argument("--out", default="docs/figures/mac_v2_sigma.json")
    a = ap.parse_args(argv)
    with open(a.records) as fh:
        runs = json.load(fh)["runs"]
    t = table(runs)
    with open(a.out, "w") as fh:
        json.dump(t, fh, indent=1, ensure_ascii=False)
    print(markdown(t))


if __name__ == "__main__":
    main()
