"""#178 / #291: the predictions and the reading tables (R-1)-(R-5) of design/178 section 15.5 (fixed before the
measurement), applied mechanically to stage 2' (cases.r0_178_scan "2p"). No new run.

Per job: grows / does not grow / undecided as fixed on #291 (cases.r0_178_scan_read.job_class). A "grows" prediction
is a hit when the job grows and S1's sigma (11.2) is in the range (when a range is given); "does not grow" is a hit
when the job does not grow; an undecided job is neither (listed). Group f also needs sigma within 0.7-1.3 x stage 1's
value of the same place (N = 32, P0x, 6.25 cells). (R-1)-(R-3) and (R-4)/(R-5) are applied separately; groups g, h
are the assumptions' hits and misses. A combination in no row: "not in the table" (values back to D). An incomplete
scan (a missing / errored job): no row.

    python -m cases.r0_178_scan2p_read     # docs/figures/r0_178_scan_2p_read.json
"""

from __future__ import annotations

import json
import os

from cases.r0_178_scan_read import GROWS, NOT, UNDEC, job_class

# (group, n, offset cells, form, dt_scale) -> (prediction, sigma range or None)
PRED = {
    ("a", 32, 6.02, "P0x", 1.0): (GROWS, (0.083, 0.33)), ("a", 32, 6.1, "P0x", 1.0): (GROWS, (0.10, 0.41)),
    ("a", 32, 6.3, "P0x", 1.0): (GROWS, (0.051, 0.20)), ("a", 32, 6.75, "P0x", 1.0): (NOT, None),
    ("a", 32, 6.98, "P0x", 1.0): (NOT, None),
    ("b", 32, 3.02, "P0x", 1.0): (GROWS, (0.083, 0.33)), ("b", 32, 3.75, "P0x", 1.0): (NOT, None),
    ("b", 32, 3.98, "P0x", 1.0): (NOT, None),
    ("c", 32, 0.02, "P0x", 1.0): (GROWS, (0.36, 1.44)), ("c", 32, 0.75, "P0x", 1.0): (GROWS, (0.13, 0.53)),
    ("f", 32, 6.25, "P0x", 0.5): (GROWS, (0.086, 0.34)),
    ("d", 32, 6.25, "P0xg", 1.0): (NOT, None), ("d", 32, 6.5, "P0xg", 1.0): (NOT, None),
    ("d", 32, 0.25, "P0xg", 1.0): (GROWS, (0.125, 0.50)),
    ("a", 32, 6.75, "P0", 1.0): (GROWS, None), ("b", 32, 3.75, "P0", 1.0): (GROWS, None),
    ("e", 32, 6.5, "P0g", 1.0): (GROWS, None),
}
ASSUME = {                                         # groups g, h: the assumptions (written as hits / misses)
    ("g", 32, 6.1, "P2x", 1.0): GROWS, ("g", 32, 6.75, "P2x", 1.0): NOT, ("g", 32, 6.75, "P2", 1.0): GROWS,
    ("h", 64, 10.02, "P0x", 1.0): GROWS, ("h", 64, 10.1, "P0x", 1.0): GROWS, ("h", 64, 10.75, "P0x", 1.0): NOT,
    ("h", 64, 10.25, "P0xg", 1.0): NOT, ("h", 64, 10.75, "P0", 1.0): GROWS,
}
PX11 = [k for k in PRED if k[3] == "P0x"]          # (R-1): the 11 P0x predictions (groups a, b, c and f)
PXG3 = [k for k in PRED if k[3] == "P0xg"]
STAGE1_P0X_625 = "stage=1|theta=45.0|n=32|offset_cells=6.25|form=P0x"
F_FACTOR = (0.7, 1.3)


def _finite(v):
    import math

    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _sid(j):
    return (j["group"], j["n"], j["offset_cells"], j["form"], j.get("dt_scale", 1.0))


def hit(pred, rng, cl, sigma, extra=None):
    if cl == UNDEC:
        return None                                # neither
    if pred == NOT:
        return cl == NOT
    ok = cl == GROWS and (rng is None or (sigma is not None and rng[0] <= sigma <= rng[1]))
    if ok and extra is not None:
        ok = extra
    return ok


def read(doc, stage1=None):
    from cases.r0_178_scan import jobs, key
    from cases.r0_178_scan_read import completeness

    missing, errored = completeness("2p", doc)
    res = {"complete": not (missing or errored), "missing": missing, "errored": errored, "meta": doc.get("meta"),
           "jobs": {}, "predictions": {}, "assumptions": {}}
    s1 = None
    if stage1 is not None:
        r = (stage1.get("jobs") or {}).get(STAGE1_P0X_625)
        s1 = ((r or {}).get("attempts") or [{}])[-1].get("S1", {}).get("sigma") if r else None
    res["stage1_P0x_6.25_sigma_S1"] = s1
    by = {}
    for j in jobs("2p"):
        rec = doc["jobs"].get(key(j))
        if key(j) in missing or key(j) in errored:
            continue
        cl, st = job_class(rec)
        att = (rec.get("attempts") or [{}])[-1]
        sig = (att.get("S1") or {}).get("sigma")
        by[_sid(j)] = {"class": cl, "sigma_S1": sig, "state": st.get("status"),
                       "breakdown": (st.get("breakdown") or {}).get("class"), "n0": rec.get("n0"),
                       "eps": [a["eps"] for a in rec.get("attempts") or []],
                       "v11_2_S1": (att.get("S1") or {}).get("verdict"),
                       "place_t20": (((rec.get("summary") or {}).get("place") or {}).get("S1") or {}).get("at_t20")}
        res["jobs"][key(j)] = by[_sid(j)]
    for k, (pred, rng) in PRED.items():
        b = by.get(k)
        if b is None:
            res["predictions"][str(k)] = {"prediction": pred, "range": rng, "result": "incomplete"}
            continue
        extra = None
        if k[0] == "f":
            if s1 is None:                            # E's minor 1 on PR #303: no stage 1 reference: incomplete
                res["predictions"][str(k)] = {"prediction": pred, "range": rng, "result": "incomplete",
                                              "note": "stage 1's sigma (N = 32, P0x, 6.25) absent"}
                continue
            extra = (b["sigma_S1"] is not None and F_FACTOR[0] * s1 <= b["sigma_S1"] <= F_FACTOR[1] * s1)
        if pred == GROWS and (rng is not None or k[0] == "f") and not _finite(b["sigma_S1"]):
            res["predictions"][str(k)] = {"prediction": pred, "range": rng, "class": b["class"],
                                          "sigma_S1": b["sigma_S1"], "result": "incomplete",
                                          "note": "S1's sigma absent (E's minor 1 on PR #303): not a miss"}
            continue
        h = hit(pred, rng, b["class"], b["sigma_S1"], extra)
        res["predictions"][str(k)] = {"prediction": pred, "range": rng, "class": b["class"],
                                      "sigma_S1": b["sigma_S1"], "hit": h}
    for k, pred in ASSUME.items():
        b = by.get(k)
        res["assumptions"][str(k)] = ({"assumption": pred, "result": "incomplete"} if b is None else
                                      {"assumption": pred, "class": b["class"], "sigma_S1": b["sigma_S1"],
                                       "hit": hit(pred, None, b["class"], b["sigma_S1"])})
    res["R1_3"] = table_r1_3(res, by)
    res["R4_5"] = table_r4_5(by)
    return res


def table_r1_3(res, by):
    keys = PX11 + PXG3
    if any(k not in by for k in keys) or any("hit" not in res["predictions"][str(k)] for k in keys):
        return "incomplete: no row"
    p = {k: res["predictions"][str(k)]["hit"] for k in keys}
    undec = [k for k in keys if p[k] is None]
    px_miss = [k for k in PX11 if p[k] is False]
    if px_miss:
        return "(R-3) the P0x phase predictions miss (%d): the model only fitted stage 1" % len(px_miss)
    pxg625 = ("d", 32, 6.25, "P0xg", 1.0)
    if all(p[k] is not False for k in PXG3) and len(undec) <= 2:
        return "(R-1) the (S3) model holds; the source of M-coef is the cell coefficient ratio"
    if p[pxg625] is False and by[pxg625]["class"] == GROWS and \
            all(p[k] is not False for k in PXG3 if k != pxg625) and len(undec) <= 2:
        return "(R-2) the model reproduces the rates but the coefficient-ratio reading is wrong"
    return "not in the table (undecided %d, P0xg misses %s)" % (len(undec), [k for k in PXG3 if p[k] is False])


def table_r4_5(by):
    need = [("a", 32, 6.75, "P0", 1.0), ("b", 32, 3.75, "P0", 1.0), ("e", 32, 6.5, "P0g", 1.0),
            ("a", 32, 6.75, "P0x", 1.0), ("b", 32, 3.75, "P0x", 1.0)]
    if any(k not in by for k in need):
        return "incomplete: no row"
    c = {k: by[k]["class"] for k in need}
    p0, p0g, p0x = [c[need[0]], c[need[1]]], c[need[2]], [c[need[3]], c[need[4]]]
    if NOT in p0 or p0g == NOT:
        return "(R-5) H-g as it stands is wrong (a kinked placement does not grow)"
    if all(x == GROWS for x in p0) and p0g == GROWS and all(x == NOT for x in p0x):
        return "(R-4) the kink is a source of growth at phase 0.75 and with the coefficient ratio 1 (H-g)"
    return "not in the table (%s)" % {str(k): v for k, v in c.items()}


def main():
    doc = json.load(open(os.path.join("docs", "figures", "r0_178_scan_2p.json")))
    p1 = os.path.join("docs", "figures", "r0_178_scan_1.json")
    res = read(doc, json.load(open(p1)) if os.path.exists(p1) else None)
    with open(os.path.join("docs", "figures", "r0_178_scan_2p_read.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    if not res["complete"]:
        print("INCOMPLETE: %d missing, %d errored" % (len(res["missing"]), len(res["errored"])))
    for k, v in res["predictions"].items():
        print("pred", k, v.get("prediction"), v.get("range"), "->", v.get("class"),
              "%.3f" % v["sigma_S1"] if v.get("sigma_S1") is not None else None, "hit", v.get("hit"))
    for k, v in res["assumptions"].items():
        print("assume", k, v.get("assumption"), "->", v.get("class"), "hit", v.get("hit"))
    print("stage 1 P0x 6.25 sigma S1:", res["stage1_P0x_6.25_sigma_S1"])
    print("R-1..R-3:", res["R1_3"])
    print("R-4/R-5:", res["R4_5"])


if __name__ == "__main__":
    main()
