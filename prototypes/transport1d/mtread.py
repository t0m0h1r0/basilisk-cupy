"""#640 stage 2b base: the model-independent reading of mtrun's records with E's reading tool (prototypes/g3_reading,
#647). The comparison models are NOT CCD. The lines (words' thresholds beyond #647's) are E's, fixed before a run;
this script only produces the quantities, it does not name predictions.
Usage: python -m prototypes.transport1d.mtread <model> <dtype> [<records dir>] [<out.json>]
  compare(model_a, dtype_a, model_b, dtype_b, dir): two models side by side (words, o2, e_b / e_a at the finest grid).
  Stops (SystemExit) on records of other code, and when every invariant drift is exactly 0.0 (a broken tool).
  reads <dir>/<model>_body_<dtype>_r{1,10,1000}.json, <model>_dtcheck_<dtype>_r*.json, <model>_const_<dtype>_r*.json
  (dir defaults to docs/figures); the records' files_sha256 must equal the current files (else it stops)."""
import hashlib, json, os, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from prototypes.g3_reading import spatial_order as SO  # noqa: E402

NS = [32, 64, 128, 256, 512, 1024]
PH = [(0.13, 0.41), (0.37, 0.62), (0.71, 0.28)]
TS = [0.125, 0.5, 1.0]
RS = [1, 10, 1000]
REG = ["near_M2", "all", "far", "near4"]
DT_NS = [128, 256]
DT_FACTORS = [1, 2, 4, 8]
NORM = ["Linf", "L2loc"]


def load(model, dtype, d, kind):
    runs, sha = [], None
    for r in RS:
        p = os.path.join(d, "%s_%s_%s_r%d.json" % (model, kind, dtype, r))
        if not os.path.exists(p):
            continue
        x = json.load(open(p))
        assert x["model"] == model and x["dtype"] == dtype and x["job"] == kind
        sha = sha or x["files_sha256"]
        assert x["files_sha256"] == sha, "records of different code in one reading"
        runs += x["runs"]
    return runs, sha


def get(runs, N, r, ph, c1=0.05, const=False):
    xs = [x for x in runs if x["N"] == N and x["r"] == r and tuple(x["phase"]) == tuple(ph) and abs(x["c1"] - c1) < 1e-12 and x["const"] == const]
    assert len(xs) == 1, (N, r, ph, c1, const, len(xs))
    return xs[0]


def meas(x, t):
    return [m for m in x["measure"] if abs(m["t"] - t) < 1e-12][0]


def read(model, dtype, d):
    body, sha = load(model, dtype, d, "body")
    dtc, sha2 = load(model, dtype, d, "dtcheck")
    cst, sha3 = load(model, dtype, d, "const")
    for s in (sha, sha2, sha3):
        if s is not None:
            cur = {f: hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest() for f in s}
            if cur != s:
                raise SystemExit("the records were made by other code: %s" % {f: (s[f][:12], cur[f][:12]) for f in s if s[f] != cur[f]})
    # E 7737628559 item 1 (2b-3 sec. 2): drifts that are all exactly 0.0 mean a broken tool (not a conservation)
    drifts = [m["d_" + k] for x in body + dtc for m in x["measure"] for k in ("mass", "momentum", "energy")]
    if drifts and all(v == 0.0 for v in drifts):
        raise SystemExit("道具の誤り：保存量の変化が全ての記録でちょうど 0.0（読まない）")
    out = {"model": model, "dtype": dtype, "files_sha256": {k: v[:12] for k, v in (sha or {}).items()},
           "time_alignment": dict(Counter(x["time_alignment"] for x in body + dtc + cst))}
    if dtc:
        worst = (0.0, None)
        rs_dt = sorted({x["r"] for x in dtc})
        for r in rs_dt:
            for N in DT_NS:
                xs = [get(dtc, N, r, PH[0], c1=0.05 / f) for f in DT_FACTORS]
                for t in TS:
                    for reg in REG:
                        for nrm in NORM:
                            e = [meas(x, t)["norms"][reg][nrm] for x in xs]
                            rel = abs(e[0] - e[1]) / e[0]
                            if rel > worst[0]:
                                worst = (rel, [r, N, t, reg, nrm])
        out["dt_check"] = {"max_rel_change_halving": worst[0], "at": worst[1]}
        out["energy_dt_halving"] = [{"r": r, "N": N, "d_en": [meas(get(dtc, N, r, PH[0], c1=0.05 / f), TS[-1])["d_energy"] for f in DT_FACTORS]}
                                    for r in rs_dt for N in DT_NS]
    words, table = {}, {}
    for r in sorted({x["r"] for x in body}):
        for ph in PH:
            for t in TS:
                for reg in REG:
                    for nrm in NORM:
                        runs = [get(body, N, r, ph) for N in NS]
                        es = [meas(x, t)["norms"][reg][nrm] for x in runs]
                        w, why, o1, o2, _ = SO.read_from_es(NS, es, time_ok=[x["time_alignment"] for x in runs])
                        key = "%d|%s|%s|%s|%s" % (r, ph, t, reg, nrm)
                        words[key] = w
                        table[key] = {"o1": o1, "o2": o2, "es": es, "why": why}
    out["word_counts"] = {"%s/%s" % (reg, nrm): dict(Counter(w for k, w in words.items() if k.endswith("|%s|%s" % (reg, nrm)))) for reg in REG for nrm in NORM}
    out["o2_range"] = {}
    for reg in REG:
        for nrm in NORM:
            v = [x["o2"] for k, x in table.items() if k.endswith("|%s|%s" % (reg, nrm)) and x["o2"] is not None]
            out["o2_range"]["%s/%s" % (reg, nrm)] = [min(v), max(v)] if v else None
    out["invariants_max_abs_rel"] = {k: max(abs(m["d_" + k]) for x in body for m in x["measure"]) for k in ("mass", "momentum", "energy")}
    out["cross_jumps_max"] = {k: max(x["cross"][k] for x in body if x["cross"]) for k in ("mom_jump_max", "en_jump_max", "err_jump_max")}
    if cst:
        out["const_field_max"] = max(m["max_w_minus_1"] for x in cst for m in x["measure"])
    NL = NS[-1]
    rs_here = sorted({x["r"] for x in body})
    out["time_growth"] = []
    if len(TS) >= 3:
        for r in rs_here:
            for ph in PH:
                e = [meas(get(body, NL, r, ph), t)["norms"]["all"]["Linf"] for t in TS[:3]]
                out["time_growth"].append({"r": r, "ph": ph, "N": NL, "e(t2)/e(t1)": e[1] / e[0], "e(t3)/e(t2)": e[2] / e[1]})
    out["ratio_effect"] = []
    if 1 in rs_here and 1000 in rs_here:
        for ph in PH:
            for t in TS:
                out["ratio_effect"].append({"ph": ph, "t": t, "N": NL, "e(1000)/e(1)": table["1000|%s|%s|all|Linf" % (ph, t)]["es"][-1] / table["1|%s|%s|all|Linf" % (ph, t)]["es"][-1]})
    out["ops"] = [{"r": x["r"], "N": x["N"], **x["ops"]} for x in body if "ops" in x]
    out["steps"] = [{"r": x["r"], "N": x["N"], "steps": x["stats"]["steps"], "min_dt_h": x["stats"]["min_dt_h"], "fine_fraction": x["stats"]["fine_fraction"]}
                    for x in body if tuple(x["phase"]) == PH[0]]
    return out, table, words


def compare(model_a, dtype_a, model_b, dtype_b, d):
    """E 7737628559 item 5: two models' readings side by side, per quantity (r | phase | t | region | norm): the
    words, o2 and the ratio of the errors at the finest grid e_b / e_a."""
    _, ta, wa = read(model_a, dtype_a, d)
    _, tb, wb = read(model_b, dtype_b, d)
    rows = {}
    for k in sorted(set(ta) & set(tb)):
        rows[k] = {"word_a": wa[k], "word_b": wb[k], "o2_a": ta[k]["o2"], "o2_b": tb[k]["o2"],
                   "e_last_ratio_b_over_a": tb[k]["es"][-1] / ta[k]["es"][-1] if ta[k]["es"][-1] else None}
    return rows


if __name__ == "__main__":
    model, dtype = sys.argv[1], sys.argv[2]
    d = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "..", "docs", "figures")
    out, table, words = read(model, dtype, d)
    if len(sys.argv) > 4:
        json.dump({"summary": out, "table": table, "words": words}, open(sys.argv[4], "w"), ensure_ascii=False, indent=1, default=float)
    for k, v in out.items():
        print(k, json.dumps(v, ensure_ascii=False, default=float)[:600])
