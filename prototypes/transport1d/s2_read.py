"""#640 stage 2: the reading of the longdouble records (docs/figures/s2_*_ld_*.json, made by s2_run at commit 3cbafb6c)
with E's lines (7734206975, 7734360084, 7734526484, 7735011720) and E's reading tool (prototypes/g3_reading, #647).
The 2nd-order COMPARISON model: NOT CCD. Usage: python -m prototypes.transport1d.s2_read [<out.json>]"""
import json, math, hashlib, os, sys
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from prototypes.g3_reading import spatial_order as SO
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "..", "docs", "figures") + os.sep
W = HERE + os.sep
sha = {f: hashlib.sha256(open(W + f, "rb").read()).hexdigest() for f in ("s2.py", "s2_run.py")}
body, dtc = [], []
for r in (1, 10, 1000):
    b = json.load(open(D + "s2_body_ld_r%d.json" % r)); d = json.load(open(D + "s2_dtcheck_ld_r%d.json" % r))
    assert b["code_sha256"] == sha and d["code_sha256"] == sha and b["dtype"] == d["dtype"] == "float128"
    body += b["runs"]; dtc += d["runs"]
out = {"sha": {k: v[:12] for k, v in sha.items()}, "n_body": len(body), "n_dt": len(dtc)}
NS = [32, 64, 128, 256, 512, 1024]; PH = [(0.13, 0.41), (0.37, 0.62), (0.71, 0.28)]; TS = [0.125, 0.5, 1.0]; RS = [1, 10, 1000]
REG = ["near_M2", "all", "far", "near4"]; NORM = ["Linf", "L2loc"]
def get(runs, N, r, ph, const=False, c1=0.05):
    xs = [x for x in runs if x["N"] == N and x["r"] == r and tuple(x["phase"]) == tuple(ph) and x["const"] == const and abs(x["c1"] - c1) < 1e-12]
    assert len(xs) == 1, (N, r, ph, const, c1, len(xs)); return xs[0]
def meas(x, t): return [m for m in x["measure"] if abs(m["t"] - t) < 1e-12][0]
def err(x, t, reg, nrm): return meas(x, t)["norms"][reg][nrm]
out["time_alignment"] = dict(Counter(x["time_alignment"] for x in body + dtc))
# dt check
worst = (0, None)
for r in RS:
    for N in (128, 256):
        xs = [get(dtc, N, r, PH[0], c1=0.05 / f) for f in (1, 2, 4, 8)]
        for t in TS:
            for reg in REG:
                for nrm in NORM:
                    e = [err(x, t, reg, nrm) for x in xs]
                    rel = abs(e[0] - e[1]) / e[0]
                    if rel > worst[0]: worst = (rel, (r, N, t, reg, nrm))
out["dt_check"] = {"max_rel": worst[0], "at": worst[1], "ok": worst[0] <= 0.01}
# words
words, table = {}, {}
for r in RS:
    for ph in PH:
        for t in TS:
            for reg in REG:
                for nrm in NORM:
                    runs = [get(body, N, r, ph) for N in NS]
                    es = [err(x, t, reg, nrm) for x in runs]
                    tok = [x["time_alignment"] for x in runs]
                    w, why, o1, o2, _ = SO.read_from_es(NS, es, time_ok=tok)
                    words[(r, ph, t, reg, nrm)] = w; table[(r, ph, t, reg, nrm)] = {"o1": o1, "o2": o2, "es": es, "why": why}
out["word_counts"] = {"%s/%s" % (reg, nrm): dict(Counter(words[k] for k in words if k[3] == reg and k[4] == nrm)) for reg in REG for nrm in NORM}
def o2range(reg, nrm, r=None):
    v = [table[k]["o2"] for k in table if k[3] == reg and k[4] == nrm and (r is None or k[0] == r) and table[k]["o2"] is not None]
    return (min(v), max(v)) if v else None
out["o2_range"] = {"%s/%s/r%s" % (reg, nrm, r): o2range(reg, nrm, r) for reg in REG for nrm in NORM for r in (None, 1, 10, 1000)}
out["o1_o2_diff_max"] = {"%s/%s" % (reg, nrm): max(abs(table[k]["o2"] - table[k]["o1"]) for k in table if k[3] == reg and k[4] == nrm) for reg in REG for nrm in NORM}
# P2-A mass / momentum; P2-C energy drift; crossing jumps
pa = max(max(abs(m["d_mass"]), abs(m["d_mom"])) for x in body if not x["const"] for m in x["measure"])
out["P2A_max_rel"] = pa
out["P2B_const"] = max(m["max_w_minus_1"] for x in body if x["const"] for m in x["measure"])
cj = {"mom": max(x["cross"]["mom_jump_max"] for x in body if not x["const"]), "en": max(x["cross"]["en_jump_max"] for x in body if not x["const"]),
      "err_over_e": max(x["cross"]["err_jump_max"] / max(meas(x, 1.0)["norms"]["all"]["Linf"], 1e-300) for x in body if not x["const"])}
out["cross_jumps"] = cj
# P2-C: energy difference vs dt halving (dtcheck): |d_en(f=1)| / |d_en(f=2)|, ratio of the change
pc = []
for r in RS:
    for N in (128, 256):
        xs = [get(dtc, N, r, PH[0], c1=0.05 / f) for f in (1, 2)]
        a, b = meas(xs[0], 1.0)["d_en"], meas(xs[1], 1.0)["d_en"]
        pc.append({"r": r, "N": N, "d_en_dt": a, "d_en_dt2": b, "ratio": abs(b) / abs(a) if a else None})
out["P2C"] = pc
out["energy_drift_max"] = max(abs(m["d_en"]) for x in body if not x["const"] for m in x["measure"])
# P2-F: time growth, all region / Linf at N = 1024 (and the max over configs)
pf = []
for r in RS:
    for ph in PH:
        x = get(body, 1024, r, ph)
        e8, e2, e1 = (err(x, t, "all", "Linf") for t in TS)
        o2s = [table[(r, ph, t, "all", "Linf")]["o2"] for t in TS]
        pf.append({"r": r, "ph": ph, "e2/e8": e2 / e8, "e1/e2": e1 / e2, "o2_spread": max(o2s) - min(o2s)})
out["P2F"] = pf
# P2-H: |o2(1000) - o2(1)| and e(1000)/e(1) at N = 1024 (all, Linf, each phase / time)
ph_ = []
for ph in PH:
    for t in TS:
        a, b = table[(1, ph, t, "all", "Linf")], table[(1000, ph, t, "all", "Linf")]
        ph_.append({"ph": ph, "t": t, "do2": abs(b["o2"] - a["o2"]), "e_ratio": b["es"][-1] / a["es"][-1]})
out["P2H"] = ph_
# P2-G: operator sizes around the first crossing (phase 0), spectral radius vs 1.5 sqrt(r)
pg = []
for r in RS:
    for N in NS:
        x = get(body, N, r, PH[0])
        if "ops" in x:
            o = x["ops"]
            pg.append({"r": r, "N": N, "pred": 1.5 * math.sqrt(r), "before": o["before"]["spec_radius_h"], "after": o["after"]["spec_radius_h"], "mid": o["mid"]["spec_radius_h"],
                       "norm_after": o["after"]["norm_lumped_h"], "sigma_after": o["after"]["sigma_hat_h"], "theta_after": o["after"]["theta_heavy"]})
out["P2G"] = pg
# step records
out["steps"] = [{"r": x["r"], "N": x["N"], "ph": x["phase"], "steps": x["stats"]["steps"], "min_dt_h": x["stats"]["min_dt_h"], "fine_fraction": x["stats"]["fine_fraction"]}
                for x in body if not x["const"] and tuple(x["phase"]) == PH[0]]
json.dump({"summary": out, "table": {str(k): v for k, v in table.items()}, "words": {str(k): v for k, v in words.items()}},
          open(sys.argv[1] if len(sys.argv) > 1 else os.devnull, "w"), ensure_ascii=False, default=float, indent=1)
for k, v in out.items():
    print(k, json.dumps(v, ensure_ascii=False, default=float)[:1200])
