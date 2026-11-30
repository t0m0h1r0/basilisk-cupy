"""E: PR 303 — the reading of stage 2' with absent / broken inputs (a record taken from the committed file and
manipulated), and consistency checks of the committed records. usage: cwd = the PR tree."""
import copy, json
from cases.r0_178_scan2p_read import read, PRED
from cases.r0_178_scan import jobs, key
doc = json.load(open("docs/figures/r0_178_scan_2p.json")); s1 = json.load(open("docs/figures/r0_178_scan_1.json"))
base = read(doc, s1)
saved = json.load(open("docs/figures/r0_178_scan_2p_read.json"))
print("re-reading equals the committed reading:", json.loads(json.dumps(base, default=float))["predictions"] == saved["predictions"], base["R1_3"][:6], base["R4_5"][:6])
print("hits", sum(v["hit"] is True for v in base["predictions"].values()), "of", len(PRED))
miss = [k for k, v in base["predictions"].items() if v["hit"] is not True]; print("not hit:", miss)
mk = next(k for k in doc["jobs"] if "n=32|offset_cells=6.98|form=P0x" in k)
def show(label, f, st=s1):
    d = copy.deepcopy(doc); f(d)
    try:
        r = read(d, st)
    except Exception as e:
        print("%-62s %s" % (label, type(e).__name__)); return
    v = r["predictions"][miss[0]]
    print("%-62s complete=%s that job: %-14s | (R-1..3) %s" % (label, r["complete"], v.get("class"), r["R1_3"][:44]))
print("== the one missed job (6.98), with its record damaged")
show("as committed", lambda d: None)
show("job absent", lambda d: d["jobs"].pop(mk))
show("job has error", lambda d: d["jobs"][mk].__setitem__("error", "x"))
show("S1 and S2 absent (attempts[-1])", lambda d: (d["jobs"][mk]["attempts"][-1].pop("S1"), d["jobs"][mk]["attempts"][-1].pop("S2", None)))
show("attempts empty", lambda d: d["jobs"][mk].__setitem__("attempts", []))
show("U absent", lambda d: d["jobs"][mk].pop("U"))
show("U's probe absent", lambda d: d["jobs"][mk]["U"].pop("probe"))
show("S1 without its solve record", lambda d: d["jobs"][mk]["attempts"][-1]["S1"].pop("solves", None))
show("seeded flag lost", lambda d: d["jobs"][mk].pop("seeded"))
print("== stage 1's file (group f's reference) absent, the 6.98 job made a hit (so nothing else misses)")
def hit698(d):
    other = next(k for k in doc["jobs"] if "n=32|offset_cells=6.75|form=P0x" in k)
    rec = copy.deepcopy(doc["jobs"][other]); rec["case_args"] = d["jobs"][mk]["case_args"]; d["jobs"][mk] = rec
show("with stage 1", hit698)
show("without stage 1 (read(doc, None))", hit698, None)
show("with stage 1, 6.98 damaged: U absent", lambda d: (hit698(d), d["jobs"][mk].pop("U")))
print("== records: sizes of what each form ran")
for j in jobs("2p"):
    if j["group"] in ("d", "e", "f"):
        rec = doc["jobs"][key(j)]; U = rec["U"]
        print("  ", j["group"], j["form"], j["offset_cells"], "steps", (U.get("probe") or {}).get("steps_read"), {k: U.get(k) for k in ("cell_coefficient", "axis_fixed_x", "dt_scale", "form") if k in U})
r1 = s1["jobs"]["stage=1|theta=45.0|n=32|offset_cells=6.25|form=P0x"]["U"]["probe"]; print("   stage 1 P0x 6.25 steps", r1.get("steps_read"))
print("== more damage")
from cases.r0_178_scan import needs_run
show("S1 intervals partial", lambda d: d["jobs"][mk]["attempts"][-1]["S1"]["probe"]["intervals"].__setitem__("speed", [1e-12]))
show("S2 absent", lambda d: d["jobs"][mk]["attempts"][-1].pop("S2"))
show("U's completion record absent", lambda d: d["jobs"][mk]["U"].pop("completion"))
g = next(k for k in doc["jobs"] if "n=32|offset_cells=6.1|form=P0x" in k)
for label, f in (("S1 sigma absent on a growing hit", lambda d: d["jobs"][g]["attempts"][-1]["S1"].pop("sigma", None)),):
    d = copy.deepcopy(doc); f(d); r = read(d, s1)
    v = r["predictions"][str(("a", 32, 6.1, "P0x", 1.0))]
    j = next(x for x in jobs("2p") if key(x) == g)
    print("%-40s complete=%s class=%s hit=%s needs_run=%s | %s" % (label, r["complete"], v.get("class"), v.get("hit"), needs_run(d["jobs"][g], j), r["R1_3"][:30]))
d = copy.deepcopy(s1); d["jobs"]["stage=1|theta=45.0|n=32|offset_cells=6.25|form=P0x"]["attempts"] = []
r = read(doc, d); print("stage 1's reference job damaged: f ->", {k: v for k, v in r["predictions"][str(("f", 32, 6.25, "P0x", 0.5))].items() if k in ("result", "hit")}, "|", r["R1_3"][:30])
print("== PR 306: sigma absent / non-finite, hits and misses")
import math
for key_, off in ((("a", 32, 6.1, "P0x", 1.0), "n=32|offset_cells=6.1|form=P0x"), (("f", 32, 6.25, "P0x", 0.5), "offset_cells=6.25|form=P0x|dt_scale=0.5")):
    k = next(x for x in doc["jobs"] if off in x)
    for label, val in (("None", None), ("nan", float("nan")), ("inf", float("inf")), ("a string", "0.2"), ("removed", "DEL")):
        d = copy.deepcopy(doc); s1r = d["jobs"][k]["attempts"][-1]["S1"]
        if val == "DEL": s1r.pop("sigma", None)
        else: s1r["sigma"] = val
        try:
            r = read(d, s1); v = r["predictions"][str(key_)]
            print("  %s sigma %-9s -> result %s hit %s | %s" % (key_[0], label, v.get("result"), v.get("hit"), r["R1_3"][:24]))
        except Exception as e:
            print("  %s sigma %-9s -> %s" % (key_[0], label, type(e).__name__))
for val in (None, float("nan")):
    d1 = copy.deepcopy(s1); d1["jobs"]["stage=1|theta=45.0|n=32|offset_cells=6.25|form=P0x"]["attempts"][-1]["S1"]["sigma"] = val
    r = read(doc, d1); v = r["predictions"][str(("f", 32, 6.25, "P0x", 0.5))]
    print("  stage 1 reference sigma %s -> result %s hit %s | %s" % (val, v.get("result"), v.get("hit"), r["R1_3"][:24]))
