"""E: PR 293 — a failed compound job in every compound key, through every row's judge; S2 expectation boundaries."""
import copy
import test_r0_eval_judge as J
from cases import r0_eval as E, r0_eval_seeded as S

keys = [k for k in J.RES if k.split("|")[0] in E.SEEDED_PREFIXES]
base = {r: J.judge(r, J.RES)["status"] for r in list(E.ROWS) if E.ROWS[r] or r == "R4"}
print("compound records:", len(keys), "| base:", base)
err = {"seeded": True, "fn": "seeded", "args": {}, "error": "boom"}
bad = {}
for k in keys:
    for r in base:
        try:
            st = J.judge(r, {**J.RES, k: err})["status"]
        except Exception as e:
            st = "RAISE " + type(e).__name__
        if st != base[r] or r == "R4":
            bad.setdefault((k.split("|")[0], r, st), []).append(k)
for key, v in sorted(bad.items()):
    print("  failed %-5s -> %-3s %-8s (%d records)" % (*key, len(v)))
k = next(x for x in keys if x.startswith("R6z|"))
def r4(f):
    rec = copy.deepcopy(J.RES[k]); f(rec); return J.judge("R4", {**J.RES, k: rec})["status"]
for n, f in {
    "unchanged": lambda r: None,
    "S2 absent": lambda r: r["attempts"][-1].pop("S2"),
    "attempts empty, no seeded_not_run": lambda r: r.__setitem__("attempts", []),
}.items():
    print("  %-36s R4 %s | placement %s" % (n, r4(f), (lambda rec: (f(rec), S.seeded_state(rec)["status"])[1])(copy.deepcopy(J.RES[k]))))
