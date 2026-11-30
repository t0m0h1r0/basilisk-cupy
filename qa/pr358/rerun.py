"""E: re-run of all 222 main runs (v1.jobs) and the N = 128 K1a-family controls used for the floor, into E's own
directory (records: <out>/main.json, <out>/controls_n128.json)."""
import sys, json, os
sys.path.insert(0, os.getcwd())
import multiprocessing as mp
from prototypes.mac_v1 import controls as K, v1
if __name__ == "__main__":
    S = sys.argv[1]
    todo = [("m", j) for j in v1.jobs()] + [("c", j) for j in K.jobs() if j["n"] == 128 and j["key"].split("|")[0] in ("K1a", "K5a", "K1a_r1", "K1a_r2")]
    todo.sort(key=lambda x: -(x[1]["n"] ** 3) / x[1]["dt"])
    print("todo", len(todo), "commit", str(K.COMMIT)[:7], flush=True)
    out = {"m": {}, "c": {}}
    with mp.get_context("spawn").Pool(14) as p:
        res = p.imap_unordered(v1.run_any, [j for _, j in todo])
        kind = {j["key"]: k for k, j in todo}
        for i, r in enumerate(res):
            out[kind[r["key"]]][r["key"]] = r
            if i % 20 == 0:
                print(i, flush=True)
                for k, f in (("m", "main.json"), ("c", "controls_n128.json")):
                    json.dump(out[k], open(os.path.join(S, f), "w"), default=float)
    for k, f in (("m", "main.json"), ("c", "controls_n128.json")):
        json.dump(out[k], open(os.path.join(S, f), "w"), default=float)
    print("DONE", len(out["m"]), len(out["c"]), "errors", sum(bool(r.get("error")) for d in out.values() for r in d.values()), flush=True)
