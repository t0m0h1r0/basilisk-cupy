import sys, json, os
sys.path.insert(0, os.getcwd())
import multiprocessing as mp
from prototypes.mac_v1 import controls as K
NEW = ("K1a_r1", "K1a_r2", "K1b_ssp", "K1b_ssp_r1", "K1b_ssp_r2", "K2b_e2", "K3b_ssp", "K1a", "K5a")
if __name__ == "__main__":
    S = sys.argv[1]
    todo = [j for j in K.jobs() if j["n"] == 64 and j["key"].split("|")[0] in NEW]
    print("todo", len(todo), "commit", str(K.COMMIT)[:7], flush=True)
    out = {}
    with mp.get_context("spawn").Pool(12) as p:
        for r in p.imap_unordered(K.run_job, todo):
            out[r["key"]] = r
            if len(out) % 40 == 0: print(len(out), flush=True)
    json.dump(out, open(S + "/rerun.json", "w"), default=float)
    print("DONE", len(out), "errors", sum(1 for r in out.values() if r.get("error")), flush=True)
