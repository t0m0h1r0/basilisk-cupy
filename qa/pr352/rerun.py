import sys, json, os
sys.path.insert(0, os.getcwd())
import multiprocessing as mp
from prototypes.mac_v1 import controls as K
if __name__ == "__main__":
    S = sys.argv[1]
    rec = json.load(open(K.RECORDS))["runs"]
    todo = [j for j in K.jobs() if j["n"] == 64 or rec[j["key"]].get("error")]
    print("todo", len(todo), flush=True)
    out = {}
    with mp.get_context("spawn").Pool(12) as p:
        for r in p.imap_unordered(K.run_job, todo):
            out[r["key"]] = r
            json.dump(out, open(S + "/rerun.json", "w"), default=float)
            if len(out) % 25 == 0: print(len(out), flush=True)
    print("DONE", len(out), flush=True)
