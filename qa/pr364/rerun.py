import sys, json, os, gzip
sys.path.insert(0, os.getcwd())
import multiprocessing as mp
from prototypes.mac_v2 import v2main as M
if __name__ == "__main__":
    S = sys.argv[1]
    todo = [j for j in M.jobs(("Q2a", "Q2b", "Q3a", "Q3b", "Q5")) if j[0] != "Q3b|0.5|64"]
    print("todo", len(todo), "commit", M._commit()[:7], flush=True)
    out = {}
    with mp.get_context("spawn").Pool(12) as p:
        for r in p.imap_unordered(M.run_one, todo):
            out[r["key"]] = r
            print("done", r["key"], r.get("reading") or r.get("blew") or r.get("error") or "ok", flush=True)
            json.dump(out, open(S + "/rerun.json", "w"), default=M._js)
    print("DONE", len(out), flush=True)
