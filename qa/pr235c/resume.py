"""E (QA): resume from <out>.partial (user's instruction 4-5 (2)): which changes are refused? cwd = a COPY of the tree
that is a clean git checkout."""
import io, contextlib, json, os, subprocess, sys
sys.path.insert(0, os.getcwd())
from cases import r0_eval as E
if __name__ == "__main__":
    out = os.path.join(sys.argv[1], "x.json")
    def go(conf):
        if os.path.exists(out): os.remove(out)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            doc = E.evaluate(conf, ["A5"], quick=True, procs=2, out=out)
        return doc, buf.getvalue()
    C = E.config("r0")
    go(C)
    print("partial written:", os.path.exists(out + ".partial"))
    d, s = go(C); print("1. same everything        -> resumed:", d["meta"].get("resumed", {}).get("runs", 0))
    d, s = go(E.config(dict(E.CONFIGS["r0"], tolerance=1e-9, name="r0"))); print("2. other tolerance        -> resumed:", d["meta"].get("resumed", {}).get("runs", 0))
    go(C)
    for path in ("docs/figures/capwave_exact_10periods.json", "design/168_r0_tests.md"):
        b = open(path).read(); open(path, "a").write(" \n")
        d, s = go(C); print("3. uncommitted change to %-42s -> resumed: %s, dirty recorded: %s" % (path, d["meta"].get("resumed", {}).get("runs", 0), d["meta"]["implementation"]["dirty"]))
        open(path, "w").write(b); go(C)
    p = json.load(open(out + ".partial")); k = next(iter(p["runs"])); p["runs"][k] = {"error": "MemoryError()", "fn": "events"}
    json.dump(p, open(out + ".partial", "w"))
    d, s = go(C); print("4. a run that died with a program error in the partial -> rerun?", "error" not in d["runs"][k])
