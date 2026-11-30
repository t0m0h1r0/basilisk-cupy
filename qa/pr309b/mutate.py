import subprocess, sys
f = "cases/r0_264_verify.py"; s = open(f).read()
for name, old, new in [("no-op control", "prev_cycles = cyc\n", "prev_cycles = cyc\n"),
    ("first stage not compared (as daa2060)", "if fld is None or stages[-1].get(\"field\") is None or cyc == prev_cycles or fld == stages[-1][\"field\"]:", "if len(stages) > 1 and (cyc == prev_cycles or fld == stages[-1][\"field\"]):"),
    ("iterations ignored", "or cyc == prev_cycles or", "or"),
    ("field ignored", "or fld == stages[-1][\"field\"]:", ":"),
    ("absent stage 0 accepted", "if why0:\n        return", "if False:\n        return")]:
    assert s.count(old) == 1, name
    open(f, "w").write(s.replace(old, new))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_r0_264_verify.py"], capture_output=True, text=True, timeout=600)
    print("%-40s %s" % (name, "pass (SURVIVED)" if p.returncode == 0 else "fail (killed)"), flush=True)
open(f, "w").write(s)
