import subprocess, sys
f = "cases/r0_264_verify.py"; s = open(f).read()
for name, old, new in [("no-op control", "if cyc == base_cyc and fld == base_fld:", "if cyc == base_cyc and fld == base_fld:"),
    ("never ineffective", "if cyc == base_cyc and fld == base_fld:", "if False:"),
    ("either same = ineffective", "if cyc == base_cyc and fld == base_fld:", "if cyc == base_cyc or fld == base_fld:"),
    ("compare with the previous stage", "base_cyc, base_fld = stages[0][\"cycles\"], stages[0].get(\"field\")", "base_cyc, base_fld = stages[-1][\"cycles\"], stages[-1].get(\"field\")"),
    ("absent digest accepted", "if fld is None or base_fld is None:", "if False:")]:
    assert s.count(old) == 1, name
    open(f, "w").write(s.replace(old, new))
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_r0_264_verify.py"], capture_output=True, text=True, timeout=600)
    print("%-36s %s" % (name, "pass (SURVIVED)" if p.returncode == 0 else "fail (killed)"), flush=True)
open(f, "w").write(s)
