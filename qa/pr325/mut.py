"""E: PR 325 — mutations against the new tests (cwd = PR tree)."""
import subprocess, sys
M = [("control", None, None, None),
     ("t0 not put into divergence_max", "cases/r0_eval.py", 'mon["divergence_max"] = d0 if not math.isfinite(d0) else max(mon.get("divergence_max", -math.inf), d0)', "pass"),
     ("t0 dropped from the summary", "cases/r0_eval.py", '"divergence_max", "divergence_t0", "dt_min",', '"divergence_max", "dt_min",'),
     ("old record accepted", "cases/r0_eval.py", "    if m.get(\"status\") == PASS and _no_t0(rec):", "    if False:"),
     ("seeded sub-run without t0 accepted", "cases/r0_eval.py", "                ms[k + \"|\" + name] = _t0_missing(m, sub, record=k, run=name)", "                ms[k + \"|\" + name] = m")]
for name, f, a, b in M:
    orig = open(f, encoding="utf-8").read() if f else None
    try:
        if f:
            assert a in orig, name
            open(f, "w", encoding="utf-8").write(orig.replace(a, b))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_r0_eval_seeded.py", "tests/test_r0_eval_judge.py", "tests/test_r0_eval.py", "-k", "r4 or R4 or seeded or judge or t0"], capture_output=True, text=True, timeout=500)
        print("%-36s %s %s" % (name, "tests pass" if r.returncode == 0 else "caught", r.stdout.strip().splitlines()[-1][:60]))
    finally:
        if f: open(f, "w", encoding="utf-8").write(orig)
