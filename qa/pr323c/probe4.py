"""E: PR 323 at 82e084f — ends with status 0 after a part failed; tracebacks chained. cwd = PR tree."""
import json, os, signal, subprocess, sys, tempfile, time
PY = sys.executable
def run(label, src, *extra):
    d = os.path.join(tempfile.mkdtemp(), "job")
    subprocess.run([PY, "tools/ops/job_state.py", "launch", d, "--", PY, "-u", "-c", src], capture_output=True, check=True); time.sleep(1.5)
    p = subprocess.run([PY, "tools/ops/job_state.py", "check", d, *extra], capture_output=True, text=True); o = json.loads(p.stdout)
    print("  %-62s -> %-7s exit %d | traceback_in_log %s" % (label, o["state"], p.returncode, o["traceback_in_log"]))
run("a thread dies with an exception, the program ends with status 0", "import threading\ndef w(): raise RuntimeError('lost')\nt=threading.Thread(target=w); t.start(); t.join(); print('finished')")
run("  the same with --done 'finished'", "import threading\ndef w(): raise RuntimeError('lost')\nt=threading.Thread(target=w); t.start(); t.join(); print('finished')", "--done", "finished")
run("traceback printed by a caught error, status 0", "import traceback\ntry: 1/0\nexcept Exception: traceback.print_exc()\nprint('finished')")
run("uncaught error", "raise RuntimeError('x')")
