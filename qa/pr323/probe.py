"""E: PR 323 — tools/ops/job_state.py against real short processes, in temporary directories. cwd = PR tree."""
import json, os, signal, subprocess, sys, tempfile, time
sys.path.insert(0, os.getcwd())
from tools.ops import job_state as J
PY = sys.executable
def tmp(): return tempfile.mkdtemp()
def code(s): return [PY, "-u", "-c", s]
def cli(*a):
    p = subprocess.run([PY, "tools/ops/job_state.py", *a], capture_output=True, text=True, timeout=120)
    try: d = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception: d = {"state": (p.stderr or p.stdout)[-100:]}
    return p.returncode, d
def show(label, rc, d): print("  %-66s -> %-9s exit %s | %s" % (label, d.get("state"), rc, {k: d[k] for k in ("alive", "exit", "marks", "traceback_in_log", "done_pattern") if d.get(k) not in (None, False, 0)}))
def kill(d):
    try: os.killpg(int(open(d + "/pid").read()), signal.SIGKILL)
    except Exception: pass
print("1. relaunch into the same job directory (the log is appended)")
d = tmp(); J.launch(d, code("print('step 1'); print('step 2'); print('ALL DONE')")); time.sleep(1)
show("first run, --done 'ALL DONE'", *cli("check", d, "--done", "ALL DONE"))
J.launch(d, code("import time; time.sleep(20)")); time.sleep(0.5)
show("second run, alive, has written nothing; --wait-start 3", *cli("check", d, "--wait-start", "3")); kill(d)
J.launch(d, code("print('crash-free exit without finishing')")); time.sleep(1)
show("third run ends 0 without the done line; --done 'ALL DONE'", *cli("check", d, "--done", "ALL DONE"))
print("2. relaunch while the previous job still runs (its exit status lands in the new job's record)")
d = tmp(); J.launch(d, code("import time; time.sleep(2)")); time.sleep(0.3); old = int(open(d + "/pid").read())
J.launch(d, code("import time; time.sleep(60)")); new = int(open(d + "/pid").read()); print("   launch accepted with the first still alive:", J.alive(old))
time.sleep(2.5); os.killpg(new, signal.SIGKILL); time.sleep(0.5)
show("second job killed with SIGKILL (no result)", *cli("check", d))
print("3. start-up check on a job that fails just after starting")
d = tmp(); J.launch(d, code("import time; print('loading'); time.sleep(3); raise RuntimeError('boom')"))
show("one line, then a crash 3 s later; --wait-start 30", *cli("check", d, "--wait-start", "30")); time.sleep(4); show("  the same job 4 s later", *cli("check", d))
d = tmp(); J.launch(d, code("import threading, time\ndef w(): raise RuntimeError('worker')\nt = threading.Thread(target=w); t.start(); t.join(); time.sleep(30)"))
time.sleep(1); show("Traceback in the log, process still alive (worker died)", *cli("check", d, "--wait-start", "10")); kill(d)
d = tmp(); J.launch(d, code("import time; time.sleep(30)"))
show("no output at all; --wait-start 3 runs out", *cli("check", d, "--wait-start", "3")); kill(d)
d = tmp(); J.launch(d, code("raise RuntimeError('boom')")); show("immediate crash; --wait-start 30", *cli("check", d, "--wait-start", "30"))
print("4. STALLED")
d = tmp(); J.launch(d, code("import time; print('a'); print('b'); time.sleep(30)")); time.sleep(2.5)
show("two lines then silent, --stall 2", *cli("check", d, "--stall", "2")); kill(d)
log = tmp() + "/log"; open(log, "w").close(); p = subprocess.Popen(["sleep", "30"]); time.sleep(2.5)
show("--pid/--log mode, empty log, alive, --stall 2 --start-timeout 2", *cli("check", "--pid", str(p.pid), "--log", log, "--stall", "2", "--start-timeout", "2"))
print("5. record and process disagree")
d = tmp(); J.launch(d, code("print('a'); print('b')")); time.sleep(1); os.remove(d + "/exit"); open(d + "/pid", "w").write(str(p.pid))
show("job gone without status, its pid now another process", *cli("check", d)); p.kill(); p.wait()
d = tmp(); J.launch(d, code("import time; print('a'); time.sleep(8); open(%r,'w').write('x')" % (d + "/result"))); time.sleep(0.5)
os.kill(int(open(d + "/pid").read()), signal.SIGKILL); time.sleep(0.3)
left = subprocess.run(["pgrep", "-g", open(d + "/pid").read()], capture_output=True, text=True).stdout.split()
show("only the wrapper shell killed; computation processes left: %d" % len(left), *cli("check", d)); kill(d)
show("job directory that does not exist", *cli("check", tmp() + "/nope"))
