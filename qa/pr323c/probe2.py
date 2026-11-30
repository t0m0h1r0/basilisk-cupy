"""E: PR 323 at ce925ab — the earlier reproductions again, and the new process-group logic. Real short processes in
temporary directories; every group started here is killed at the end. cwd = PR tree."""
import json, os, signal, subprocess, sys, tempfile, time
PY = sys.executable; groups = []
def tmp(): return os.path.join(tempfile.mkdtemp(), "job")
def code(s): return [PY, "-u", "-c", s]
def cli(*a):
    p = subprocess.run([PY, "tools/ops/job_state.py", *a], capture_output=True, text=True, timeout=120)
    try: d = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception: d = {"state": (p.stderr or p.stdout)[-100:]}
    return p.returncode, d
def launch(d, cmd):
    rc, o = cli("launch", d, "--", *cmd)
    if rc == 0: groups.append(o["pid"])
    return rc, o
def show(label, rc, d): print("  %-70s -> %-9s exit %s | %s" % (label, d.get("state", "refused" if rc else "?"), rc, {k: d[k] for k in ("alive", "exit", "marks") if d.get(k) not in (None, False)}))
print("1. the earlier reproductions")
d = tmp(); launch(d, code("print('step 1'); print('ALL DONE')")); time.sleep(1); show("relaunch into a used directory", *launch(d, code("print(1)")))
d = tmp(); launch(d, code("import time; time.sleep(30)")); show("no output; --wait-start 3 runs out", *cli("check", d, "--wait-start", "3"))
d = tmp(); launch(d, code("import time; print('loading'); time.sleep(3); raise RuntimeError('b')")); show("line then crash after 3 s; --wait-start 30 (grace 10)", *cli("check", d, "--wait-start", "30"))
d = tmp(); launch(d, code("import threading, time\ndef w(): raise RuntimeError('w')\nt=threading.Thread(target=w); t.start(); t.join(); time.sleep(30)")); time.sleep(1); show("worker's traceback, process alive", *cli("check", d))
log = tempfile.mkstemp()[1]; p = subprocess.Popen(["sleep", "30"]); time.sleep(2.5); show("--pid/--log, empty log, --start-timeout 2", *cli("check", "--pid", str(p.pid), "--log", log, "--start-timeout", "2"))
d = tmp(); launch(d, code("print('a'); print('b')")); time.sleep(1); os.remove(d + "/exit"); m = json.load(open(d + "/job.json")); m["pid"] = m["pgid"] = p.pid; json.dump(m, open(d + "/job.json", "w")); show("job gone without status, its pid now another process", *cli("check", d)); p.kill(); p.wait()
d = tmp(); _, o = launch(d, code("import time; print('a'); time.sleep(20)")); time.sleep(1); os.kill(o["pid"], signal.SIGKILL); time.sleep(0.5); show("only the wrapper killed, computation alive", *cli("check", d))
os.killpg(o["pid"], signal.SIGKILL); time.sleep(0.5); show("  then the whole group killed", *cli("check", d))
print("2. a command that has ended but left a process behind in its group")
child = "import subprocess, sys; subprocess.Popen(['sleep', '40']); print('step 1'); print('step 2'); %s"
for label, tail in (("command exits 1 (failed), child still alive", "sys.exit(1)"), ("command exits 0 with the done line, child still alive", "print('ALL DONE')"), ("command raises, child still alive", "raise RuntimeError('x')")):
    d = tmp(); launch(d, code(child % tail)); time.sleep(1.5)
    show(label, *cli("check", d, "--done", "ALL DONE")); show("  same, --wait-start 5 --grace 2", *cli("check", d, "--wait-start", "5", "--grace", "2"))
print("3. progress lines the default does not count")
for label, line in (("indented progress lines", "'  step %d' % i"), ("lines beginning with 'Error' (an error norm)", "'Error L2 = %d' % i")):
    d = tmp(); launch(d, code("import time\nfor i in range(200): print(%s); time.sleep(0.2)" % line)); time.sleep(3)
    show("%s, writing every 0.2 s; --start-timeout 2" % label, *cli("check", d, "--start-timeout", "2"))
print("4. two launches of the same new directory at once")
both = []
for t in range(10):
    d = tmp(); ps = [subprocess.Popen([PY, "tools/ops/job_state.py", "launch", d, "--", "sleep", "5"], stdout=subprocess.PIPE, text=True) for _ in range(2)]
    out = [json.loads(q.communicate()[0].strip()) for q in ps]; groups.extend(o["pid"] for o in out if "pid" in o); both.append(sum("pid" in o for o in out))
print("  trials 10, trials where both were accepted: %d" % sum(b == 2 for b in both))
for g in groups:
    try: os.killpg(g, signal.SIGKILL)
    except OSError: pass
