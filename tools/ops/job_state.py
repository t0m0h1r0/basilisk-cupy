"""#310: the state of a computing job, judged mechanically from its files and its process (no reading by eye).

States (the evaluation entry's style of words):

  NOT RUN    the job directory has no process id (the launch failed)
  SUBMITTED  the process is alive and has not yet written a progress mark
  STARTED    alive, exactly one progress mark so far (it got past its start-up)
  RUNNING    alive, two or more progress marks, the last update within the stall time
  STALLED    alive, but no update (log or output) for the stall time, or no first mark within the start-up time
  DONE       the process ended with exit status 0 (and the done pattern, when given, is in the log)
  FAILED     the process ended with a non-zero status, ended without a recorded status (killed), or ended with 0 but
             without the done pattern

A "progress mark" is a log line matching ``--progress`` (default: any non-empty line). "Not running" and "no result
yet" are kept apart: a dead process is never SUBMITTED / STARTED / RUNNING.

Launch through this tool so that the exit status is recorded (the job directory keeps cmd, pid, start time, log and
exit status):

    python tools/ops/job_state.py launch JOBDIR -- python -m cases.r0_178_scan 2p
    python tools/ops/job_state.py check JOBDIR --wait-start 300      # STARTED (or RUNNING / DONE) before saying "started"
    python tools/ops/job_state.py check JOBDIR [--stall 1800] [--progress REGEX] [--done REGEX] [--out FILE]

A job started otherwise can be checked with ``--pid`` and ``--log`` (no exit status: a dead process is DONE only by
the done pattern, else FAILED). Exit status of ``check``: 0 for SUBMITTED / STARTED / RUNNING / DONE, 1 for FAILED /
STALLED / NOT RUN, 2 for a wrong call. The result is printed as one JSON line.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

NOT_RUN, SUBMITTED, STARTED, RUNNING, STALLED, DONE, FAILED = (
    "NOT RUN", "SUBMITTED", "STARTED", "RUNNING", "STALLED", "DONE", "FAILED")
OK = (SUBMITTED, STARTED, RUNNING, DONE)


def launch(jobdir, cmd, cwd=None):
    """Start ``cmd`` detached; its output goes to ``jobdir/log``, its exit status to ``jobdir/exit`` when it ends."""
    os.makedirs(jobdir, exist_ok=True)
    for name in ("exit", "pid"):
        if os.path.exists(os.path.join(jobdir, name)):
            os.remove(os.path.join(jobdir, name))
    log = os.path.join(jobdir, "log")
    ex = os.path.join(jobdir, "exit")
    line = "%s; echo $? > %s" % (" ".join(shlex.quote(c) for c in cmd), shlex.quote(ex + ".tmp"))
    line += " && mv %s %s" % (shlex.quote(ex + ".tmp"), shlex.quote(ex))
    with open(os.path.join(jobdir, "job.json"), "w") as fh:
        json.dump({"cmd": cmd, "cwd": os.path.abspath(cwd or os.getcwd()), "launched": time.time()}, fh)
    with open(log, "ab") as out:
        p = subprocess.Popen(["/bin/sh", "-c", line], cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    with open(os.path.join(jobdir, "pid"), "w") as fh:
        fh.write(str(p.pid))
    return p.pid


def alive(pid):
    """True while the process exists and is not a zombie."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open("/proc/%d/stat" % pid) as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def _read(path):
    try:
        with open(path, errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def _mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def judge(pid, log, exit_status=None, launched=None, now=None, stall=1800.0, start_timeout=None, progress=r"\S",
          done=None, out=None):
    """The state from the facts (pid alive or not, the log's text and time, the exit status if recorded)."""
    now = time.time() if now is None else now
    start_timeout = stall if start_timeout is None else start_timeout
    text = _read(log) or ""
    marks = [ln for ln in text.splitlines() if re.search(progress, ln)]
    times = [t for t in (_mtime(log) if text else None, _mtime(out) if out else None) if t is not None]
    last = max(times) if times else None
    done_ok = done is None or re.search(done, text, re.M) is not None
    facts = {"pid": pid, "alive": None, "exit": exit_status, "marks": len(marks), "last_update_age":
             None if last is None else round(now - last, 1), "done_pattern": None if done is None else done_ok,
             "traceback_in_log": "Traceback (most recent call last)" in text,
             "last_line": (text.strip().splitlines() or [""])[-1][-200:]}
    if pid is None:
        return NOT_RUN, facts
    facts["alive"] = is_alive = alive(pid)
    if not is_alive:
        if exit_status is None:
            return (DONE if done is not None and done_ok else FAILED), facts
        return (DONE if exit_status == 0 and done_ok else FAILED), facts
    if not marks:
        since = now - (launched if launched is not None else (last or now))
        return (STALLED if since > start_timeout else SUBMITTED), facts
    if last is not None and now - last > stall:
        return STALLED, facts
    return (STARTED if len(marks) == 1 else RUNNING), facts


def check_dir(jobdir, **kw):
    pid = _read(os.path.join(jobdir, "pid"))
    ex = _read(os.path.join(jobdir, "exit"))
    meta = json.loads(_read(os.path.join(jobdir, "job.json")) or "{}")
    return judge(int(pid) if pid and pid.strip() else None, os.path.join(jobdir, "log"),
                 int(ex) if ex and ex.strip() else None, meta.get("launched"), **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("launch")
    a.add_argument("jobdir")
    a.add_argument("cmd", nargs=argparse.REMAINDER)
    c = sub.add_parser("check")
    c.add_argument("jobdir", nargs="?")
    c.add_argument("--pid", type=int)
    c.add_argument("--log")
    c.add_argument("--out", help="a progress file (e.g. the resumable JSON) whose update counts as progress")
    c.add_argument("--stall", type=float, default=1800.0, help="seconds without an update: STALLED")
    c.add_argument("--start-timeout", type=float, help="seconds without a first mark: STALLED (default --stall)")
    c.add_argument("--progress", default=r"\S", help="regex of a progress line (default: any non-empty line)")
    c.add_argument("--done", help="regex that must be in the log for DONE")
    c.add_argument("--wait-start", type=float, help="poll until the state is not SUBMITTED (at most this many s)")
    a = ap.parse_args(argv)
    if a.what == "launch":
        cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
        if not cmd:
            ap.error("launch needs a command after --")
        print(json.dumps({"jobdir": a.jobdir, "pid": launch(a.jobdir, cmd)}))
        return 0
    kw = dict(stall=a.stall, start_timeout=a.start_timeout, progress=a.progress, done=a.done, out=a.out)
    if a.jobdir is None and (a.pid is None or a.log is None):
        ap.error("check needs JOBDIR, or --pid and --log")

    def once():
        return check_dir(a.jobdir, **kw) if a.jobdir else judge(a.pid, a.log, **kw)

    state, facts = once()
    t_end = time.time() + (a.wait_start or 0)
    while a.wait_start and state == SUBMITTED and time.time() < t_end:
        time.sleep(min(5.0, max(0.1, t_end - time.time())))
        state, facts = once()
    print(json.dumps({"state": state, **facts}))
    return 0 if state in OK else 1


if __name__ == "__main__":
    sys.exit(main())
