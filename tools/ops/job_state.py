"""#310: the state of a computing job, judged mechanically from its files and its processes (no reading by eye).

States (the evaluation entry's style of words):

  NOT RUN    the job directory has no process id (the launch failed)
  SUBMITTED  the job is alive and has not yet written a progress mark
  STARTED    alive, exactly one progress mark so far
  RUNNING    alive, two or more progress marks, the last update within the stall time
  STALLED    alive, but no update (log or output) for the stall time, or no first mark within the start-up time
  ERRORED    alive, but its log has a Python traceback (a part of it failed; not read as normal)
  DONE       the job ended with exit status 0 (and the done pattern, when given, is in the log)
  FAILED     the job ended with a non-zero status, ended without a recorded status (killed), or ended with 0 but
             without the done pattern

Until the exit status is written, "alive" is the job's whole process group (the wrapper and everything it
started), each process matched by its start time, so a reused process id is not read as the job. Once the exit status
is written, it decides (DONE / FAILED) even if processes of the group are left; their number is reported. A "progress mark" is a log line matching ``--progress``
(default: any non-empty line outside a traceback block). A dead job is never SUBMITTED / STARTED / RUNNING.

One job directory is one run (PR #323 E's Major 1): ``launch`` refuses a directory that already holds a run; run
again in a new directory (the old one is kept as it is).

    python tools/ops/job_state.py launch JOBDIR -- python -m cases.r0_178_scan 2p
    python tools/ops/job_state.py check JOBDIR --wait-start 300 --progress '^stage='   # before saying "started"
    python tools/ops/job_state.py check JOBDIR [--stall 1800] [--progress REGEX] [--done REGEX] [--out FILE]

``launch --commit SHA40 --script PATH [--script PATH ...]`` (#422, F's improvement after the approval slips): before
anything starts, the working place (the launch's working directory) must (i) hold every PATH in the commit
(``git cat-file -e SHA:PATH``), (ii) be at that commit (``git rev-parse HEAD``), and (iii) have no change to the
PATHs from the commit (``git diff --quiet SHA -- PATH``, untracked included through (i)+(iii)). PATHs are from the
repository's top. If any fails, nothing is started or created and the exit status is 1; the checked commit and
paths are written to ``job.json`` (``"verified"``). Pass the commit and the paths exactly as the approval names them.

``--wait-start S`` polls until the job leaves SUBMITTED (at most S seconds), then watches it for ``--grace``
seconds more (default 10); it succeeds only if the job is then STARTED, RUNNING or DONE (E's Major 2). Give the
program's own progress line with ``--progress``: the default also matches start-up output.

A job started otherwise can be checked with ``--pid`` and ``--log`` (no exit status: a dead process is DONE only by
the done pattern, else FAILED; the start-up time counts from the process's start). Exit status of ``check``: 0 for
SUBMITTED / STARTED / RUNNING / DONE (with ``--wait-start``: STARTED / RUNNING / DONE only), 1 otherwise, 2 for a
wrong call. The result is printed as one JSON line.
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

NOT_RUN, SUBMITTED, STARTED, RUNNING, STALLED, ERRORED, DONE, FAILED = (
    "NOT RUN", "SUBMITTED", "STARTED", "RUNNING", "STALLED", "ERRORED", "DONE", "FAILED")
OK = (SUBMITTED, STARTED, RUNNING, DONE)
STARTED_OK = (STARTED, RUNNING, DONE)
TRACEBACK = "Traceback (most recent call last)"


def _outside_tracebacks(lines):
    """The lines that are not part of a traceback block: from a "Traceback ..." line through its indented lines to
    the first line at column 0 (the exception), inclusive (PR #323 E's Minor 1: other output counts as progress)."""
    out, inside = [], False
    for ln in lines:
        if ln.startswith((TRACEBACK, "Exception in thread ")):   # a thread's traceback starts with its own line
            inside = True
            continue
        if inside:
            if ln[:1] in (" ", "\t") or not ln.strip():
                continue
            inside = False                              # the exception line ends the block
            continue
        out.append(ln)
    return out


# --- processes ---------------------------------------------------------------------------------------------------------
def _stat(pid):
    """(state, pgrp, start ticks) of a process from /proc, or None."""
    try:
        with open("/proc/%d/stat" % pid) as fh:
            rest = fh.read().rsplit(")", 1)[1].split()
    except (OSError, ValueError, IndexError):
        return None
    return rest[0], int(rest[2]), int(rest[19])


def start_ticks(pid):
    s = _stat(pid)
    return None if s is None else s[2]


def _boot_time():
    with open("/proc/stat") as fh:
        for ln in fh:
            if ln.startswith("btime"):
                return int(ln.split()[1])
    return 0


def start_time(pid):
    """The process's start in seconds since the epoch (None if it is gone)."""
    t = start_ticks(pid)
    return None if t is None else _boot_time() + t / os.sysconf("SC_CLK_TCK")


def alive(pid, ticks=None):
    """The process exists, is not a zombie, and (when ``ticks`` is given) is the same process (start time)."""
    s = _stat(pid)
    if s is None or s[0] == "Z":
        return False
    return ticks is None or s[2] == ticks


def group_members(pgid, since_ticks):
    """The live processes of the process group ``pgid`` started at or after ``since_ticks`` (the job's own)."""
    out = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        s = _stat(int(name))
        if s is not None and s[0] != "Z" and s[1] == pgid and s[2] >= since_ticks:
            out.append(int(name))
    return out


def group_alive(pgid, since_ticks):
    return bool(group_members(pgid, since_ticks))


# --- launch ------------------------------------------------------------------------------------------------------------
class AlreadyUsed(SystemExit):
    pass


class NotVerified(SystemExit):
    pass


def _git(cwd, *args):
    return subprocess.run(["git", "-C", cwd, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def verify(cwd, commit, scripts):
    """The approved commit and scripts are what will run (see the module text); raises NotVerified with every
    failed condition, else returns the record written to job.json."""
    errs = []
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise NotVerified("--commit must be the full 40-hex commit, got %r" % commit)
    if not scripts:
        raise NotVerified("--commit needs at least one --script")
    for path in scripts:
        if _git(cwd, "cat-file", "-e", "%s:%s" % (commit, path)).returncode != 0:          # (i)
            errs.append("(i) %s is not in commit %s" % (path, commit))
    head = _git(cwd, "rev-parse", "HEAD")
    if head.returncode != 0 or head.stdout.strip() != commit:                                # (ii)
        errs.append("(ii) the working place is at %s, not %s" % (head.stdout.strip() or "?", commit))
    for path in scripts:
        if _git(cwd, "diff", "--quiet", commit, "--", ":(top)" + path).returncode != 0:     # (iii)
            errs.append("(iii) %s differs from commit %s in the working place" % (path, commit))
    if errs:
        raise NotVerified("not started: " + "; ".join(errs))
    return {"commit": commit, "scripts": list(scripts), "cwd": os.path.abspath(cwd)}


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def thread_env(environ):
    """The job's environment: one BLAS / OpenMP thread unless the caller set the variable (B via F, 2026-12-14: process
    pools without the threads limited loaded the host twice). An explicit value is kept as it is."""
    env = dict(environ)
    for var in THREAD_VARS:
        env.setdefault(var, "1")
    return env


def launch(jobdir, cmd, cwd=None, commit=None, scripts=()):
    """Start ``cmd`` detached in its own process group; output to ``jobdir/log``, the exit status to ``jobdir/exit``
    when it ends. ``jobdir`` must be new or empty: one directory, one run (E's Major 1). With ``commit`` (and
    ``scripts``), :func:`verify` must pass first (nothing is created otherwise)."""
    if os.path.isdir(jobdir) and os.listdir(jobdir):
        raise AlreadyUsed("%s already holds a run: use a new job directory (the old one is kept)" % jobdir)
    verified = None
    if commit is not None or scripts:
        verified = verify(cwd or os.getcwd(), commit, scripts)
    os.makedirs(jobdir, exist_ok=True)
    ex = os.path.join(jobdir, "exit")
    line = "%s; echo $? > %s && mv %s %s" % (" ".join(shlex.quote(c) for c in cmd), shlex.quote(ex + ".tmp"),
                                              shlex.quote(ex + ".tmp"), shlex.quote(ex))
    env = thread_env(os.environ)
    launched = time.time()
    with open(os.path.join(jobdir, "log"), "wb") as out:
        p = subprocess.Popen(["/bin/sh", "-c", line], cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    meta = {"cmd": cmd, "cwd": os.path.abspath(cwd or os.getcwd()), "launched": launched, "pid": p.pid,
            "pgid": p.pid, "start_ticks": start_ticks(p.pid), "threads": {v: env[v] for v in THREAD_VARS}}
    if verified is not None:
        meta["verified"] = verified
    with open(os.path.join(jobdir, "job.json"), "w") as fh:
        json.dump(meta, fh)
    with open(os.path.join(jobdir, "pid"), "w") as fh:
        fh.write(str(p.pid))
    return p.pid


# --- judging -----------------------------------------------------------------------------------------------------------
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


def judge(pid, log, exit_status=None, launched=None, now=None, stall=1800.0, start_timeout=None, progress=None,
          done=None, out=None, live=None):
    """The state from the facts. ``live``: whether the job is alive (default: the process ``pid`` itself)."""
    now = time.time() if now is None else now
    start_timeout = stall if start_timeout is None else start_timeout
    text = _read(log) or ""
    lines = text.splitlines()
    if progress is None:
        marks = [ln for ln in _outside_tracebacks(lines) if ln.strip()]
    else:
        marks = [ln for ln in lines if re.search(progress, ln)]
    times = [t for t in (_mtime(log) if text else None, _mtime(out) if out else None) if t is not None]
    last = max(times) if times else None
    done_ok = done is None or re.search(done, text, re.M) is not None
    facts = {"pid": pid, "alive": None, "exit": exit_status, "marks": len(marks), "last_update_age":
             None if last is None else round(now - last, 1), "done_pattern": None if done is None else done_ok,
             "traceback_in_log": TRACEBACK in text, "last_line": (text.strip().splitlines() or [""])[-1][-200:]}
    if pid is None:
        return NOT_RUN, facts
    if launched is None:                                   # a job not launched here: from the process's own start
        launched = start_time(pid)
    facts["alive"] = is_alive = alive(pid) if live is None else live
    if not is_alive:
        if exit_status is None:
            return (DONE if done is not None and done_ok else FAILED), facts
        return (DONE if exit_status == 0 and done_ok else FAILED), facts
    if facts["traceback_in_log"]:
        return ERRORED, facts
    if not marks:
        since = now - launched if launched is not None else 0.0
        return (STALLED if since > start_timeout else SUBMITTED), facts
    if last is not None and now - last > stall:
        return STALLED, facts
    return (STARTED if len(marks) == 1 else RUNNING), facts


def check_dir(jobdir, **kw):
    meta = json.loads(_read(os.path.join(jobdir, "job.json")) or "{}")
    pid = meta.get("pid")
    if pid is None:
        p = _read(os.path.join(jobdir, "pid"))
        pid = int(p) if p and p.strip() else None
    ex = _read(os.path.join(jobdir, "exit"))
    exit_status = int(ex) if ex and ex.strip() else None
    live, left = None, []
    if pid is not None:
        ticks = meta.get("start_ticks")
        left = group_members(meta.get("pgid", pid), ticks) if ticks is not None else []
        # no exit status yet: the wrapper itself (same start time), or any process of its group (E's Minor 3).
        # An exit status written: the command has ended and that status decides, whatever is left (PR #323 E's M1)
        live = exit_status is None and (alive(pid, ticks) or bool(left))
    state, facts = judge(pid, os.path.join(jobdir, "log"), exit_status, meta.get("launched"), live=live, **kw)
    facts["left_processes"] = len(left)                  # processes of the group still alive (left after the end)
    return state, facts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="what", required=True)
    a = sub.add_parser("launch")
    a.add_argument("jobdir")
    a.add_argument("--commit", help="the approved commit (40 hex); needs --script")
    a.add_argument("--script", action="append", default=[], help="a path (from the repository top) in the commit")
    a.add_argument("cmd", nargs="*", help="(none here: the command goes after --)")
    c = sub.add_parser("check")
    c.add_argument("jobdir", nargs="?")
    c.add_argument("--pid", type=int)
    c.add_argument("--log")
    c.add_argument("--out", help="a progress file (e.g. the resumable JSON) whose update counts as progress")
    c.add_argument("--stall", type=float, default=1800.0, help="seconds without an update: STALLED")
    c.add_argument("--start-timeout", type=float, help="seconds without a first mark: STALLED (default --stall)")
    c.add_argument("--progress", help="regex of a progress line (default: a non-empty line outside a traceback)")
    c.add_argument("--done", help="regex that must be in the log for DONE")
    c.add_argument("--wait-start", type=float, help="poll until not SUBMITTED (at most this many s); then --grace")
    c.add_argument("--grace", type=float, default=10.0, help="seconds watched after the first mark (--wait-start)")
    argv = list(sys.argv[1:] if argv is None else argv)
    tail = None
    if argv[:1] == ["launch"] and "--" in argv:            # the command is everything after the first "--" (options
        i = argv.index("--")                              # before it, e.g. --commit, are the launch's own)
        argv, tail = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    if a.what == "launch":
        cmd = tail
        if a.cmd:
            ap.error("launch takes the command after -- (got %r before it)" % a.cmd)
        if not cmd:
            ap.error("launch needs a command after --")
        try:
            pid = launch(a.jobdir, cmd, commit=a.commit, scripts=a.script)
        except (AlreadyUsed, NotVerified) as exc:
            print(json.dumps({"jobdir": a.jobdir, "error": str(exc)}))
            return 1
        print(json.dumps({"jobdir": a.jobdir, "pid": pid}))
        return 0
    kw = dict(stall=a.stall, start_timeout=a.start_timeout, progress=a.progress, done=a.done, out=a.out)
    if a.jobdir is None and (a.pid is None or a.log is None):
        ap.error("check needs JOBDIR, or --pid and --log")

    def once():
        return check_dir(a.jobdir, **kw) if a.jobdir else judge(a.pid, a.log, **kw)

    state, facts = once()
    if a.wait_start is not None:
        t_end = time.time() + a.wait_start
        while state == SUBMITTED and time.time() < t_end:
            time.sleep(min(1.0, max(0.05, t_end - time.time())))
            state, facts = once()
        if state in (STARTED, RUNNING):                    # watch it a little longer: a crash right after the mark
            t_g = time.time() + a.grace
            while time.time() < t_g and state in (STARTED, RUNNING):
                time.sleep(min(1.0, max(0.05, t_g - time.time())))
                state, facts = once()
        print(json.dumps({"state": state, "wait_start": a.wait_start, **facts}))
        return 0 if state in STARTED_OK else 1
    print(json.dumps({"state": state, **facts}))
    return 0 if state in OK else 1


if __name__ == "__main__":
    sys.exit(main())
