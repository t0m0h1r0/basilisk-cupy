"""#310: tools/ops/job_state.py judges a job's state from its files and process (short real processes)."""

import importlib.util
import json
import os
import sys
import time

import pytest

_spec = importlib.util.spec_from_file_location(
    "job_state", os.path.join(os.path.dirname(__file__), "..", "tools", "ops", "job_state.py"))
J = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(J)
PY = sys.executable


def _wait_end(jobdir, timeout=20.0):
    t = time.time() + timeout
    while time.time() < t:
        if os.path.exists(os.path.join(jobdir, "exit")):
            return
        time.sleep(0.05)
    raise AssertionError("the job did not end")


def test_crash_at_start_is_failed_not_waiting(tmp_path):
    """The #291 case: the program stops at start-up with an error; the state is FAILED (not 'no result yet')."""
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "print('%d' % '2p')"])
    _wait_end(d)
    state, facts = J.check_dir(d)
    assert state == J.FAILED and facts["exit"] != 0 and facts["traceback_in_log"] and facts["alive"] is False


def test_normal_end_is_done_and_done_pattern(tmp_path):
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "print('run 1'); print('_overall INVALID')"])
    _wait_end(d)
    assert J.check_dir(d)[0] == J.DONE
    assert J.check_dir(d, done=r"^_overall")[0] == J.DONE
    assert J.check_dir(d, done=r"^ALL FINISHED")[0] == J.FAILED      # exit 0 without the done line


def test_submitted_started_running(tmp_path):
    d = str(tmp_path / "j")
    code = "import time, sys\ntime.sleep(1.0)\nprint('first', flush=True)\ntime.sleep(1.0)\n" \
           "print('second', flush=True)\ntime.sleep(30)"
    J.launch(d, [PY, "-c", code])
    try:
        assert J.check_dir(d)[0] == J.SUBMITTED                       # alive, no mark yet
        t = time.time() + 10
        while J.check_dir(d)[1]["marks"] < 1 and time.time() < t:
            time.sleep(0.05)
        assert J.check_dir(d)[0] == J.STARTED
        while J.check_dir(d)[1]["marks"] < 2 and time.time() < t:
            time.sleep(0.05)
        assert J.check_dir(d)[0] == J.RUNNING
        assert J.check_dir(d, stall=0.0)[0] == J.STALLED              # alive but no update for the stall time
    finally:
        os.killpg(int(open(os.path.join(d, "pid")).read()), 9)


def test_killed_without_status_is_failed(tmp_path):
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "import time; print('x', flush=True); time.sleep(30)"])
    pid = int(open(os.path.join(d, "pid")).read())
    time.sleep(0.3)
    os.killpg(pid, 9)
    t = time.time() + 10
    while J.alive(pid) and time.time() < t:
        time.sleep(0.05)
    state, facts = J.check_dir(d)
    assert state == J.FAILED and facts["exit"] is None


def test_no_first_mark_within_start_timeout_is_stalled(tmp_path):
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "import time; time.sleep(30)"])
    try:
        assert J.check_dir(d, start_timeout=60)[0] == J.SUBMITTED
        assert J.check_dir(d, start_timeout=0.0)[0] == J.STALLED
    finally:
        os.killpg(int(open(os.path.join(d, "pid")).read()), 9)


def test_no_pid_is_not_run(tmp_path):
    assert J.check_dir(str(tmp_path / "never"))[0] == J.NOT_RUN


def test_external_job_by_pid_and_log(tmp_path):
    """A job not launched by the tool: no exit status; a dead process is DONE only by the done pattern."""
    log = tmp_path / "x.log"
    log.write_text("run 1\nrun 2\nfinished\n")
    dead = 2 ** 22 + 12345                                            # no such process
    assert J.judge(dead, str(log))[0] == J.FAILED
    assert J.judge(dead, str(log), done=r"^finished$")[0] == J.DONE
    assert J.judge(os.getpid(), str(log), progress=r"^run")[0] == J.RUNNING


def test_out_file_counts_as_progress(tmp_path):
    log, out = tmp_path / "x.log", tmp_path / "x.json"
    log.write_text("a\nb\n")
    out.write_text("{}")
    old = time.time() - 3600
    os.utime(log, (old, old))
    assert J.judge(os.getpid(), str(log), stall=600)[0] == J.STALLED
    assert J.judge(os.getpid(), str(log), stall=600, out=str(out))[0] == J.RUNNING


def test_cli_exit_status_and_wait_start(tmp_path, capsys):
    d = str(tmp_path / "j")
    assert J.main(["launch", d, "--", PY, "-c", "import time; time.sleep(0.5); print('go', flush=True); "
                                                 "time.sleep(1)"]) == 0
    capsys.readouterr()
    assert J.main(["check", d, "--wait-start", "20", "--grace", "0.5"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] in (J.STARTED, J.DONE)
    _wait_end(d)
    assert J.main(["check", d]) == 0
    d2 = str(tmp_path / "k")
    J.main(["launch", d2, "--", PY, "-c", "raise SystemExit(3)"])
    _wait_end(d2)
    capsys.readouterr()
    assert J.main(["check", d2]) == 1
    assert json.loads(capsys.readouterr().out)["exit"] == 3
    with pytest.raises(SystemExit):
        J.main(["check"])


# --- PR #323 E's review -------------------------------------------------------------------------------------------------
def _kill(d):
    try:
        os.killpg(int(open(os.path.join(d, "pid")).read()), 9)
    except ProcessLookupError:
        pass


def test_a_used_job_directory_is_refused(tmp_path, capsys):
    """Major 1: one directory, one run. A second launch (the first done or still running) is refused."""
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "print('ALL DONE')"])
    _wait_end(d)
    with pytest.raises(J.AlreadyUsed):
        J.launch(d, [PY, "-c", "print('x')"])
    assert J.main(["launch", d, "--", PY, "-c", "print('x')"]) == 1
    assert "already holds a run" in json.loads(capsys.readouterr().out)["error"]
    assert open(os.path.join(d, "log")).read() == "ALL DONE\n"                # the old run kept as it was


def test_wait_start_times_out_as_failure(tmp_path, capsys):
    """Major 2: nothing printed within --wait-start: exit status 1 (not 0)."""
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "import time; time.sleep(30)"])
    try:
        capsys.readouterr()
        assert J.main(["check", d, "--wait-start", "1", "--start-timeout", "600"]) == 1
        assert json.loads(capsys.readouterr().out)["state"] == J.SUBMITTED
    finally:
        _kill(d)


def test_wait_start_catches_a_crash_after_the_first_line(tmp_path, capsys):
    """Major 2: one line, then an exception 2 s later: --wait-start with the grace sees FAILED (exit 1)."""
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "import time; print('loading', flush=True); time.sleep(2); raise RuntimeError('boom')"])
    capsys.readouterr()
    assert J.main(["check", d, "--wait-start", "30", "--grace", "6"]) == 1
    assert json.loads(capsys.readouterr().out)["state"] == J.FAILED


def test_traceback_in_a_live_job_is_errored(tmp_path, capsys):
    """Major 2: a thread's traceback in the log while the job lives: ERRORED (exit 1); its lines are not progress."""
    d = str(tmp_path / "j")
    code = ("import threading, time\nprint('stage=1', flush=True)\n"
            "threading.Thread(target=lambda: 1 / 0).start()\ntime.sleep(30)")
    J.launch(d, [PY, "-c", code])
    try:
        t = time.time() + 10
        while not J.check_dir(d)[1]["traceback_in_log"] and time.time() < t:
            time.sleep(0.05)
        state, facts = J.check_dir(d)
        assert state == J.ERRORED and facts["marks"] == 1                     # the traceback lines not counted
        capsys.readouterr()
        assert J.main(["check", d]) == 1
    finally:
        _kill(d)


def test_reused_pid_is_not_the_job(tmp_path):
    """Minor 1: a live process with the job's pid but another start time is not the job."""
    me = os.getpid()
    assert J.alive(me, J.start_ticks(me)) and not J.alive(me, J.start_ticks(me) + 1)
    d = tmp_path / "j"
    d.mkdir()
    (d / "log").write_text("a\nb\n")
    (d / "job.json").write_text(json.dumps({"pid": me, "pgid": 2 ** 22 + 7, "start_ticks": J.start_ticks(me) + 1,
                                            "launched": time.time()}))
    assert J.check_dir(str(d))[0] == J.FAILED                                 # gone without a status


def test_external_job_with_empty_log_stalls_after_start_timeout(tmp_path):
    """Minor 2: --pid / --log, empty log, alive: the start-up time counts from the process's own start."""
    log = tmp_path / "x.log"
    log.write_text("")
    assert J.judge(os.getpid(), str(log), start_timeout=1e9)[0] == J.SUBMITTED
    assert J.judge(os.getpid(), str(log), start_timeout=0.0)[0] == J.STALLED


def test_wrapper_killed_but_command_alive_is_not_failed(tmp_path):
    """Minor 3: the wrapper shell dies, the computing process lives on: still alive (not FAILED)."""
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "import time; print('x', flush=True); time.sleep(30)"])
    try:
        t = time.time() + 10
        while J.check_dir(d)[1]["marks"] < 1 and time.time() < t:
            time.sleep(0.05)
        os.kill(int(open(os.path.join(d, "pid")).read()), 9)                # only the shell
        time.sleep(0.3)
        state, facts = J.check_dir(d)
        assert facts["alive"] is True and state in (J.STARTED, J.RUNNING)
    finally:
        _kill(d)
    t = time.time() + 10
    while J.check_dir(d)[1]["alive"] and time.time() < t:
        time.sleep(0.05)
    assert J.check_dir(d)[0] == J.FAILED                                      # ended without a status


def test_exit_status_decides_even_with_children_left(tmp_path):
    """PR #323 E's Major 1 (2nd review): the command ended (status written) but a child is left: the status decides."""
    for code, want in (("1", J.FAILED), ("0", J.DONE)):
        d = str(tmp_path / ("j" + code))
        J.launch(d, ["/bin/sh", "-c", "sleep 30 & echo started; exit %s" % code])
        try:
            _wait_end(d)
            state, facts = J.check_dir(d)
            assert state == want and facts["exit"] == int(code) and facts["left_processes"] >= 1
        finally:
            _kill(d)


def test_plain_output_lines_are_progress(tmp_path):
    """PR #323 E's Minor 1 (2nd review): indented lines and lines starting with 'Error' are progress outside a
    traceback block; the block's own lines (header, frames, the exception line) are not."""
    log = tmp_path / "x.log"
    log.write_text("  step 1\nError norm 1e-3\nTraceback (most recent call last):\n  File \"a\", line 1\n"
                   "ZeroDivisionError: division by zero\n  step 2\n")
    _, facts = J.judge(os.getpid(), str(log))
    assert facts["marks"] == 3


# --- launch --commit / --script (#422, F's improvement: the approved commit and script are what runs) ---------------
import subprocess  # noqa: E402

_GIT = ["git", "-c", "user.name=t", "-c", "user.email=t", "-c", "commit.gpgsign=false"]


def _repo(tmp_path):
    """A small repository: commit c1 with run.py, then c2 (HEAD) with run.py and lib/b.py."""
    r = tmp_path / "repo"
    (r / "lib").mkdir(parents=True)
    subprocess.run(_GIT + ["init", "-q", str(r)], check=True)
    (r / "run.py").write_text("print('ran', flush=True)\n")
    subprocess.run(_GIT + ["-C", str(r), "add", "-A"], check=True)
    subprocess.run(_GIT + ["-C", str(r), "commit", "-qm", "c1"], check=True)
    c1 = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True).stdout.strip()
    (r / "lib" / "b.py").write_text("x = 1\n")
    subprocess.run(_GIT + ["-C", str(r), "add", "-A"], check=True)
    subprocess.run(_GIT + ["-C", str(r), "commit", "-qm", "c2"], check=True)
    c2 = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True).stdout.strip()
    return str(r), c1, c2


def test_verified_launch_starts_and_records(tmp_path):
    """Control: the scripts are in the commit, the head is the commit, no change: it starts and records them."""
    r, _, c2 = _repo(tmp_path)
    d = str(tmp_path / "j")
    J.launch(d, [PY, "run.py"], cwd=r, commit=c2, scripts=["run.py", "lib/b.py"])
    _wait_end(d)
    assert J.check_dir(d)[0] == J.DONE
    with open(os.path.join(d, "job.json")) as fh:
        v = json.load(fh)["verified"]
    assert v == {"commit": c2, "scripts": ["run.py", "lib/b.py"], "cwd": os.path.abspath(r)}


def test_verified_launch_from_a_subdirectory(tmp_path):
    """Paths are from the repository's top also when the working directory is below it."""
    r, _, c2 = _repo(tmp_path)
    d = str(tmp_path / "j")
    J.launch(d, [PY, "-c", "print(1)"], cwd=os.path.join(r, "lib"), commit=c2, scripts=["run.py", "lib/b.py"])
    _wait_end(d)
    assert J.check_dir(d)[0] == J.DONE


def _refused(tmp_path, d, cmd, **kw):
    with pytest.raises(J.NotVerified) as e:
        J.launch(d, cmd, **kw)
    assert not os.path.exists(d)                                     # nothing created, nothing started
    return str(e.value)


def test_script_not_in_commit_is_refused(tmp_path):
    """(i): the path is not in the commit (here: an untracked file at the right head)."""
    r, _, c2 = _repo(tmp_path)
    with open(os.path.join(r, "new.py"), "w") as fh:
        fh.write("print(1)\n")
    msg = _refused(tmp_path, str(tmp_path / "j"), [PY, "new.py"], cwd=r, commit=c2, scripts=["new.py"])
    assert "(i) new.py" in msg and "(ii)" not in msg and "(iii)" not in msg


def test_head_not_the_commit_is_refused(tmp_path):
    """(ii): the script is the same in both commits, but the working place is at c2, not the approved c1."""
    r, c1, _ = _repo(tmp_path)
    msg = _refused(tmp_path, str(tmp_path / "j"), [PY, "run.py"], cwd=r, commit=c1, scripts=["run.py"])
    assert "(ii)" in msg and "(i) " not in msg and "(iii)" not in msg


def test_changed_script_is_refused(tmp_path):
    """(iii): the head is the commit, but the script has an uncommitted change (also from a subdirectory)."""
    r, _, c2 = _repo(tmp_path)
    with open(os.path.join(r, "lib", "b.py"), "a") as fh:
        fh.write("x = 2\n")
    for cwd in (r, os.path.join(r, "lib")):
        msg = _refused(tmp_path, str(tmp_path / "j"), [PY, "-c", "1"], cwd=cwd, commit=c2, scripts=["lib/b.py"])
        assert "(iii) lib/b.py" in msg and "(i) " not in msg and "(ii)" not in msg


def test_bad_commit_or_no_script_is_refused(tmp_path):
    r, _, c2 = _repo(tmp_path)
    d = str(tmp_path / "j")
    assert "40-hex" in _refused(tmp_path, d, [PY, "-c", "1"], cwd=r, commit=c2[:12], scripts=["run.py"])
    assert "40-hex" in _refused(tmp_path, d, [PY, "-c", "1"], cwd=r, commit=None, scripts=["run.py"])
    assert "--script" in _refused(tmp_path, d, [PY, "-c", "1"], cwd=r, commit=c2, scripts=[])


def test_cli_commit_and_script(tmp_path, capsys, monkeypatch):
    """The command line passes --commit / --script through; a refusal is exit 1 with the reason, nothing created."""
    r, c1, c2 = _repo(tmp_path)
    monkeypatch.chdir(r)
    d = str(tmp_path / "j")
    assert J.main(["launch", d, "--commit", c1, "--script", "run.py", "--", PY, "run.py"]) == 1
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert "(ii)" in out["error"] and not os.path.exists(d)
    assert J.main(["launch", d, "--commit", c2, "--script", "run.py", "--script", "lib/b.py", "--", PY, "run.py"]) == 0
    _wait_end(d)
    with open(os.path.join(d, "job.json")) as fh:
        assert json.load(fh)["verified"]["scripts"] == ["run.py", "lib/b.py"]


def test_cli_command_only_after_double_dash(tmp_path, capsys):
    """A command without -- (or words between JOBDIR and --) is a wrong call (2), nothing created."""
    d = str(tmp_path / "j")
    for argv in (["launch", d, PY, "x.py"], ["launch", d, PY, "--", "x.py"]):
        with pytest.raises(SystemExit) as e:
            J.main(argv)
        assert e.value.code == 2 and not os.path.exists(d)


def test_every_script_is_checked(tmp_path):
    """E's Major 1 on #534: with several --script, (i) and (iii) hold for each (here the second one fails)."""
    r, _, c2 = _repo(tmp_path)
    with open(os.path.join(r, "new.py"), "w") as fh:
        fh.write("print(1)\n")
    msg = _refused(tmp_path, str(tmp_path / "j"), [PY, "-c", "1"], cwd=r, commit=c2, scripts=["run.py", "new.py"])
    assert "(i) new.py" in msg and "(i) run.py" not in msg
    os.remove(os.path.join(r, "new.py"))
    with open(os.path.join(r, "lib", "b.py"), "a") as fh:
        fh.write("x = 2\n")
    msg = _refused(tmp_path, str(tmp_path / "j"), [PY, "-c", "1"], cwd=r, commit=c2, scripts=["run.py", "lib/b.py"])
    assert "(iii) lib/b.py" in msg and "(iii) run.py" not in msg


def test_cli_command_may_contain_double_dash(tmp_path, capsys):
    """The command is everything after the FIRST --, so a -- inside the command is kept (passed to the program)."""
    d = str(tmp_path / "j")
    code = "import sys; print('ARGS', sys.argv[1:], flush=True)"
    assert J.main(["launch", d, "--", PY, "-c", code, "--", "x"]) == 0
    _wait_end(d)
    with open(os.path.join(d, "job.json")) as fh:
        assert json.load(fh)["cmd"] == [PY, "-c", code, "--", "x"]
    with open(os.path.join(d, "log")) as fh:
        assert "ARGS ['--', 'x']" in fh.read()


def test_commit_must_match_all_40_hex(tmp_path):
    """E's minors on #534: (ii) is the full 40-hex match (HEAD with only the last digit changed stops at (ii)); a
    41-digit or an upper-case commit is refused before any git call."""
    r, _, c2 = _repo(tmp_path)
    d = str(tmp_path / "j")
    near = c2[:39] + ("0" if c2[39] != "0" else "1")
    assert "(ii)" in _refused(tmp_path, d, [PY, "-c", "1"], cwd=r, commit=near, scripts=["run.py"])
    for bad in (c2 + "0", c2.upper()):
        if bad == c2:
            continue
        assert "40-hex" in _refused(tmp_path, d, [PY, "-c", "1"], cwd=r, commit=bad, scripts=["run.py"])


def test_launch_sets_one_thread_unless_given(tmp_path, monkeypatch):
    """B via F (2026-12-14): a launched job gets OMP / OPENBLAS / MKL = 1 when the caller did not set them; an explicit
    value is kept; job.json records what the job got."""
    prog = "import os; print(' '.join(os.environ.get(v, '-') for v in %r))" % (J.THREAD_VARS,)
    for var in J.THREAD_VARS:
        monkeypatch.delenv(var, raising=False)
    d = str(tmp_path / "j1")
    J.launch(d, [PY, "-c", prog])
    _wait_end(d)
    assert open(os.path.join(d, "log")).read().split() == ["1", "1", "1"]
    assert json.load(open(os.path.join(d, "job.json")))["threads"] == {v: "1" for v in J.THREAD_VARS}
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    d = str(tmp_path / "j2")
    J.launch(d, [PY, "-c", prog])
    _wait_end(d)
    assert open(os.path.join(d, "log")).read().split() == ["4", "1", "1"]
    assert "OMP_NUM_THREADS" not in os.environ or os.environ["OMP_NUM_THREADS"] == "4"   # the caller's env untouched


def test_conftest_sets_the_threads_in_the_test_process():
    """tests/conftest.py: every test process (one worker or a plain run) has the three variables set."""
    assert all(os.environ.get(v) for v in J.THREAD_VARS)
