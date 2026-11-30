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
