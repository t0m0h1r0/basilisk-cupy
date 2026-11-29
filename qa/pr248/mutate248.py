"""Mutation test of PR #248's regression tests: remove one part of the optimisation (or of the reporting) at a time in a
COPY of the tree; tests/test_host_syncs.py must fail. Usage: python mutate248.py <tree> <scratch>"""
import os, shutil, subprocess, sys
C, W, T = "basilisk_cupy/interface/curvature.py", "basilisk_cupy/interface/cls.py", "basilisk_cupy/interface/two_phase.py"
M = [
    (C, "if n_todo == 0 and _DEVICE_RETURN:", "if False:", "curvature: device return removed"),
    (C, "if n_todo == 0 and _DEVICE_RETURN:", "if n_todo == 0 and _DEVICE_RETURN and to_numpy(c) is not None:", "curvature: one array transfer re-added"),
    (W, "if grid.is_uniform:\n        return float(min(grid.h))", "if False:\n        pass", "min_width: shortcut removed"),
    (T, "if xp is np:                    # NumPy", "if True:                    # NumPy", "floor: per-step sync restored (GPU)"),
    (T, 'ns.on("end_timestep", self._floor_flush)', "pass", "floor: periodic / event report removed"),
    (T, "weakref.finalize(self, _floor_left, self._floor_box)", "pass", "floor: report at collection / exit removed"),
    (T, "if at_event or (c.i + 1) % self.FLOOR_REPORT_EVERY == 0:", "if at_event:", "floor: every-K report removed"),
    (T, "if at_event or (c.i + 1) % self.FLOOR_REPORT_EVERY == 0:", "if (c.i + 1) % self.FLOOR_REPORT_EVERY == 0:", "floor: event report removed"),
    (T, "box[0] = below if box[0] is None else box[0] + below", "box[0] = below", "floor: count not accumulated"),
    (T, "if self._floor_box[0] is not None:\n            pending, self._floor_box[0] = self._floor_box[0], None\n            self._floor_report(int(pending))", "if False:\n            pass", "floor: report on read removed"),
    (T, "self._rho_floor_hits += hits", "self._rho_floor_hits = hits", "floor: total not summed"),
]
tree, scratch = sys.argv[1], sys.argv[2]
surv = 0
for i, (f, a, b, what) in enumerate(M):
    d = os.path.join(scratch, "k%02d" % i)
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("basilisk_cupy", "tests"):
        shutil.copytree(os.path.join(tree, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(tree, "pyproject.toml"), d)
    s = open(os.path.join(d, f)).read()
    if s.count(a) != 1:
        print("SKIP (count %d): %s" % (s.count(a), what)); continue
    open(os.path.join(d, f), "w").write(s.replace(a, b))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_host_syncs.py"], cwd=d,
                       env=dict(os.environ, PYTHONPATH=d, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True)
    surv += r.returncode == 0
    print("%-8s %-45s %s" % ("killed" if r.returncode else "SURVIVED", what, r.stdout.strip().splitlines()[-1]))
    shutil.rmtree(d)
print("survived %d of %d" % (surv, len(M)))
