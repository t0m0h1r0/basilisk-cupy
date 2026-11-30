# Pinned dependencies with hashes (#307)

The research environment, pinned (every package, direct and indirect) to the versions the tests ran with, with the
sha256 of every published file of each version, so that `pip install --require-hashes` installs nothing unhashed.

| file | contents | install |
| --- | --- | --- |
| `cpu.lock` | numpy, PyYAML (the library), matplotlib (figures), pytest, pytest-xdist, sympy (tests) and their dependencies | `pip install --require-hashes --no-deps -r requirements/cpu.lock` |
| `gpu.lock` | CuPy for CUDA 13 (`cupy-cuda13x`) and its dependency; numpy constrained to the CPU lock's | `pip install --require-hashes --no-deps -r requirements/cpu.lock -r requirements/gpu.lock` |

- The package itself is not installed from the lock (a local path has no hash): run with `PYTHONPATH=.` from the
  repository root (the tests do).
- Python 3.13 (the version the locks were made and checked with).
- To update: change the pins in `cpu.in` / `gpu.in` and regenerate with the `pip-compile` command written at the top of
  each `.in` (pip-tools 7.7), then check that a fresh environment built from the locks alone passes the tests.
- Checked (2026-11-30): a fresh virtual environment from `cpu.lock` alone has exactly the packages and versions of the
  tested environment (`pip check` clean) and passes `tests/test_r0_eval_judge.py`, `test_r0_eval_seeded.py`,
  `test_r0_264_verify.py`, `test_r0_178_scan.py`, `test_centered_ns.py`, `test_boundary_and_operators.py`,
  `test_conserving.py`, `test_face_divergence.py` (274 tests, CPU); with `gpu.lock` added, `tests/test_gpu_kernels.py`
  passes (63 tests, one GPU).
