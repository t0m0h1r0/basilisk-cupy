# Pinned dependencies with hashes (#307)

The research environment, pinned (every package, direct and indirect) to the versions the tests ran with, with the
sha256 of every published file of each version, so that `pip install --require-hashes` installs nothing unhashed.

| file | contents | install |
| --- | --- | --- |
| `cpu.lock` | numpy, PyYAML (the library), SciPy (design checks and prototypes; the library does not use it), matplotlib (figures), pytest, pytest-xdist, sympy (tests), setuptools (the build backend) and their dependencies | `pip install --require-hashes -r requirements/cpu.lock` |
| `gpu.lock` | **self-contained**: everything of `cpu.lock` plus CuPy for CUDA 13 (`cupy-cuda13x`) and its dependency | `pip install --require-hashes -r requirements/gpu.lock` |

- The package itself is not installed from the lock (a local path has no hash): run with `PYTHONPATH=.` from the
  repository root (the tests do), or install it after the lock without network or build isolation:
  `pip install --no-deps --no-build-isolation --no-index -e .[dev]` (`.[gpu,dev]` on GPU). setuptools is pinned in
  both locks for this step (the venv of Python 3.13 has none).
- One lock per environment: `gpu.lock` includes `cpu.in` (`-r cpu.in`), so the GPU environment needs only it.
- Python 3.13 (the version the locks were made and checked with).
- To update: change the pins in `cpu.in` / `gpu.in` and regenerate with the `pip-compile` command written at the top of
  each `.in` (pip-tools 7.7), then check that a fresh environment built from the locks alone passes the tests.
- Checked (2026-11-30): a fresh virtual environment from `cpu.lock` alone has exactly the packages and versions of the
  tested environment (`pip check` clean) and passes `tests/test_r0_eval_judge.py`, `test_r0_eval_seeded.py`,
  `test_r0_264_verify.py`, `test_r0_178_scan.py`, `test_centered_ns.py`, `test_boundary_and_operators.py`,
  `test_conserving.py`, `test_face_divergence.py` (274 tests, CPU); with `gpu.lock` added, `tests/test_gpu_kernels.py`
  passes (63 tests, one GPU).
- Checked again (2026-11-30, PR #313 E's Major 1・2): fresh venvs from `cpu.lock` alone and from `gpu.lock` alone,
  each followed by the editable install above (`[dev]`, `[gpu,dev]`): `pip check` clean, the same 274 CPU tests and
  63 GPU tests pass.
- Checked (2026-12-14, SciPy 1.18.1 added): regenerating both locks from the unchanged `.in` files first gave the
  committed locks byte for byte (pip-tools 7.7.0, run inside `requirements/`); with `scipy==1.18.1` added, the only
  change is SciPy's entry in both locks. A fresh venv from `cpu.lock` alone plus the editable install: `pip check`
  clean, SciPy 1.18.1, and the eight test files above plus `test_mac_v3_band_c1.py` / `test_mac_v3_band_c2.py`
  (they use SciPy) pass (307 tests, CPU). `gpu.lock` was regenerated but not installed (no GPU run).
