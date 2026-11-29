"""E (QA): mutation test of PR #274's regression test. Usage: python mutate.py <tree> <scratch> (a python with cupy
runs the GPU-marked tests too)."""
import os, shutil, subprocess, sys
V, C = "basilisk_cupy/linear/viscosity.py", "basilisk_cupy/time/basilisk_centered.py"
M = [
 (V, "out = part.copy() if out is None else array_module(fine).minimum(out, part)", "out = part.copy() if out is None else array_module(fine).maximum(out, part)", 0, "min -> max"),
 (V, "return 1.0 / restrict_cell(1.0 / fine)", "return restrict_cell(fine)", 0, "harmonic -> mean"),
 (V, "rhos.append(restrict_density(rhos[-1], self.rho_coarsening))", "rhos.append(restrict_cell(rhos[-1]))", 0, "coarse density ignores the option"),
 (V, "problem = ViscosityProblem.reuse(u, mu, rho, dt, rho_coarsening=rho_coarsening)", "problem = ViscosityProblem.reuse(u, mu, rho, dt)", 0, "viscosity() drops the option"),
 (V, "or old.rho_coarsening != rho_coarsening\n", "\n", 0, "reuse keeps the old coarsening (GPU path)"),
 (C, "tolerance=self.tolerance, rho_coarsening=self.viscous_rho_coarsening)", "tolerance=self.tolerance)", 1, "CenteredNS: 1st call drops the attribute"),
 (C, "tolerance=self.tolerance, rho_coarsening=self.viscous_rho_coarsening)", "tolerance=self.tolerance)", 2, "CenteredNS: 2nd call drops the attribute"),
 (C, "tolerance=self.tolerance, rho_coarsening=self.viscous_rho_coarsening)", "tolerance=self.tolerance)", 0, "CenteredNS: both calls drop the attribute"),
 (V, 'rho_coarsening: str = "mean") -> MGStats:', 'rho_coarsening: str = "min") -> MGStats:', 0, "viscosity(): default changed to min"),
 (V, "TOLERANCE = 1e-3", "TOLERANCE = 1e-3", -1, "(control)"),
]
tree, scratch = sys.argv[1], sys.argv[2]
for i, (f, a, b, which, what) in enumerate(M):
    d = os.path.join(scratch, "m%d" % i); shutil.rmtree(d, ignore_errors=True)
    for sub in ("basilisk_cupy", "tests", "cases", "docs"):
        shutil.copytree(os.path.join(tree, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(tree, "pyproject.toml"), d)
    s = open(os.path.join(d, f)).read()
    if which >= 0:
        n = s.count(a)
        if n == 0: print("SKIP %s" % what); continue
        if which == 0: s = s.replace(a, b)
        else:
            parts = s.split(a); s = a.join(parts[:which]) + b + a.join(parts[which:])
        open(os.path.join(d, f), "w").write(s)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_viscous_rho_coarsening.py", "tests/test_gpu_kernels.py", "-k", "viscos or rho_coarsening or restrict or r10 or face"],
                       cwd=d, env=dict(os.environ, PYTHONPATH=d, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"), capture_output=True, text=True, timeout=500)
    print("%-8s %-48s %s" % ("killed" if r.returncode else "SURVIVED", what, r.stdout.strip().splitlines()[-1][:60]), flush=True)
    shutil.rmtree(d)
