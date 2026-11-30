# E: PR 313 — the steps run (in an empty working directory; TREE = a checkout of the PR head)
python3 -m venv v1 && v1/bin/pip install --require-hashes --only-binary :all: -r $TREE/requirements/cpu.lock && v1/bin/pip check
# the deploy's next step for runtimes with extras (G-14): editable install without build isolation
v1/bin/pip install --no-deps --no-build-isolation --no-index -e "$TREE[dev]"      # fails: no setuptools
python3 -m venv v2 && v2/bin/pip install --require-hashes -r $TREE/requirements/cpu.lock && v2/bin/pip install --require-hashes -r $TREE/requirements/gpu.lock
