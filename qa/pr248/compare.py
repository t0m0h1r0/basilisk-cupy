import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
assert sorted(a.files) == sorted(b.files)
bad = 0
for k in sorted(a.files):
    d = float(np.nanmax(np.abs(a[k] - b[k]))) if a[k].shape == b[k].shape else float("inf")
    if d != 0.0 or not np.array_equal(a[k], b[k]):
        bad += 1; print("DIFF", k, d)
print("arrays compared:", len(a.files), "not bit-identical:", bad)
