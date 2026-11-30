"""E: are the 1e-13 reruns bit-identical to the 1e-12 runs?  argv[1] = the output directory of qa/pr352 rerun.py."""
import glob, sys
import numpy as np
for a, b in (("K1a", "K5a"), ("K1b", "K5b")):
    for c in ("C", "D"):
        fs = sorted(glob.glob("%s/fields/%s_%s_*.npz" % (sys.argv[1], a, c)))
        same = 0
        for f in fs:
            x, y = np.load(f), np.load(f.replace("/%s_" % a, "/%s_" % b))
            same += all(np.array_equal(x[k], y[k]) for k in x.files)
        print(a, "vs", b, c, "pairs", len(fs), "bit-identical", same)
