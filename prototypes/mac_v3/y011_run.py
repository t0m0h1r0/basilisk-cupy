"""#319 V-3: Y0-11 as a record row (F's record on PR #421: the gate dropped under beta; the current transport is
expected not to pass, ratio about 2). Runs y0.y011 on paths (i) and (ii) unchanged and writes the record."""

import json
import sys
import time

from prototypes.mac_v3.y0 import y011


def main(out):
    rec = {"row": "Y0-11", "role": "record row (F, PR #421): not a gate; the time-order rows of stage 1 are not read"}
    for path in ("i", "ii"):
        t0 = time.time()
        r = y011(path=path)
        r["seconds"] = time.time() - t0
        rec[path] = r
        print("path=%s pass=%s r=%s exact_ratio=%.3f" % (path, r["pass"], ["%.2f" % x for x in r["r"]],
                                                       r["error_exact"] / r["error_exact_no_advection"]), flush=True)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    print("stage=done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
