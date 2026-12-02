"""#343 H1 (G6; F 12-02 08:54, D's PR #478 material 1): a DIAGNOSIS -- the long-time rows of KCp0 (K-Cp without the
limiter min(1, beta)): D's design/checks/343_h1_candidate2.py op_norm(1e3, 0.0, "KCp0", steps=4096) at PR #478's commit
aca4072e582d2a0e74f09328fee6e503a7977d51 (loaded from a checkout given on the command line), the same reading as D's (H5): density ratio 1e3, position 0,
C = HM.C3_ (0.25), the mass-weighted matrix norm's running maximum at 256, 1024, 4096 steps. Not a candidate added.
Word (fixed before the run): both the 1024- and 4096-step values <= 1.05 x the 256-step value -> "長い時間で増えない
（4096 ステップまで）"; otherwise -> "長い時間で増える（値を書く）"; a non-finite value -> "有界でない".
Recorded too: KCp (with the limiter) the same rows (PR #438's control: 1.1534 at all three).
Prediction (A's, weak; KCp stayed constant to 4096 steps in PR #438): "長い時間で増えない".
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys


def main(argv):
    checks, out = argv[0], argv[1]
    spec = importlib.util.spec_from_file_location("c2", os.path.join(checks, "343_h1_candidate2.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    res = {"diagnosis": True, "model_commit": "aca4072e582d2a0e74f09328fee6e503a7977d51", "C": M.HM.C3_, "n": M.HM.N3_}
    for s in ("KCp0", "KCp"):
        best, marks = M.op_norm(1e3, 0.0, s, steps=4096)
        res[s] = {str(k): v for k, v in marks.items()}
    m = res["KCp0"]
    vals = [m.get(str(k), float("inf")) for k in (256, 1024, 4096)]
    if not all(math.isfinite(v) for v in vals):
        w = "有界でない"
    elif vals[1] <= 1.05 * vals[0] and vals[2] <= 1.05 * vals[0]:
        w = "長い時間で増えない（4096 ステップまで）"
    else:
        w = "長い時間で増える（256・1024・4096：%.6g・%.6g・%.6g）" % tuple(vals)
    res["word"] = w
    json.dump(res, open(out, "w"), ensure_ascii=False)
    print("stage=done", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
