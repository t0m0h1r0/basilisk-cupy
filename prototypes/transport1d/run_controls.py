"""#640 A-1: run the two controls (K-a, K-b) on the base and write the record (JSON). Measured only: the slopes in the
record are the plain log2 ratios of successive N (information); the order WORDS are E's reading tool's (E-1).
Usage: OMP_NUM_THREADS=1 python -m prototypes.transport1d.run_controls <out.json>"""
import hashlib, json, math, os, sys

import numpy as np

from prototypes.transport1d import base as B
from prototypes.transport1d.methods import Upwind1, Central2

NS = (32, 64, 128, 256)
CFL = 0.4
PHASES = (0.0, 1.0 / 3.0, 2.0 / 3.0)
RATIOS = (1, 10, 1000)
T_END = 1.0
MEASURE = (0.25, 0.5, 1.0)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(out):
    here = os.path.dirname(os.path.abspath(__file__))
    rec = {"spec": "#640 A-1 (B 7734054305); controls of E 7732213557 sec. 4 (K-a, K-b); measured, not read",
           "settings": {"N": NS, "CFL": CFL, "dt_factors": [1, 0.5, 0.25, 0.125], "phases": PHASES, "ratios": RATIOS,
                        "t_end": T_END, "measure": MEASURE, "U": B.U},
           "code_sha256": {f: sha(os.path.join(here, f)) for f in ("base.py", "methods.py", "run_controls.py")},
           "smooth": [], "band": []}
    for meth in (Upwind1(), Central2()):
        for ratio in RATIOS:
            for phase in PHASES:
                for N in NS:
                    h = 1.0 / N
                    runs = [B.run(meth, "smooth", ratio, N, CFL * h * f, phase, T_END, MEASURE) for f in (1, 0.5, 0.25, 0.125)]
                    sep = B.separate(runs[-3:])   # the last three; all four runs' errors stay in the record (E #647 needs 4)
                    for r in runs:
                        r.pop("Q_end")
                    rec["smooth"].append({"method": meth.name, "ratio": ratio, "phase": phase, "N": N, "runs": runs, "separate": sep})
            # band: two periods, the finest dt only for the crossings (and all three for the drift record)
            for phase in PHASES:
                for N in NS:
                    h = 1.0 / N
                    r = B.run(meth, "band", ratio, N, CFL * h * 0.25, phase, 2 * T_END, (0.5, 1.0, 1.5, 2.0))
                    r.pop("Q_end")
                    r["crossings"].pop("list")
                    rec["band"].append(r)
    # information only: log2 ratios of the space error e_s (Linf) over successive N, per (method, ratio, phase)
    info = []
    for meth in (Upwind1(), Central2()):
        for ratio in RATIOS:
            for phase in PHASES:
                es = [(s["separate"]["e_s"] or {}).get("Linf") for s in rec["smooth"] if s["method"] == meth.name and s["ratio"] == ratio and s["phase"] == phase]
                info.append({"method": meth.name, "ratio": ratio, "phase": phase, "component": "rho phi", "e_s_Linf": es,
                             "log2_ratios": [math.log2(es[i] / es[i + 1]) if es[i] and es[i + 1] else None for i in range(len(es) - 1)]})
    rec["info_slopes"] = info
    json.dump(rec, open(out, "w"), ensure_ascii=False, separators=(",", ":"), default=float)


if __name__ == "__main__":
    main(sys.argv[1])
