"""#640 stage 2b (NOT CCD: the C0 piecewise quadratic Galerkin COMPARISON model): the dt column (mtrun job dt2b; B
7773491469, E 7773471309). Per (record, phase, N): the point errors e_f at dt factors f = 1, 2, 4, 8 (c1 and c2 / f) at
the same points and time; the time order p_t = log2(|e_1 - e_2| / |e_2 - e_4|) and the same from (2, 4, 8) (max norm);
the extrapolated space error e_s = e_8 + (e_8 - e_4) / (2^p_t - 1) with p_t from (2, 4, 8) (the base.separate rule
on the finest triple); the extrapolation check |e_s(1,2,4 triple) - e_s(2,4,8 triple)| / |e_s|; the share of the time
error in the body's error |e_1 - e_s| / |e_1| (f = 1 is the body's step rule). Then E's reading tool on e_s(N) (Linf
and the lumped L2 over all points), the time gate of every run checked.
Usage: python -m prototypes.transport1d.s2b_dtread <record.json> ..."""
import json
import math
import sys

import numpy as np

from prototypes.g3_reading import spatial_order as so


def triple(e1, e2, e3):
    d12, d23 = np.abs(e1 - e2).max(), np.abs(e2 - e3).max()
    if d12 == 0 or d23 == 0:
        return None, None
    pt = math.log2(d12 / d23)
    return pt, e3 + (e3 - e2) / (2.0 ** pt - 1.0)


def read(path):
    R = json.load(open(path))
    out = {"file": path, "model": R["model"], "dtype": R["dtype"], "sha": R["files_sha256"], "groups": []}
    groups = {}
    for r in R["runs"]:
        f = round(0.05 / r["c1"])
        groups.setdefault((tuple(r["phase"]), r["N"]), {})[f] = r
    for (ph, N), g in sorted(groups.items()):
        fs = sorted(g)
        assert fs == [1, 2, 4, 8], (ph, N, fs)
        gate = all(g[f]["time_alignment"] == "OK" for f in fs)
        P = [g[f]["points"][0] for f in fs]
        assert all(p["x"] == P[0]["x"] for p in P), "the points differ between the dt levels"
        e = [np.array(p["e"]) for p in P]
        w = np.array(P[0]["wgt"])
        pt_a, es_a = triple(e[0], e[1], e[2])
        pt_b, es_b = triple(e[1], e[2], e[3])
        row = {"phase": ph, "N": N, "gate": gate, "p_t_124": pt_a, "p_t_248": pt_b,
               "Linf_f": [float(np.abs(x).max()) for x in e]}
        if es_b is not None:
            row["es_Linf"] = float(np.abs(es_b).max())
            row["es_L2"] = float(math.sqrt((w * es_b ** 2).sum() / w.sum()))
            row["time_share_f1"] = float(np.abs(e[0] - es_b).max() / max(np.abs(e[0]).max(), 1e-300))
            row["extrap_check"] = float(np.abs(es_a - es_b).max() / max(np.abs(es_b).max(), 1e-300)) if es_a is not None else None
        out["groups"].append(row)
    return out


def show(o):
    print("##", o["file"].split("/")[-1], o["model"], o["dtype"], {k: v[:8] for k, v in o["sha"].items()})
    by = {}
    for g in o["groups"]:
        by.setdefault(g["phase"], []).append(g)
    f2 = lambda v: "-" if v is None else "%.2f" % v
    for ph, rows in by.items():
        rows.sort(key=lambda g: g["N"])
        for g in rows:
            print("  phase %s N=%4d gate %s p_t(1,2,4) %s p_t(2,4,8) %s Linf f=1..8 %s | e_s Linf %.3e L2 %.3e | time share (f=1) %.3f | extrap check %s" % (
                ph, g["N"], g["gate"], f2(g["p_t_124"]), f2(g["p_t_248"]), " ".join("%.4e" % v for v in g["Linf_f"]),
                g.get("es_Linf", float("nan")), g.get("es_L2", float("nan")), g.get("time_share_f1", float("nan")),
                "-" if g.get("extrap_check") is None else "%.2e" % g["extrap_check"]))
        ns = [g["N"] for g in rows]
        gates = ["OK" if g["gate"] else "NG" for g in rows]
        for q in ("es_Linf", "es_L2", "Linf_f1"):
            es = [g["Linf_f"][0] if q == "Linf_f1" else g.get(q) for g in rows]
            if any(v is None for v in es):
                print("   %s: 外挿できない N がある" % q)
                continue
            w, why, o1, o2, _ = so.read_from_es(ns, es, time_ok=gates)
            print("   %-8s o1 %s o2 %s %s" % (q, f2(o1), f2(o2), w))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        show(read(p))
