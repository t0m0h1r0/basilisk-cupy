"""#240 V0-2 / V0-2p readings from the fields (design/240 section 4: size, (0), (i), (ii), (iii); mean, max, and for
the box the max per distance from the wall). u = the x component (as #233) for the box; for the periodic box both
components, relative to max|u|."""
import json
import sys

import numpy as np

CF = (0.5, 0.25, 0.125, 1.0 / 64)


def load(path):
    R = json.load(open(path))
    return {(r["mode"], r.get("nu"), r["n"], round(r["cfl"], 6)): r for r in R if "u" in r}


def fld(r, comp):
    u = np.array(r["u"])
    return u if comp is None else u[comp]


def dist_max(d):
    n = d.shape[-1]
    i = np.arange(n)
    w = np.minimum.outer(np.minimum(i, n - 1 - i), np.minimum(i, n - 1 - i))
    return {str(k): float(d[w == k].max()) for k in range(4)} | {">=4": float(d[w >= 4].max())}


def readings(path, kind):
    D = load(path)
    comp = 0 if kind == "cavity" else None
    out = {}
    modes = sorted({k[0] for k in D})
    nus = sorted({k[1] for k in D})
    for mode in modes:
        for nu in nus:
            size = {}
            for n in (32, 64):
                ref = D.get((mode, nu, n, round(CF[-1], 6)))
                if ref is None:
                    continue
                scale = 1.0 if kind == "cavity" else float(np.abs(fld(ref, None)).max())
                for c in CF[:3]:
                    r = D.get((mode, nu, n, round(c, 6)))
                    if r is None:
                        continue
                    d = np.abs(fld(r, comp) - fld(ref, comp)) / scale
                    dd = d if kind == "cavity" else d.max(axis=0)
                    size[(n, c)] = {"mean": float(d.mean()), "max": float(d.max()),
                                    "by_wall_distance": dist_max(dd) if kind == "cavity" else None}
            if not size:
                continue
            res = {"size": {"%d|%g" % k: v for k, v in size.items()}}
            for q in ("mean", "max"):
                res["(i) " + q] = {n: [size[(n, a)][q] / size[(n, b)][q] for a, b in ((0.5, 0.25), (0.25, 0.125))
                                       if (n, a) in size and (n, b) in size] for n in (32, 64)}
                res["(iii) " + q] = [size[(32, c)][q] / size[(64, c)][q] for c in CF[:3]
                                     if (32, c) in size and (64, c) in size]
            if kind == "cavity":
                res["(iii) max wall>=4"] = [size[(32, c)]["by_wall_distance"][">=4"] / size[(64, c)]["by_wall_distance"][">=4"]
                                            for c in CF[:3] if (32, c) in size and (64, c) in size]
            # (ii) dt fixed: d(dt = 1/128, 1/256): N = 32 CFL 0.25 / 0.125, N = 64 CFL 0.5 / 0.25
            pairs = {32: (0.25, 0.125), 64: (0.5, 0.25)}
            dd = {}
            for n, (a, b) in pairs.items():
                ra, rb = D.get((mode, nu, n, a)), D.get((mode, nu, n, b))
                if ra and rb:
                    scale = 1.0 if kind == "cavity" else float(np.abs(fld(rb, None)).max())
                    d = np.abs(fld(ra, comp) - fld(rb, comp)) / scale
                    dd[n] = {"mean": float(d.mean()), "max": float(d.max())}
            if len(dd) == 2:
                res["(ii) mean"] = dd[32]["mean"] / dd[64]["mean"]
                res["(ii) max"] = dd[32]["max"] / dd[64]["max"]
                res["(ii) d"] = dd
            out["%s|nu=%s" % (mode, nu)] = res
    # (0): coupled against current, same CFL
    zero = {}
    for (mode, nu, n, c), r in D.items():
        if mode == "current":
            o = D.get(("coupled" if kind == "cavity" else "plain", nu, n, c))
            if o:
                zero["%d|%g" % (n, c)] = float(np.abs(fld(o, comp) - fld(r, comp)).max())
    out["(0) coupled - current max"] = zero
    return out


if __name__ == "__main__":
    kind = sys.argv[2] if len(sys.argv) > 2 else "cavity"
    out = readings(sys.argv[1], kind)
    print(json.dumps(out, indent=1, default=float))
