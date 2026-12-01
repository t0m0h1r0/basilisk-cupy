"""E: grid ratios N = 64 / 128 of the published V-1 errors at each dt (prototype from absolute_errors, current from F)."""
import json, collections
o = json.load(open("docs/figures/mac_v1_main_read.json")); A, F = o["absolute_errors"], o["F"]
for flow, c, nus, dts, ts, reg, q in (("mix", "C", ("0.01", "0.05"), ("1/512", "1/1024", "1/2048", "1/8192"), ("0.125", "0.25", "0.5"), "all", "L2"),
                                     ("box", "D", ("0.05", "0.18"), ("1/1024", "1/2048", "1/4096", "1/16384"), ("0.5", "1"), "interior", "max")):
    for nu in nus:
        for dt in dts:
            out = []
            for t in ts:
                a, b = (A.get("V1|%s|nu=%s|n=%d|dt=%s|t=%s" % (c, nu, n, dt, t)) for n in (64, 128))
                f = [F.get("%s|nu=%s|n=%d|dt=%s|t=%s" % (flow, nu, n, dt, t)) for n in (64, 128)]
                if a and b:
                    out.append("t=%s proto %.2f current %s" % (t, a[reg][q] / b[reg][q], "%.2f" % (f[0]["current"][q] / f[1]["current"][q]) if all(f) else "-"))
            print(flow, "nu", nu, "dt", dt, " | ".join(out))
