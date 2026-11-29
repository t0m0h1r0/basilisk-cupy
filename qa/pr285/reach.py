"""E (QA) of PR #285 (458e105): does the configuration's viscous coarse density reach EVERY viscous solve the evaluation
runs? Every quick job of every row (one per distinct case function and settings) for r0-min, r0, and a custom harmonic +
min. cwd = tree."""
import collections, json, multiprocessing as mp, os, sys
sys.path.insert(0, ".")
def one(a):
    spec, key, conf, fn, kw = a
    import basilisk_cupy.linear.viscosity as lv
    from cases.r0_eval import run_one
    used = collections.Counter(); orig = lv.ViscosityProblem.__init__
    def init(self, *x, **k):
        orig(self, *x, **k); used[self.rho_coarsening] += 1
    lv.ViscosityProblem.__init__ = init
    out = run_one(conf, fn, kw)
    return spec, fn, key, dict(used), bool(out.get("error"))
if __name__ == "__main__":
    from cases import r0_eval as ev
    jobs = []
    for spec in ("r0-min", "r0", {"conserving": True, "fixes": True, "project_start": True, "viscosity_mean": "harmonic", "viscous_rho_coarsening": "min"}):
        conf = ev.check_config(ev.config(spec)); name = spec if isinstance(spec, str) else "harmonic+min"
        seen = {}
        for r, f in ev.ROWS.items():
            if not f: continue
            for key, c, fn, kw in f(conf, True):
                if c.get("name") != conf.get("name"): continue
                sig = (fn, tuple(sorted((k, str(v)) for k, v in kw.items() if k not in ("offset", "off", "seed", "dx", "dy"))))
                seen.setdefault(sig, (name, key, c, fn, kw))
        jobs += list(seen.values())
    with mp.get_context("spawn").Pool(12) as p: res = p.map(one, jobs, chunksize=1)
    agg = collections.defaultdict(lambda: [0, collections.Counter(), 0])
    for spec, fn, key, used, err in res:
        a = agg[(spec, fn)]; a[0] += 1; a[1].update(used); a[2] += err
    for (spec, fn), (n, used, err) in sorted(agg.items()):
        print("%-13s %-22s jobs %3d | viscous problems by coarse density: %s%s" % (spec, fn, n, dict(used) or "none built", " | errors %d" % err if err else ""))
