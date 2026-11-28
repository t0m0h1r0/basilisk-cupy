"""監修 #206 の 2：性能に効く要因（測るだけ。暫定値）。GPU。
usage: PYTHONPATH=. python audit/gpu206/perf.py time|sync CASE N VARIANT     VARIANT: default | d1 | cand"""
import collections, linecache, re, sys, time, warnings
import numpy as np
import cupy as cp
warnings.filterwarnings("ignore")
sys.path.insert(0, "audit/gpu206")
import eq

mode, case, N, var = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
eq.CAND = {"default": {}, "d1": dict(conserving_consistent=True),
           "cand": dict(conserving_consistent=True, conserving_slope_limit=3.0)}[var]
ns, tp, t_end, _ = eq.build(case, N, "cupy", var != "default")
for _ in range(5):
    ns.step()

if mode == "time":
    cp.cuda.Device().synchronize()
    it = collections.defaultdict(int)
    t0 = time.perf_counter()
    K = 30
    for _ in range(K):
        ns.step()
        it["p"] += ns.mgp.i
        it["pf"] += ns.mgpf.i
        it["visc"] += ns.mgu.i
    cp.cuda.Device().synchronize()
    el = (time.perf_counter() - t0) / K
    print("%-6s N=%d %-7s  %.2f ms/step  iters/step p %.1f pf %.1f visc %.1f  pool %.0f MB (%.0f B/cell)"
          % (case, N, var, 1e3 * el, it["p"] / K, it["pf"] / K, it["visc"] / K,
             cp.get_default_memory_pool().total_bytes() / 1e6, cp.get_default_memory_pool().total_bytes() / N ** 2))
elif mode == "sync":
    PAT = re.compile(r"\b(float|int|bool)\(|\.item\(|\.get\(\)|to_float|to_numpy|asnumpy|\bif\b.*xp\.(any|all)")
    hits = collections.Counter()

    def tracer(frame, event, arg):
        fn = frame.f_code.co_filename
        if "basilisk_cupy" not in fn or "site-packages" in fn:
            return None

        def local(fr, ev, a):
            if ev == "line":
                line = linecache.getline(fn, fr.f_lineno)
                if PAT.search(line):
                    hits[(fn.split("basilisk_cupy/")[-1], fr.f_lineno, line.strip()[:110])] += 1
            return local

        return local

    K = 3
    sys.settrace(tracer)
    for _ in range(K):
        ns.step()
    sys.settrace(None)
    for (f, ln, s), n in sorted(hits.items()):
        print("%6.1f/step  %s:%d  %s" % (n / K, f, ln, s))

if mode == "curv":       # share of the step spent in curvature() (synchronised around each call: an upper estimate)
    import basilisk_cupy.interface.curvature as C
    import basilisk_cupy.interface.two_phase as T
    orig, acc, cells = C.curvature, [0.0, 0], {}

    def timed(*a, **k):
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        st = {}
        k["stats"] = st
        r = orig(*a, **k)
        cp.cuda.Device().synchronize()
        acc[0] += time.perf_counter() - t0
        acc[1] += 1
        cells.update(st)
        return r

    C.curvature = timed
    if hasattr(T, "curvature"):
        T.curvature = timed
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        ns.step()
    cp.cuda.Device().synchronize()
    el = (time.perf_counter() - t0) / 10
    print("%-6s N=%d %-7s  step %.2f ms, curvature %.2f ms/step (%d calls)  cells: heights %s, host fits %s, host averages %s"
          % (case, N, var, 1e3 * el, 1e2 * acc[0], acc[1], cells.get("h"), cells.get("f"), cells.get("a")))
