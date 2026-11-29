"""C audit of PR #292: intervention test of H-g. Force the height axis of `position` to x (no tie switching) and repeat
the seeded run. usage: axis.py static | FORM N OFFSET OUT [orig]"""
import inspect, json, math, sys, warnings
warnings.filterwarnings("ignore")
import importlib
H = importlib.import_module("basilisk_cupy.interface.heights")
two_phase = importlib.import_module("basilisk_cupy.interface.two_phase")

def force_x():
    src = inspect.getsource(H.position)
    old = "first_x = ~(xp.abs(nx_) < xp.abs(ny_))"
    assert old in src
    ns = {}
    exec(src.replace(old, "first_x = xp.ones_like(nx_, dtype=bool)"), H.__dict__, ns)
    H.position = two_phase.position = ns["position"]

if sys.argv[1] == "static":
    force_x()
    sys.path.insert(0, "design/checks")
    import importlib
    K = importlib.import_module("178_position_kink")
    for th, off in ((45.0, 8.0), (45.0, 8.49), (45.0, 3.44), (45.0, 8.25), (26.565, 4.0), (26.565, 4.5)):
        print("forced x: theta %g offset %g K = %.3f" % (th, off, K.kink(32, off, th)["K"]))
else:
    form, n, off, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    if len(sys.argv) < 6:
        force_x()
    from cases import r0_178_p as P
    r = P.run(form, eps=1e-12, n=n, offset=off)
    json.dump({k: r.get(k) for k in ("form", "n", "offset_cells", "sigma", "verdict", "envelope", "usable", "failed",
                                       "sigma_linear_range")}, open(out, "w"))
    print(form, n, off, "orig" if len(sys.argv) > 5 else "forced-x", r["verdict"], r["sigma"], "m20 %.2e" % r["envelope"][-1], r["usable"])
