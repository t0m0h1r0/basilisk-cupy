import sys, math, numpy as np
exec(open(sys.argv[0].replace("y013.py", "c1.py")).read())
from concurrent.futures import ProcessPoolExecutor
from cases.r0_shear import MU, Shear
from prototypes.mac_v3.s1v3 import S1V3
from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
from prototypes.mac_v3.y5 import exact
def run(job):
    mode, U, ratio, steps = job
    n = 32; ex = Shear(n=(1,2), U=U)
    g = TwoPhaseGridV3(n, "periodic", rho=(ratio, 1.0), mu=MU, shear="area")
    f = np.asarray(ex.fraction_cells(n, 0.0), float); u, v = exact(ex, n, 0.0)
    dt = 0.125/n
    I = S1V3(g, tol=1e-10, uref=1.0); T = make(g, mode); I.T = T
    T.stats = {"coef":0.0,"thmin":1.0,"xi":0.0,"d":0.0}
    err = ""
    try:
        for k in range(steps): f, u, v = I.step(f, u, v, k*dt, dt)
    except Exception as e:
        err = type(e).__name__
    return job, T.stats, float(max(np.abs(u).max(), np.abs(v).max())), err
if __name__ == "__main__":
    jobs = [(m,U,r,40) for m in ("c1","full") for U in ((0.0,0.0),(0.5,0.3)) for r in (1000.0, 1.0e6)]
    with ProcessPoolExecutor(8) as ex_:
        for j, s, um, err in ex_.map(run, jobs):
            print(j, "max |u*-Tseq|/max|xi| = %.3g"%s["coef"], "theta_min %.2e"%s["thmin"], "|u|max %.3g"%um, err)
