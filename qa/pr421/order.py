import sys, math, numpy as np
exec(open(sys.argv[0].replace("order.py", "c1.py")).read())
from concurrent.futures import ProcessPoolExecutor
from prototypes.mac_v3.s1v3 import S1V3
from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
TEND = 0.1                                   # E's own configuration (not the registered Y0-11)
def init(n):
    h = 1.0/n; xn = np.arange(n)*h; X, Y = np.meshgrid(xn, xn, indexing="ij")
    psi = 0.08*np.sin(2*math.pi*X)*np.sin(4*math.pi*Y+0.7) + 0.05*np.cos(4*math.pi*X+0.3)*np.cos(2*math.pi*Y)
    return (np.roll(psi,-1,1)-psi)/h + 0.4, -(np.roll(psi,-1,0)-psi)/h - 0.25
def band(n):
    from basilisk_cupy.interface.geometry import rectangle_fraction
    h = 1.0/n; c = (np.arange(n)+0.5)*h; X, Y = np.meshgrid(c, c, indexing="ij")
    s = 8                                    # sub-cells: only a fraction field, density ratio 1
    off = (np.arange(s)+0.5)/s*h - 0.5*h
    return sum(((((X+a) + 2*(Y+b)) % 1.0) < 0.5).astype(float) for a in off for b in off)/s**2
def run(job):
    mode, f_kind, steps = job
    n = 32; dt = TEND/steps; u, v = init(n)
    g = TwoPhaseGridV3(n, "periodic", rho=(1.0,1.0), mu=(0.01,0.01), shear="area")
    f = np.ones((n,n)) if f_kind == "single" else band(n)
    I = S1V3(g, tol=1e-12, uref=1.0); I.T = make(g, mode)
    for k in range(steps): f, u, v = I.step(f, u, v, k*dt, dt)
    return job, (u, v)
S = (8,16,32,64,128)
if __name__ == "__main__":
    cases = [(m, k) for m in ("seq","c1") for k in ("single","band")]
    with ProcessPoolExecutor(10) as ex:
        res = dict(ex.map(run, [c+(s,) for c in cases for s in S]))
    for c in cases:
        d = [max(np.abs(res[c+(a,)][0]-res[c+(b,)][0]).max(), np.abs(res[c+(a,)][1]-res[c+(b,)][1]).max()) for a,b in zip(S,S[1:])]
        print(c, "diffs", " ".join("%.2e"%x for x in d), "orders", " ".join("%.2f"%math.log2(a/b) for a,b in zip(d,d[1:])))
