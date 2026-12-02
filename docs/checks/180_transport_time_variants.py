"""C diagnostic for note 161 (#180): which term makes the O(dt) of S1's transport, single phase (f = 1), periodic,
Taylor-Green carried by U, nu = 0 or 0.01, path (i) (S1V3). Variants of the carried state fed to the transport T
(the advecting field stays U^h):
  V0 : as built (carried u^n)
  V1 : carried u~ = u^n + (dt/2) G_h, G_h = the NON-advective part of the predictor's increment, a = (u* - u~)/dt
  V2 : carried u~ = U^h (the full centred state: S1's literal form 'C2'), a = (u* - U^h)/dt
  V3 : carried u~ = u^n + (dt/2) acu   (the advective half step only; G left out), a = (u* - u~)/dt
combined with carry = donor or KA. Output: field-difference ratios r_k between dt, dt/2 (2 = first order, 4 = second)."""
import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from concurrent.futures import ProcessPoolExecutor

T, U = 0.25, (0.5, 0.3)

def run(a):
    var, carry, n, nu, k = a
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.advect3 import advect_rate_T
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y0 import _tg
    from prototypes.mac_v2.tp import GAMMA

    class V(S1V3):
        def step(self, f, u, v, t, dt):
            g, S = self.g, self.S
            kw = dict(uref=self.uref, explicit_force=self.explicit_force)
            acu, acv = advect_rate_T(g, f, u, v, carry=self.carry)
            fu, fv = self._Fs(t + 0.5 * dt, f, None)
            Uh, Vh, _ = S.solve(u + 0.5 * dt * acu, v + 0.5 * dt * acv, f, 0.5 * dt, fu, fv, **kw)
            if var == "V0":
                ut, vt = u, v
            elif var == "V1":
                ut = u + (Uh - u - 0.5 * dt * acu); vt = v + (Vh - v - 0.5 * dt * acv)   # u + (dt/2) G_h
            elif var == "V2":
                ut, vt = Uh, Vh
            elif var == "V3":
                ut, vt = u + 0.5 * dt * acu, v + 0.5 * dt * acv
            f1, us, vs = self.T.step(f, ut, vt, Uh, Vh, dt)
            au, av = (us - ut) / dt, (vs - vt) / dt
            gd = GAMMA * dt
            U1, V1, _ = S.solve(u + gd * au, v + gd * av, f1, gd, fu, fv, **kw)
            k1u, k1v = (U1 - u) / gd, (V1 - v) / gd
            U2, V2, _ = S.solve(u + (1 - GAMMA) * dt * k1u + gd * au, v + (1 - GAMMA) * dt * k1v + gd * av, f1, gd, fu, fv, **kw)
            return f1, U2, V2

    g = TwoPhaseGridV3(n, "periodic", rho=(1.0, 1.0), mu=(nu, nu), shear="area")
    I = V(g, tol=1e-12, uref=1.0, carry=carry)
    u, v = _tg(n, 0.0, nu, U)
    f = np.ones((n, n))
    dt = T / 2 ** k
    for s in range(int(round(T / dt))):
        f, u, v = I.step(f, u, v, s * dt, dt)
    ue, ve = _tg(n, T, nu, U)
    return a, (u, v), float(max(np.abs(u - ue).max(), np.abs(v - ve).max()))

if __name__ == "__main__":
    out = sys.argv[1]; n = int(sys.argv[2]); nu = float(sys.argv[3])
    ks = (4, 5, 6, 7, 8)
    jobs = [(var, carry, n, nu, k) for var in ("V0", "V1", "V2", "V3") for carry in ("donor", "KA") for k in ks]
    jobs.sort(key=lambda a: -a[4])
    res = {}
    with ProcessPoolExecutor(10) as ex:
        for a, uv, err in ex.map(run, jobs):
            res[a] = (uv, err); print("run", a, "%.3e" % err, flush=True)
    summary = {}
    for var in ("V0", "V1", "V2", "V3"):
        for carry in ("donor", "KA"):
            F = [res[(var, carry, n, nu, k)][0] for k in ks]
            d = [max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()) for a, b in zip(F, F[1:])]
            r = [d[i] / d[i + 1] for i in range(len(d) - 1)]
            summary["%s|%s" % (var, carry)] = {"d": d, "r": r, "err_finest": res[(var, carry, n, nu, ks[-1])][1]}
    json.dump(summary, open(out, "w"), indent=1)
    for k, v in summary.items():
        print(k, "r=", [round(x, 2) for x in v["r"]], "err(T/256)=%.2e" % v["err_finest"])
