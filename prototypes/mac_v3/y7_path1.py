"""#145 F 7367523959 (decision (b) on 7367509229): Y7's configuration on path (i) -- S1V3 (prototypes.mac_v3.s1v3, the
transport Transport3, where MA of #531 lives) on V-2's periodic grid -- for the transient-growth check of MA. The same
configuration as stage1.y7_run (path (ii), S1Box on Grid3): N = 64, the heavy band x in [8 h, 24 h), the base flow
U = (1, 0), the perturbations L / S of eprime.y7_fields, dt = dt_h h (0.25), 1024 steps, inviscid (mu = 0), the
energy ratio r = E'(t) / E'(0) in the unperturbed run's dual masses. Both grids keep u[i, j] at (i h, (j + 1/2) h)
and v[i, j] at ((i + 1/2) h, j h), periodic, the dual masses the arithmetic mean of the two cells (checked by the
tests). The scheme (form, carry, transport) is set by the caller's contexts (default_ka, default_form, merged_transport);
the record has the same keys as stage1.y7_run's. Path (ii) (grid3) is not changed.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

from prototypes.mac_v3.stage1 import TOL, _count_unconverged, _status_of, _transport_min


def y7_path1_run(ratio=1e3, ic="L", n=64, steps=1024, tol=TOL, dt_h=0.25):
    from prototypes.mac_v2.tp import TwoPhaseGrid
    from prototypes.mac_v3.eprime import band_fraction, eprime, y7_fields
    from prototypes.mac_v3.s1v3 import S1V3

    t0 = time.time()
    g = TwoPhaseGrid(n, "periodic", rho=(1.0, 1.0 / ratio), mu=(0.0, 0.0))
    fU = band_fraction(n)
    fS = fU.copy()
    uU, vU = np.ones((n, n)), np.zeros((n, n))
    uS, vS = y7_fields(n, ic)
    IU, IS = S1V3(g, tol=tol, uref=1.0), S1V3(g, tol=tol, uref=1.0)
    dt = dt_h / n
    mu_, mv = g.face_mass(fU)
    e0 = eprime(uS - uU, vS - vU, mu_, mv)
    r, status, blew = [1.0], "DONE", None
    mx0 = float(max(np.abs(uS - uU).max(), np.abs(vS - vU).max()))
    rmax_inf, mom, dev = 1.0, 0.0, 0.0
    wctx = warnings.catch_warnings(record=True)
    ws = wctx.__enter__()
    warnings.simplefilter("always")
    try:
        for s_ in range(steps):
            fU, uU, vU = IU.step(fU, uU, vU, s_ * dt, dt)
            fS, uS, vS = IS.step(fS, uS, vS, s_ * dt, dt)
            mu_, mv = g.face_mass(fU)
            r.append(eprime(uS - uU, vS - vU, mu_, mv) / e0)
            rmax_inf = max(rmax_inf, float(max(np.abs(uS - uU).max(), np.abs(vS - vU).max())) / mx0)
            mS, mvS = g.face_mass(fS)
            mom = max(mom, abs(float((mS * uS).sum() - (mu_ * uU).sum())), abs(float((mvS * vS).sum() - (mv * vU).sum())))
            dev = max(dev, float(max(np.abs(uU - 1.0).max(), np.abs(vU).max())))
            st = _status_of(uS, vS, 1.0, fS, (1.0, 1.0 / ratio)) or _status_of(uU, vU, 1.0, fU, (1.0, 1.0 / ratio))
            if st:
                status, blew = st, "at step %d" % (s_ + 1)
                break
    except RuntimeError as exc:
        status, blew = "UNCONVERGED", repr(exc)[:150]
    finally:
        wctx.__exit__(None, None, None)
    unconv = _count_unconverged(ws)
    if unconv and status == "DONE":
        status = "UNCONVERGED"
    r = np.array(r)
    per = steps // 4
    P = [float(r[1 + k * per: 1 + (k + 1) * per].max()) if r.size > 1 + k * per else None for k in range(4)]
    mmU, wmU = _transport_min(IU)
    mmS, wmS = _transport_min(IS)
    return {"row": "Y7", "path": "i", "unconverged": unconv, "ratio": ratio, "ic": ic, "n": n, "dt": dt,
            "steps_planned": steps, "steps": int(r.size - 1), "status": status, "blew": blew, "E0": e0, "r": r.tolist(),
            "r_max": float(r.max()), "t_r_max": float(int(np.argmax(r)) * dt), "r_step1": float(r[1]) if r.size > 1 else None,
            "P": P, "r_end": float(r[-1]), "inf_ratio_max": rmax_inf, "momentum_diff_max": mom, "unperturbed_dev_max": dev,
            "margin_min": min(x for x in (mmU, mmS) if x is not None) if (mmU is not None or mmS is not None) else None,
            "W_min": min(x for x in (wmU, wmS) if x is not None) if (wmU is not None or wmS is not None) else None,
            "seconds": time.time() - t0}
