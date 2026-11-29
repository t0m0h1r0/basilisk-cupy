"""Two-phase flows: VOF interface, variable density/viscosity, interfacial forces
(Basilisk ``two-phase.h`` / ``two-phase-generic.h``, ``iforce.h``, ``reduced.h``), 2-D.

Attached to a :class:`~basilisk_cupy.time.basilisk_centered.CenteredNS` through its stage hooks:

* ``vof``: geometric VOF advection of ``f`` with the projected face velocity
  (``vof_first=True``: at the start of the step with the previous ``dt``, Basilisk
  ``event vof (i++, first)``);
* ``properties``: ``alpha = 1/rho(f_face)``, ``rho(f)``, ``mu(f_face)`` with arithmetic averages
  of the (optionally vertex-filtered) volume fraction;
* ``acceleration``: interfacial forces ``alpha phi grad f`` (``iforce.h``) from potentials
  ``phi`` registered by modules such as reduced gravity ``phi = [rho] G . (x - Z)``
  (``reduced.h``) and surface tension ``phi = sigma kappa`` (``tension.h``, height-function
  curvature), with tension's explicit time-step bound ``sqrt(rho_m Delta^3 / (pi sigma))``.

The VOF scheme caps the CFL number at 1/2.

``conserving=True`` is Basilisk's ``navier-stokes/conserving.h`` (momentum-conserving VOF advection of the velocity):
the centred solver's advection is switched off (``stokes``), the step takes the CFL bound of the face velocity, and
the momentum of each phase, ``q1 = f rho1 u`` and ``q2 = (1 - f) rho2 u`` (the latter carried with ``1 - f``), is
advected as a VOF concentration of ``f`` with the same fluxes; the velocity is then ``u = (q1 + q2)/rho(f)``. The
ghost values of ``q`` follow the definition (``f rho u`` of the ghost cells), as Basilisk's ``boundary_q`` functions.
"""

from __future__ import annotations

import math
import weakref

import numpy as np

from ..fields import CellField, FaceField
from ..constants import PI
from .curvature import curvature
from .heights import NODATA, pad_bc, position
from .vof import VOFInterface, VOFTracer, vof_advection


class _MomentumField(CellField):
    """A phase's momentum component ``q = clamp(f) rho u`` (or ``(1 - clamp(f)) rho u``) whose ghost cells follow
    that definition from the ghosts of ``f`` and ``u`` (Basilisk ``boundary_q1_x`` / ``boundary_q2_x``).

    ``current`` (docs/notes/112, audit #149): the velocity whose boundary conditions make the ghosts is the one this
    phase's momentum holds now, ``q / (c rho)`` (the mixture's ``(q1 + q2) / rho(f)`` where the phase is absent), not
    the step-start ``u``. Between the two sweeps of the split VOF advection the momentum has changed while ``u`` has
    not: with the step-start ``u`` (conserving.h's definition; what Basilisk's multigrid / cartesian grids do, and
    any grid at a non-periodic boundary) the second sweep sees stale ghosts at every boundary, periodic or not,
    which makes the transport first order in time. At a periodic boundary the ghosts are then the periodic images
    of ``q`` itself (the two phases of an interfacial cell do not share one velocity after the first sweep)."""

    _current = None
    _linear = False  # D1: the momentum of the unclamped f (TwoPhase(conserving_consistent=True))

    def bind(self, f, u, rho: float, inverse: bool):
        self._f, self._u, self._rho, self._inverse = f, u, rho, inverse
        return self

    def current(self, q1, q2, density, scratch):
        """Take the ghosts from this phase's current velocity (``scratch``: a cell field with u's boundary
        conditions that receives it; ``q1``, ``q2``, ``density``: for the mixture's velocity where c = 0)."""
        self._current = (q1, q2, density, scratch)
        return self

    def fill_ghosts(self):
        xp = self.grid.xp
        self._f.fill_ghosts()
        u = self._u
        if self._current is not None:
            q1, q2, density, u = self._current
            f = self._f.interior
            c = xp.minimum(xp.maximum(f, 0.0), 1.0)
            if self._linear:
                c = f
            c = (1.0 - c) if self._inverse else c
            there = c > 1e-10                                    # vof.h's threshold for a concentration
            u.interior = xp.where(there, self.interior / (xp.where(there, c, 1.0) * self._rho),
                                  (q1.interior + q2.interior) / density(f))
        u.fill_ghosts()
        fc = xp.minimum(xp.maximum(self._f.data, 0.0), 1.0)
        if self._linear:
            fc = self._f.data
        full = ((1.0 - fc) if self._inverse else fc) * self._rho * u.data
        inner = self.interior.copy()
        self.data[...] = full
        self.interior = inner
        return self


def _floor_warn(hits, stacklevel):
    import warnings  # noqa: PLC0415

    warnings.warn("TwoPhase(conserving_consistent=True): rho_lin reached its floor in %d cells "
                  "(f far outside [0, 1])" % hits, RuntimeWarning, stacklevel=stacklevel)


def _floor_left(box):
    """GPU: a D1 floor count still on the device when its TwoPhase is collected (or at exit) is warned about."""
    if box[0] is not None:
        try:
            hits = int(box[0])
        except Exception:  # noqa: BLE001 - the device may be gone at interpreter exit
            return
        box[0] = None
        _floor_warn(hits, 2)


class TwoPhase:
    def __init__(self, ns, f: CellField, *, rho1: float = 1.0, rho2: float = 1.0, mu1: float = 0.0,
                 mu2: float = 0.0, vof_first: bool = False, filtered: bool = False, conserving: bool = False,
                 conserving_gradient=None, conserving_ccd_cmin: float | None = None,
                 conserving_geometric: bool = False, conserving_predict: bool = False,
                 conserving_source: bool = False, conserving_transverse: bool = False,
                 conserving_fresh_dilation: bool = False, conserving_stale_ghosts: bool = False,
                 conserving_vof_half: bool = False, conserving_consistent: bool = False,
                 conserving_slope_limit: float | None = None) -> None:
        """``conserving_gradient``: the gradient of the advected momentum concentrations (Basilisk: the velocity's,
        centred by default); ``"ccd"``: CCD along each phase's runs of cells (docs/notes/72); ``"ccd2"``: with the
        swept mean of the mean-preserving parabola from the same CCD solve (docs/notes/75). ``conserving_ccd_cmin``: the
        phase fraction from which a cell joins a CCD run (None: vof.h's CMIN = 0.5; 0.99 leaves the interfacial cells to
        the centred gradient, docs/notes/75). ``conserving_geometric``: the slope terms of the momentum concentrations' flux
        at the centroids of the phase's part of the swept strip and of the cell (``VOFTracer(geometric=True)``,
        docs/notes/77). ``conserving_predict``: f and the momentum are carried with the face velocity predicted to
        t + dt/2 (centred.h's BCG prediction and the projection over dt/2, as the plain solver's advection) instead of
        the projected face velocity of time t that conserving.h uses (docs/notes/77). ``conserving_source``: the
        momentum concentrations' face values get + dt/2 rho_k g (the centred pressure-gradient acceleration of the last
        step, as BCG's prediction of the plain solver; vof.h's face value has no source, docs/notes/77).
        ``conserving_transverse``: and BCG's transverse term (``VOFTracer(transverse=True)``, docs/notes/77).
        ``conserving_fresh_dilation``: the second sweep's dilation term with the momentum concentration after the
        first sweep (``VOFTracer(fresh_dilation=True)``, docs/notes/77). ``conserving_stale_ghosts``: the momentum's
        ghost cells from the step-start velocity in both sweeps, as conserving.h's ``boundary_q1_x`` (first order in
        time at every boundary, docs/notes/112; kept to compare with the C build only: not a configuration to measure
        or adopt, the evaluation entry cases/r0_eval.py always removes it, #154, #145). The default takes them from the
        momentum's current velocity. ``conserving_vof_half``: vof.h's rule for the dilation term of the two
        phases' momenta, under which NEITHER phase dilates in a cell with c exactly 1/2 (a uniform velocity is then
        not kept there: 1e-2 at N = 32 for a density ratio 1000, docs/notes/77 and audit #156; kept to compare with
        the C build). The default gives that cell to the second phase (``VOFTracer(complementary=True)``), which
        keeps a uniform velocity to round-off.

        ``conserving_consistent`` (D1, docs/notes/118, audit #162): the momentum is built from the transported
        (unclamped) f and the velocity recovered with rho_lin(f) = f rho1 + (1 - f) rho2, bounded below by half the
        smaller density (each cell that reaches the bound is counted in ``rho_floor_hits`` and warned about); where a
        phase is absent in the donor cell its face value is the mixture's (vof.h moves the volume but sets the momentum
        flux to zero). A uniform velocity is then kept whatever f does. ``conserving_slope_limit`` (D2 limited,
        docs/notes/119 and 123, theta = 3 chosen there): the slope term of a phase's face value is dropped where the
        slope's momentum would stay behind with a mass smaller than 1 / theta of it (an interface moved at the CFL
        bound on grid faces otherwise grows at density ratios of 1e3). Both default to off (conserving.h)."""
        if f.grid.ndim != 2:
            raise NotImplementedError("two-phase flows are implemented in 2-D")
        self.ns, self.f = ns, f
        self.rho1, self.rho2, self.mu1, self.mu2 = rho1, rho2, mu1, mu2
        self.filtered = filtered
        self.interface = VOFInterface(f)
        self.potentials = []  # callables (two_phase) -> phi (cell array, NODATA outside the interface)
        ns.cfl = min(ns.cfl, 0.5)
        self.conserving = conserving
        self.conserving_gradient = conserving_gradient
        self.conserving_ccd_cmin = conserving_ccd_cmin
        self.conserving_geometric = conserving_geometric
        self.conserving_predict = conserving_predict
        self.conserving_source = conserving_source
        self.conserving_transverse = conserving_transverse
        self.conserving_fresh_dilation = conserving_fresh_dilation
        self.conserving_stale_ghosts = conserving_stale_ghosts
        self.conserving_vof_half = conserving_vof_half
        self.conserving_consistent = conserving_consistent
        self.conserving_slope_limit = conserving_slope_limit
        self._rho_floor_hits = 0
        self._floor_box = [None]            # GPU: the count stays on the device between reports (#174)
        if conserving and conserving_consistent and f.grid.xp is not np:
            ns.on("end_timestep", self._floor_flush)
            weakref.finalize(self, _floor_left, self._floor_box)
        if conserving:
            if vof_first:
                raise NotImplementedError("conserving.h advects the momentum in the vof event")
            ns.stokes = True  # conserving.h switches the centred advection off ...
            ns.on("stability", self._cfl_dtmax)  # ... and takes the CFL bound itself
        ns.on("set_dtmax" if vof_first else "vof", self._vof)
        ns.on("properties", self._properties)
        ns.on("acceleration", self._interfacial_force)
        if mu1 or mu2:
            ns.mu = FaceField(f.grid, name="mu")

    # -- properties ---------------------------------------------------------------------
    def rho(self, f):
        xp = self.f.grid.xp
        return xp.minimum(xp.maximum(f, 0.0), 1.0) * (self.rho1 - self.rho2) + self.rho2

    def mu(self, f):
        xp = self.f.grid.xp
        return xp.minimum(xp.maximum(f, 0.0), 1.0) * (self.mu1 - self.mu2) + self.mu2

    def smoothed(self):
        """``sf``: ``f`` itself, or its vertex average (``FILTERED``) with the boundary conditions of ``f``."""
        f = self.f.interior
        if not self.filtered:
            return f
        p = pad_bc(f, self.f.bc, 1)
        return (4.0 * f + 2.0 * (p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1])
                + p[:-2, :-2] + p[2:, :-2] + p[2:, 2:] + p[:-2, 2:]) / 16.0

    def _properties(self, ns) -> None:
        sf = self.smoothed()
        sp = pad_bc(sf, self.f.bc, 1)
        n = sf.shape
        for ax in range(2):
            lo = [slice(1, 1 + n[0]), slice(1, 1 + n[1])]
            lo[ax] = slice(0, n[ax] + 1)
            hi = list(lo)
            hi[ax] = slice(1, n[ax] + 2)
            ff = (sp[tuple(hi)] + sp[tuple(lo)]) / 2.0
            ns.alpha[ax] = 1.0 / self.rho(ff)
            if ns.mu is not None and (self.mu1 or self.mu2):
                ns.mu[ax] = self.mu(ff)
        ns.rho = self.rho(sf)

    # -- VOF ------------------------------------------------------------------------------
    def _vof(self, ns) -> None:
        if not self.conserving:
            vof_advection([self.interface], ns.uf, ns.clock.dt, ns.clock.i)
            return
        xp = self.f.grid.xp
        fc = xp.minimum(xp.maximum(self.f.interior, 0.0), 1.0)
        tracers = []
        if self.conserving_consistent:
            fc = self.f.interior
        qs = []
        for ax, u in enumerate(ns.u.components):
            q1 = _MomentumField(self.f.grid, bc=u.bc, name="q1").bind(self.f, u, self.rho1, False)
            q2 = _MomentumField(self.f.grid, bc=u.bc, name="q2").bind(self.f, u, self.rho2, True)
            q1.interior = fc * self.rho1 * u.interior
            q2.interior = (1.0 - fc) * self.rho2 * u.interior
            if not self.conserving_stale_ghosts:
                scratch = CellField(self.f.grid, bc=u.bc, name="uq")
                density = ((lambda ff: self._rho_linear(ff, count=False)) if self.conserving_consistent
                           else self.rho)
                q1.current(q1, q2, density, scratch)
                q2.current(q1, q2, density, scratch)
            q1._linear = q2._linear = self.conserving_consistent
            g = self.conserving_gradient  # u's gradient: centred (Basilisk's default), or "ccd"
            kw = {} if self.conserving_ccd_cmin is None else {"ccd_cmin": float(self.conserving_ccd_cmin)}
            if self.conserving_geometric:
                kw["geometric"] = True
            if self.conserving_transverse:
                kw["transverse"] = True
            if self.conserving_fresh_dilation:
                kw["fresh_dilation"] = True
            s1 = s2 = None
            if self.conserving_source:
                s1, s2 = self.rho1 * ns.g[ax].interior, self.rho2 * ns.g[ax].interior
            tracers += [VOFTracer(q1, gradient=g, source=s1, **kw),
                        VOFTracer(q2, inverse=True, gradient=g, source=s2, complementary=not self.conserving_vof_half,
                                  **kw)]
            new = tracers[-2:]
            if self.conserving_consistent:
                for tr, r in zip(new, (self.rho1, self.rho2)):
                    tr.absent = (lambda q1=q1, q2=q2, r=r: r * (q1.interior + q2.interior)
                                 / self._rho_linear(self.f.interior, count=False))
            if self.conserving_slope_limit is not None:
                new[0].limit = (self.rho1, self.rho2, float(self.conserving_slope_limit))
                new[1].limit = (self.rho2, self.rho1, float(self.conserving_slope_limit))
            qs.append((q1, q2))
        uf = ns.uf
        if self.conserving_predict:
            from ..projection.approximate import project  # noqa: PLC0415
            from ..terms.convection.bcg import prediction  # noqa: PLC0415

            dt = ns.clock.dt
            uf = prediction(ns.u, ns.g, dt)
            ns._apply_wall_normal(uf)            # #205: BCG leaves O(dt) on the walls' faces
            ns.mgpf = project(uf, ns.pf, ns.alpha, dt / 2.0, ops=ns.ops, nrelax=ns.mgpf.nrelax or 4,
                              tolerance=ns.tolerance, basilisk_tolerance=True)
            ns._apply_wall_normal(uf)
        saved = self.interface.tracers
        self.interface.tracers = list(saved) + tracers
        try:
            vof_advection([self.interface], uf, ns.clock.dt, ns.clock.i)
        finally:
            self.interface.tracers = saved
        rho = self.rho(self.f.interior)
        for u, (q1, q2) in zip(ns.u.components, qs):
            u.interior = (q1.interior + q2.interior) / rho
        if self.conserving_consistent:  # D1: the density of the transported f (the line above is conserving.h's)
            rho = self._rho_linear(self.f.interior)
            for u, (q1, q2) in zip(ns.u.components, qs):
                u.interior = (q1.interior + q2.interior) / rho
        ns.u.fill_ghosts()

    def _rho_linear(self, f, count=True):
        """f rho1 + (1 - f) rho2 of the unclamped f, bounded below by half the smaller density (D1)."""
        xp = self.f.grid.xp
        r = f * (self.rho1 - self.rho2) + self.rho2
        lo = 0.5 * min(self.rho1, self.rho2)
        if count:
            below = (r < lo).sum()
            if xp is np:                    # NumPy: counted and warned at once
                self._floor_report(int(below))
            else:                           # GPU: no host sync per step; reported by _floor_flush
                box = self._floor_box
                box[0] = below if box[0] is None else box[0] + below
        return xp.maximum(r, lo)

    #: GPU: steps between two reports of the D1 floor count (one scalar sync each; #174)
    FLOOR_REPORT_EVERY = 100

    def _floor_flush(self, ns) -> None:
        """GPU: the device count of the D1 floor is synced and warned about every ``FLOOR_REPORT_EVERY`` steps and on
        the steps that end at an event time of the clock (``ns.start(events=...)``, and the first step's alignment
        time of ``basilisk_init_dt``)."""
        if self._floor_box[0] is None:
            return
        c = ns.clock
        at_event = any(abs(te - c.tnext) <= 1e-12 * max(1.0, abs(te)) for te in c.events)
        if at_event or (c.i + 1) % self.FLOOR_REPORT_EVERY == 0:
            pending, self._floor_box[0] = self._floor_box[0], None
            self._floor_report(int(pending), stacklevel=4)

    def _floor_report(self, hits, stacklevel=3):
        if hits:
            self._rho_floor_hits += hits
            _floor_warn(hits, stacklevel + 1)

    @property
    def rho_floor_hits(self) -> int:
        """Cells where rho_lin reached its floor so far (D1; read-only). With NumPy the warning is issued in the step
        that reaches the floor. On a GPU the count is kept on the device (no host sync per step) and synced and warned
        about every ``FLOOR_REPORT_EVERY`` steps, at the steps ending at an event time, when this is read, and for a
        count still pending when the object is collected or the interpreter exits: the warning can come up to
        ``FLOOR_REPORT_EVERY - 1`` steps late."""
        if self._floor_box[0] is not None:
            pending, self._floor_box[0] = self._floor_box[0], None
            self._floor_report(int(pending))
        return self._rho_floor_hits

    def _cfl_dtmax(self, ns) -> None:
        """conserving.h's ``event stability``: ``dtmax = timestep (uf, dtmax)``."""
        from ..time.stepping import timestep  # noqa: PLC0415

        ns.dtmax = timestep(ns.uf, ns.dtmax, ns.cfl, ns.clock)

    # -- interfacial forces (iforce.h) ------------------------------------------------------
    def _interfacial_force(self, ns) -> None:
        if not self.potentials:
            return
        xp = self.f.grid.xp
        phi = None
        for pot in self.potentials:  # all potentials are computed before f is clamped (reduced.h runs first)
            p = pot(self)
            phi = p if phi is None else xp.where((phi == NODATA) | (p == NODATA), xp.where(phi == NODATA, p, phi), phi + p)
        self.f.interior = xp.minimum(xp.maximum(self.f.interior, 0.0), 1.0)
        fp = pad_bc(self.f.interior, self.f.bc, 1)
        php = pad_bc(phi, self.f.bc, 1)
        n = phi.shape
        h = float(self.f.grid.h[0])
        ns.a_is_constant = False
        for ax in range(2):
            lo = [slice(1, 1 + n[0]), slice(1, 1 + n[1])]
            lo[ax] = slice(0, n[ax] + 1)
            hi = list(lo)
            hi[ax] = slice(1, n[ax] + 2)
            fl, fr = fp[tuple(lo)], fp[tuple(hi)]
            pl, pr = php[tuple(lo)], php[tuple(hi)]
            okl, okr = pl < NODATA, pr < NODATA
            phif = xp.where(okl & okr, (pr + pl) / 2.0, xp.where(okr, pr, xp.where(okl, pl, 0.0)))
            add = ns.alpha[ax] / 1.0 * phif * (fr - fl) / h
            ns.a[ax] = ns.a[ax] + xp.where(fr != fl, add, 0.0)

    def add_surface_tension(self, sigma: float, curvature_method: str = "basilisk") -> None:
        """Surface tension (``tension.h``): ``phi = sigma kappa`` and the capillary time-step bound.
        ``curvature_method``: ``"basilisk"`` (tension.h's heights, fd2 along the interface, fits) or ``"ccd"``
        (the interface position of every column from Basilisk's heights, differentiated by CCD along runs of
        columns, :func:`.vof_curvature.ccd_curvature`, docs/notes/66)."""
        self.sigma = float(sigma)
        # CCD's second derivative has 12/5 of the 3-point difference's gain at the grid scale (as the CLS's CCD
        # curvature, cls_two_phase.CCD_CAPILLARY_DT_FACTOR): the capillary step shrinks by sqrt(5/12)
        # (not ``capillary_dt_factor``: TwoPhaseCLS applies that name itself on top of this method)
        self._curvature_dt_factor = 1.0 if curvature_method == "basilisk" else math.sqrt(5.0 / 12.0)
        if curvature_method == "basilisk":
            self.potentials.append(lambda tp: curvature(tp.f.interior, tp.f.bc, tp.f.grid, tp.sigma))
        elif curvature_method == "ccd":
            from .vof_curvature import ccd_curvature  # noqa: PLC0415

            self.potentials.append(lambda tp: ccd_curvature(tp.f, tp.sigma))
        else:
            raise ValueError("curvature_method is 'basilisk' or 'ccd'")
        self.ns.on("stability", self._capillary_dtmax)

    def _capillary_dtmax(self, ns) -> None:
        xp = self.f.grid.xp
        amin = min(float(xp.min(a)) for a in ns.alpha.components)
        amax = max(float(xp.max(a)) for a in ns.alpha.components)
        rhom = (1.0 / amin + 1.0 / amax) / 2.0
        from .cls import min_width  # noqa: PLC0415

        dmin = min_width(self.f.grid)  # the smallest physical cell width (grid.h is the xi width on a mapped axis)
        dt = math.sqrt(rhom * (dmin * dmin * dmin) / (PI * self.sigma)) * getattr(self, "_curvature_dt_factor", 1.0)
        if dt < ns.dtmax:
            ns.dtmax = dt

    def add_reduced_gravity(self, G=(0.0, 0.0), Z=(0.0, 0.0)) -> None:
        """Reduced gravity (``reduced.h``): ``phi = (rho2 - rho1) G . (x - Z)`` at the interface."""
        G1 = ((self.rho2 - self.rho1) * G[0], (self.rho2 - self.rho1) * G[1])
        self.potentials.append(lambda tp: position(tp.f.interior, tp.f.bc, tp.f.grid, G1, Z))
