# CCD Two-Phase

(GitHub repository `ccd-two-phase`, formerly `basilisk-cupy`; the Python package is still `basilisk_cupy`.)

Python/CuPy port of the [Basilisk](http://basilisk.fr) flow solver, structured so
that every numerical ingredient (spatial operators, linear solvers, equation
terms, pressure projection, interface method, time stepping) can be swapped
for an alternative and validated against the Basilisk-compatible baseline.

Design document: see the project's design doc ("Basilisk → CuPy 移植設計書").

## Status

| Layer | Implemented |
| --- | --- |
| Grid, fields, boundary conditions | cell-centred grid (1D/2D/3D), uniform or mapped per axis (`grid/mapping.py`: tanh wall clustering, periodic sine stretching, monitor-function equidistribution); Dirichlet / Neumann / periodic with automatic homogeneous versions |
| ① Spatial operators | `fd2` (Basilisk-compatible 2nd order); `ccd` (CCD, Chu & Fan: f′ and f″ 6th order inside; compact wall closures, f′ 4th and f″ 3rd at the wall cells) and `fccd` (FCCD face operators, 4th order) on the cell-centred grid with new wall closures (`tools/derive_ccd_closures.py`) |
| ② Linear solvers | Basilisk-style multigrid (`mg_solve`, scalar or vector unknowns, red/black Gauss–Seidel, adaptive `nrelax`) with a separate high-order residual hook; GCR-accelerated defect correction for high-order operators (`poisson(method="dc")`, chosen automatically for non-fd2 `ops`); implicit viscosity (`viscosity.h`) and its CCD defect-correction version (`CCDViscosity`) |
| ③ Terms | BCG advection and `prediction()` (`bcg.h`), minmod / superbee / sweby limiters |
| ④ Projection | Basilisk `project()` (approximate projection, variable density) |
| ⑥ Time stepping | `timestep()` / `dtnext()`; `CenteredNS` (`navier-stokes/centered.h`) with Basilisk's event order exposed as hook stages; `IMEXBDF2NS` (TwoPhaseFlow: EXT2 convection, implicit BDF2 viscosity, incremental pressure correction with projection step 2dt/3); `IMEXRKNS` (ARS(3,4,3) / ARS(4,4,3) IMEX Runge–Kutta, a projection per stage) |
| ③ Terms | semi-discrete convection for multistep integrators (`tendency(u, uf)`): `CentralFluxConvection` (`D_f(P_f(u) u_f)`), `UCCD6Convection` (skew CCD + `σ|u|h⁷(−D₂)⁴`), `FUCCDConvection` (FUCCD₄ / FUCCD₁ conservative upwind face fluxes) |
| Scheme | `scheme.py` registry and YAML loader (`operators: face/cell`, `terms: convection`) |
| ⑤ Interface (two-phase) | VOF baseline (`vof.h` PLIC advection, `two-phase.h`, `heights.h` / `curvature.h`, `tension.h`, `iforce.h`, `reduced.h`; field-by-field equal to Basilisk's C build on the first steps of `gravity.c` / `capwave.c` and on the curvature tests). TwoPhaseFlow's CLS `psi` (`CLSInterface`: TVD-RK3 transport with FCCD face values and the corrected divergence, mass closure; ξ-SDF / Ridge–Eikonal, compression–diffusion and ACLS re-initialisation; curvature from `psi`, from the logit `phi` or from `psi`'s height functions) |
| Two-phase coupling | `TwoPhaseCLS` on `CenteredNS`: CSF, or the paper's pressure-jump closure as a ghost-fluid method (phase-wise constant densities, GFM coefficient on cut faces; `pressure_jump=True`), with the jump either sharp or in the smooth form `p̃ = p − H j_ext` that FCCD's projection can differentiate (`jump_mode="smooth"`); capillary step bound × √(5/12) for the CCD curvature (stable to density ratio 1000 for a static drop); sharp GFM also on mapped grids |
| Coupled iterations | `CenteredNS(coupled_iterations=K, coupled_rtol=..., coupled_anderson=m)`: outer iterations of viscosity, interfacial acceleration and projection within a step, with change / momentum-residual criteria and Anderson acceleration |
| Paper's two-phase step | `TwoPhaseIMEX` (`time/two_phase_imex.py`): IMEX-BDF2 + CLS + pressure-jump GFM as one combination of the existing parts (§11b1's seven stages), options for the face operators, convection and the interface-transport velocity |
| Not yet | VOF with phase-wise CCD faces (step C); the phase-ccd blow-up on moving closed interfaces at a density ratio; GPU lines for the phase-wise CCD projection (`faces="phase-ccd"`, host only); HFE in the paper's iterative form; defect correction of the split PPE; FCCD projection with a density ratio (the smooth form assumes equal densities) |

## Usage

```python
import math
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField, Dirichlet, poisson

grid = CartesianGrid((128, 128), backend="numpy")   # or "cupy"
x, y = grid.meshgrid()
b = -2 * math.pi**2 * grid.xp.sin(math.pi * x) * grid.xp.sin(math.pi * y)
a = CellField(grid, bc=BoundaryConditions.uniform(2, Dirichlet(0.0)))
stats = poisson(a, b, tolerance=1e-8)
```

## Validation against Basilisk

| Case | Basilisk test | Result |
| --- | --- | --- |
| Taylor–Green vortices, t = 2 | `src/test/taylor-green.c` / `.ref` | avg and rms errors within 0.5 % and 1.5 % of the reference at N = 32…256, third-order convergence |
| Lid-driven cavity, Re = 1000, N = 64 | `src/test/lid.c` / `lid.ref` | all 440 logged energies within 0.07 % (4-digit rounding); steady state reached at t = 44.0 as in Basilisk; centreline profiles within 0.015 of Ghia et al. |

```bash
python -m cases.taylor_green --nmax 256
python -m cases.lid_cavity --out results/lid
```

## Swapping operators: CCD / FCCD

```python
from basilisk_cupy.discretization import FCCDFaceComplex
ns = CenteredNS(grid, periodic=(0, 1), ops=FCCDFaceComplex())   # or operators: {face: fccd} in a scheme file
```

| Check | fd2 | fccd |
| --- | --- | --- |
| Poisson, projection setting (rhs = D_f of face gradients), walls | 2nd order | 4th order (defect correction: FCCD residual, fd2 multigrid) |
| Lid cavity Re = 1000, N = 64, steady state | t = 44.0, max diff. from Ghia 0.0148 | t = 43.9, max diff. from Ghia 0.0139 |
| Defect-correction cost, N = 256, Dirichlet walls | — | residual 1.8e-10 after 19 GCR steps (round-off level: max\|b\| = 4.8e5); reaching the 1e-10 tolerance then took 128 (plain correction: 400 cycles, not converged) |
| Poisson, pointwise rhs | 2nd order | 2nd order, error halved (D_f is the conservative difference, as in TwoPhaseFlow) |
| Taylor–Green t = 2, N = 32 / 64 / 128, rms error | 3.2e-2 / 4.5e-3 / 5.9e-4 | 9.4e-3 / 1.3e-3 / 2.0e-4 (BCG advection unchanged) |

## Wall closures: compact, accuracy from derivatives

The CCD first-cell rows and the FCCD wall faces read the wall datum and the
first two cells only, the width of the interior stencil. Their accuracy comes
from the implicit derivatives, as in the interior rows, not from a wider
one-sided stencil (`tools/derive_ccd_closures.py`, Taylor matching):

| Closure | implicit terms | explicit terms | order at the wall |
| --- | --- | --- | --- |
| CCD Dirichlet / Neumann, row I (`f′₀`) | `f″₀, f′₁, f″₁` | datum, `f₀, f₁` | `f′` 4th |
| CCD Dirichlet, row II (`f″₀`) | `f′₀, f″₁` | datum, `f₀, f₁` | `f″` 3rd |
| CCD Neumann, row II | `f′₁, f″₁` | datum | `f″` 3rd |
| CCD extrapolate (no datum: derivatives of derivatives) | as Dirichlet | `f₀, f₁` | `f′` 3rd, `f″` 2nd |
| FCCD wall gradient (Dirichlet) | — | datum, `f₀, h f′₀, f₁, h f′₁` | 4th |
| FCCD wall value (Neumann) | — | `h` datum, `f₀, h f′₀, h² f″₀` | 4th |

A wall row one order below the interior (two for a second derivative) keeps
the global order (Gustafsson 1975). A row II with `f′₁` as well would be the
row I relation again (singular system), so 3rd order is the most these
three-term rows give. The earlier wide closures (datum + 4 to 6 cells, `f′`
6th and `f″` 5th at the wall) were measured against them:

| Check | wide (before) | compact |
| --- | --- | --- |
| CCD 1-D Dirichlet, `f′` / `f″`, N = 16 → 256 | 8.1e-7 → 1.1e-11 / 1.1e-5 → 2.1e-9 (N = 256 worse than 128: round-off) | 7.9e-5 → 1.5e-9 / 9.3e-4 → 2.9e-7 (4.0 / 3.0) |
| `Re(−D1 h)` max, Dirichlet (advection eigenvalue; > 0 grows) | +0.096 | +1e-15 |
| FCCD face gradient of a Dirichlet field (max over faces), N = 128 | 2.9e-8 | 1.4e-8 |
| Poisson, projection setting, Dirichlet, N = 16 / 32 / 64 | 1.2e-4 / 4.9e-6 / 1.7e-7 | 7.4e-5 / 2.8e-6 / 1.3e-7 |
| Poisson N = 64: GCR steps / plain defect correction cycles | 17 / 165 | 18 / 461 |
| Taylor–Green in a free-slip box, face state, CCD `R_h`, N = 16 / 32 / 64 | 1.66e-5 / 1.07e-6 / 6.78e-8 | 1.61e-5 / 1.02e-6 / 6.51e-8 |
| Lid cavity E(1.1), N = 64: BDF2 / IMEX-RK cell / face + CCD `R_h` / face + implicit UCCD6 | 0.009131 / 0.009245 / 0.009250 / 0.009246 | 0.009134 / 0.009251 / 0.009251 / 0.009247 |
| Channel decay (CCD viscosity), N = 16 / 32 / 64 | 4.8e-7 / 3.0e-8 / — | 1.1e-6 / 4.0e-8 / 2.0e-9 |
| Boundary layer `exp(−x/0.02)`, N = 32, uniform / tanh | 5.6e-3 / 8.6e-7 | 1.4e-2 / 3.3e-5 |

The operators lose orders at the wall cells (max norm: CCD `f′` 4, `f″` 3,
full stress 3, UCCD6 tendency 4), the Navier–Stokes results do not change.
What is lost: a boundary layer resolved by only a few cells (the tanh case
above), and the plain defect correction converges more slowly (GCR does not).

UCCD6 hyperviscosity: `(D2)^4` with the extrapolating closure in the outer
three factors now has one slightly negative wall eigenvalue, `−1.66 / h⁸`
(Dirichlet; Neumann `−0.020 / h⁸`; the largest is `8493.5 / h⁸`), a growth
rate `1.7 σ|u|/h`. With the wide closures it was ≥ 0, but their Dirichlet
advection had the eigenvalue above, 56 times larger (0.096 against 1.7e-3 at σ = 1e-3). A non-negative factor
needs the field's closure in all four factors (1st order at the wall,
measured) or a symmetrised form (3rd order); neither was adopted.

## Face divergence: 4th order and conservative

FCCD's `div_f` was the plain face difference `D_f` (as fd2 and TwoPhaseFlow's
`face_divergence`). On point values that is `F_x + (h²/24) F_xxx`, 2nd order.
The standard Taylor–Green vortex (`kx = ky`) hides it, because there
`u_xxx + v_yyy = 0`. `ψ = sin(ax) sin(by)` with `a ≠ b` is also an exact
decaying Navier–Stokes solution, and it shows the 2nd order: the projection
forces `D_f u_f = 0` and so moves the exact faces by `O(h²)`.

The fix is the dual of FCCD's face gradient
`(u_R − u_L)/h − (h/24)(q_R − q_L)`. `div_f` differences the flux
`F̂ = F − (h²/24) ∂ₙₙF` (`face_flux`). `∂ₙₙF` comes from the face-line CCD,
the same compact solve as `R_h`. The result is 4th order, the stencil is not
wider, and both terms telescope, so the scheme stays conservative: after a
projection `D_f F̂ = 0` holds exactly in every cell. On a wall, however,
`F̂ = −(h²/24) ∂ₙₙu_n` is not zero although `u_n = 0` (lid cavity: up to
0.04, net zero along the walls), so `F̂` is not yet a flux a VOF advection
can use there. `wall_free_flux(uf, periodic)` (2-D) gives that flux:
`F̂ + curl ψ`, with ψ the running sum of the wall fluxes along the boundary,
Coons-extended inside. It is exactly zero on walls, has the same `D_f`, and
differs from `F̂` by `O(h²)` inside. A tracer next to a wall, 200 upwind
steps: mass change 9.9e-5 with `F̂`, 2.2e-16 with it. On a mapped
axis the difference is divided by `h_ξ/J` at the cell centre. Its sum over
the cells still telescopes; dividing by the cell width would add an `O(h²)`
term.

| Check | plain `D_f` | 4th-order `D_f` |
| --- | --- | --- |
| Divergence of an exact flux, N = 128: walls / tanh × monitor / periodic / sine × sine | 5.1e-5 / 4.0e-4 / 2.0e-4 / 4.2e-4 (2nd) | 1.2e-8 / 3.8e-6 / 1.4e-8 / 1.6e-7 (4th) |
| Projection of the exact `a ≠ b` faces, change, N = 16 / 32 / 64 | 7.7e-3 / 1.9e-3 / 4.8e-4 | 1.7e-4 / 1.1e-5 / 6.8e-7 |
| Central FCCD convection, `a ≠ b`, N = 16 … 128 | 2nd (5.0e-3 at 128) | 4th (9.4e-6) |
| FUCCD4 tendency, periodic / walls | 2nd | 3.9–4.0 / 3.3–3.9 |
| Taylor–Green `a ≠ b` (1, 2), face state, IMEX-RK, CFL 1, N = 16 / 32 / 64 | 1.14e-2 / 3.08e-3 / 7.84e-4 (2nd) | 1.39e-3 / 1.25e-4 / 8.49e-6 (3.9) |
| Same, cell state | 1.13e-2 / 2.86e-3 / 7.81e-4 (2nd) | 7.61e-3 / 3.26e-4 / 1.28e-5 (4.7) |
| Taylor–Green `a = b`, face state, N = 64 | 8.01e-7 | 8.01e-7 |
| Lid cavity E(1.1), IMEX-BDF2, N = 32 / 64 / 128 / 256 | 0.008250 / 0.009134 / 0.009614 / 0.009676 | 0.008293 / 0.009211 / 0.009651 / 0.009688 |
| Lid cavity E(1.1), face state + CCD `R_h`, N = 32 / 64 / 128 / 256 | 0.008318 / 0.009251 / 0.009628 / 0.009745 | 0.008364 / 0.009324 / 0.009665 / 0.009740 |
| max \|λh\| FCCD central flux; FUCCD4 `μ₄(π)` | 1.378; 4954.5 | 1.608; 6936.3 (CFL ≤ 0.19 under EXT2) |

Every "4th order" elsewhere in this README that comes from a Taylor–Green
vortex with `kx = ky` was measured with the plain `D_f`, on a flow that hides
its 2nd-order term. With the 4th-order `D_f` those `a = b` values do not
change (the `a = b` row above).

### 6th-order face value and gradient (`FCCDFaceComplex(order=6)`)

The CCD solve already gives each cell its jet `(f, f′, f″)`. FCCD used only
`f` and `f″`. The quintic Hermite interpolant of the two cell jets, evaluated
at the face, gives the face value `(f_L+f_R)/2 + 5h/32 (f′_L − f′_R) +
h²/64 (f″_L + f″_R)` and the face gradient `15/8 (f_R−f_L)/h −
7/16 (f′_L + f′_R) + h/32 (f″_R − f″_L)`. Both are 6th order on the same
two-cell stencil, with no second solve (`f′′′′ = D2 D2 f` was not used: its
second stage has no wall data). Wall faces keep the 4th-order closures. On a
mapped axis `J_face` comes from the same 6th-order gradient, which keeps
`d x/d x = 1`. Periodic, N = 128: gradient 3.8e-12, value 3.0e-13
(order 4: 2.1e-8, 7.6e-8). Taylor–Green, face state, N = 64: `a = b`
7.90e-9 (order 4: 8.01e-7); `a ≠ b` 4.49e-6 (8.49e-6), where the 4th-order
divergence is the floor. The default stays `order=4`. Design notes:
`docs/notes/`.

## Time integration: IMEX-BDF2 + IPC

| Check (Taylor–Green, self-convergence in dt) | Basilisk `CenteredNS` | `IMEXBDF2NS` |
| --- | --- | --- |
| Unsteady Stokes | 1st order (backward-Euler viscosity) | 2nd order (2.02) |
| Navier–Stokes, FCCD, N = 32 | 1st order | ≈ 2nd order (2.3–2.5) |
| Navier–Stokes, fd2 | 1st order | 1st order: cross term O(dt h²) of the approximate projection |
| Lid cavity, t = 1.1 energy | 0.008904 (lid.ref) | 0.00887 |

With the same operators, the incremental (δp) and full-pressure projections are
identical to round-off (Basilisk starts the Poisson iteration from pⁿ), so IPC
only changes results together with BDF2 or variable density.

## Time step: IMEX Runge–Kutta (`IMEXRKNS`)

```python
ns = IMEXRKNS(grid, ..., ops=scheme.face, convection=scheme.convection, viscous=scheme.viscous)  # tableau="ars343"
```

EXT2 (`IMEXBDF2NS`) has no stable interval on the imaginary axis. The
non-dissipative FCCD/CCD convection is therefore stable only through
viscosity, and the high-order operators have larger spectra:
max |λh| = 1.000 (fd2 flux), 1.608 (FCCD flux; 1.378 with the plain face
difference, see *Face divergence* below) and 2.126 (CCD D1). The
explicit part of ARS(3,4,3) has the stability region of RK4 (imaginary
limit 2.83, real limit −2.79). Its implicit part is an L-stable SDIRK with
one γ on every stage. Each stage is projected with incremental pressure
correction. ARS(3,4,3) ends with one extra projection, because its explicit
weights are not its last row. Per step: 4 convection evaluations, 3 viscous
solves, 4 projections. The adaptive step is capped by the convection term's
`spectrum()` and the tableau limits.

Inviscid Taylor–Green with noise (N = 32, t = 1), largest CFL tried that stays stable:

| Convection | Basilisk BCG | `IMEXBDF2NS` | `IMEXRKNS` (ARS(3,4,3)) |
| --- | --- | --- | --- |
| central, fd2 | ≥ 1.5 | 0.7 | ≥ 2.0 (error 2.6e-2) |
| central, FCCD | — | 0.3 (0.5: error 1.6e-2) | ≥ 2.0 (error 5.9e-4) |
| FUCCD4 | — | 0.3 | 0.7 |
| UCCD6 | — | 0.05 | 0.1 (real-axis bound of the explicit hyperviscosity) |

Viscous Taylor–Green (μ = 0.01, t = 0.5), largest dt meeting a target error
over N = 8…64 and CFL = 0.025…2:

| Scheme | 1e-2 | 1e-3 | 1e-4 | 1e-5 |
| --- | --- | --- | --- | --- |
| Basilisk BCG, fd2 | 6.3e-3 | 7.8e-4 | — | — |
| BDF2, central fd2 | 3.1e-2 | 1.6e-2 | — | — |
| BDF2, central FCCD + CCD viscosity | 6.2e-2 | 3.1e-2 | 2.2e-2 | 6.3e-3 |
| RK343, central FCCD + CCD viscosity | 1.2e-1 | 6.2e-2 | 3.1e-2 | 3.1e-2 |
| BDF2, UCCD6 | 1.3e-2 | 6.3e-3 | 3.1e-3 | 1.6e-3 |
| RK343, UCCD6 | 1.3e-2 | 1.3e-2 | 6.3e-3 | 1.6e-3 |

At the same dt RK343 is more accurate (N = 64, CFL 1: 2.6e-6 against
6.2e-5), but a step costs about 4.5× more. With viscosity the wall time to a
given error is about the same: N = 64, 5e-6 takes 3 s (RK, CFL 2) and 4 s
(BDF2, CFL 0.3). RK pays off where stability limits the step, i.e. at low
viscosity. Both steppers keep the O(dt h^p) error of the approximate
projection: the RK error grows linearly with dt (Stokes: 3rd order).

### Face-native state (`face_native=True`)

```python
ns = IMEXRKNS(grid, ..., face_native=True)   # or IMEXBDF2NS(..., face_native=True)
```

The projected face velocity is the state. Cells are its reconstruction
`R_h` (`face_to_cell`: 4th order with FCCD) and are used only to evaluate the
terms (TwoPhaseFlow paper §11b2: `D_f f = 0`, `u = R_h f`). The predictor is
solved on cells, and only its increment is interpolated to the faces. The
non-invertible `R_h`/`P_f` round trip therefore never touches the state.
This removes the `O(dt h^p)` error of the approximate projection.

| Viscous Taylor–Green, IMEX-RK + FCCD, N = 16 / 32 / 64 | cells | faces |
| --- | --- | --- |
| cell state, CFL 0.1 | 2.6e-4 / 8.5e-6 / 2.7e-7 (5.0) | 3.7e-4 / 2.0e-5 / 1.1e-6 (4.2) |
| cell state, CFL 1.0 | 2.7e-3 / 8.6e-5 / 2.7e-6 (5.0) | 1.5e-3 / 5.5e-5 / 2.2e-6 (4.7) |
| face state, CFL 0.1 and 1.0 (identical) | 5.4e-4 / 3.5e-5 / 2.2e-6 (4.0) | 1.1e-4 / 7.0e-6 / 4.5e-7 (4.0) |

* Inviscid, noisy Taylor–Green, N = 32, t = 1, IMEX-RK + FCCD: the error is
  5.5e-5 for every CFL from 0.1 to 2.0, against 3.1e-5 … 5.9e-4 with the
  cell state. CFL 2.5 fails (measured again with the 4th-order `D_f`: 5.5e-5
  up to CFL 2.0; with the plain face difference CFL 3 failed).
* IMEX-BDF2 + fd2: self-convergence in dt goes from 1st order back to 2nd.
* Viscous Taylor–Green, N = 64, t = 0.5, wall time on the GPU:
  - IMEX-BDF2, cell state, CFL 0.2: 2.1e-6 in 160 steps, 6.9 s;
  - IMEX-RK, face state, CFL 2: 1.5e-6 in 16 steps, 3.3 s.
* What it costs: the cell values carry the `R_h` error. With FCCD's 4th-order
  `face_to_cell` the cell state is more accurate on cells at a small step
  (5th against 4th order).
* `reconstruction="ccd"` is a CCD-type `R_h`: no wider stencil, derivatives
  instead. The faces along an axis form a nodal line with the walls on its end
  nodes. A CCD solve on that line gives the face jet `(f, f′, f″)`. Its
  interior rows are Chu & Fan's; its wall rows stay on nodes 0–2, the interior
  stencil width (`tools/derive_face_ccd.py`): `f″` is 3rd order there and,
  coupled through an implicit `f″₀`, `f′` 4th order. The cell value is the
  quintic Hermite midpoint of its two faces,
  `(f_L + f_R)/2 + 5h/32 (f′_L − f′_R) + h²/64 (f″_L + f″_R)`. That is 6th order
  inside and 5th at walls. On its own at N = 128 it is 3.0e-13 periodic
  (6-point Lagrange stencil, `reconstruction=6`: 6.8e-11) and 2.5e-10 with
  walls.
* Wall rows through node 3 would make `R_h` 6th order at walls too, but they
  changed no Navier–Stokes result. Taylor–Green in a free-slip box, face
  state, N = 16 / 32 / 64, cell error: 1.8e-5 / 1.1e-6 / 6.8e-8 (wide) and
  1.7e-5 / 1.1e-6 / 6.8e-8 (compact); FCCD's `face_to_cell` gives 1.9e-7 at
  N = 64 (all with the earlier wide cell closures; with the compact ones of
  *Wall closures* below the compact `R_h` gives 1.6e-5 / 1.0e-6 / 6.5e-8). Wider one-sided rows have larger coefficients (largest row sum 4.6
  against 3.3), so they were dropped: wall rows keep the interior width and
  give up an order.
* In the face-state (periodic) Taylor–Green (N = 64, CFL 1) both `R_h` take
  the cells from 2.2e-6 to 8.0e-7, the level of the faces. The floor is now
  the 4th-order face operators (FCCD). The faces themselves go from 4.5e-7 to
  8.0e-7, because the cell values feed back into the terms; the largest error
  still falls by 2.75×.
* Lid cavity Re = 1000, N = 64, CFL 1: E(1.1) = 0.009257 (IMEX-RK, face
  state); every variant lies within 0.00913–0.00926.

### Implicit UCCD6 hyperviscosity (`implicit=True`)

```python
scheme = build_scheme({"operators": {"face": "fccd", "cell": "ccd"},
                       "terms": {"convection": "uccd6", "implicit": True, "viscosity": "ccd"}})
```

The explicit hyperviscosity caps UCCD6 at the real-axis bound,
`σ ω₂(π)⁸ CFL ≤ 4/3` (EXT2) or `≤ 2.79` (RK). The paper also says UCCD6 needs
an implicit treatment (§4.5), but integrates it explicitly in the NS.

With `implicit=True` the term `H u = Σ_k c_k D2_k⁴ u` is solved with the
viscous step, `(I − τV + τH)u = r`. The coefficients `c_k = σ max|u_k| h⁷`
are frozen at `uⁿ`. Every 1-D factor has a real spectrum; with walls one
eigenvalue is slightly negative (−1.66/h⁸ Dirichlet, see *Wall closures*),
a growth rate 1.7σ|u|/h, so the implicit term is stable up to that. The viscous
defect correction applies `H` exactly in its residual. Its preconditioner is
the viscous multigrid followed by `(I + τH)⁻¹` by fast diagonalization
(per-axis eigenvectors; condition ≈ 5e5 with walls, hence only as a
preconditioner).

| Case (N, t) | explicit H | implicit H, cell state | implicit H, face state |
| --- | --- | --- | --- |
| Inviscid noisy Taylor–Green (32, 1), largest stable CFL tried | 0.1 | 1.5 (2.0: 8e-3) | 2.0 (5.4e-5 at every CFL) |
| Viscous Taylor–Green (64, 0.5): error / steps / GPU wall time | CFL 0.1: 3.2e-7 / 320 / 48 s | CFL 1: 3.2e-6 / 32 / 7.2 s | CFL 2: 1.5e-6 / 16 / 4.0 s |
| Lid cavity Re = 1000 (64, 1.1): E / steps / time | CFL 0.07: 0.009221 / 1006 / 130 s | CFL 1: 0.009249 / 71 / 12 s | CFL 2: 0.009246 / 36 / 7 s |

At the same step (CFL 0.1) the implicit and explicit results coincide
(3.21e-7). A viscous solve then takes 1, 5 or 8 corrections at CFL 0.1, 1
and 2. IMEX-BDF2 with the implicit hyperviscosity stays at CFL 0.3, which is
EXT2's limit for the CCD advective part.

## Convection: UCCD6 / FUCCD

```python
scheme = build_scheme({"operators": {"face": "fccd", "cell": "ccd"}, "terms": {"convection": "uccd6"}})
ns = IMEXBDF2NS(grid, periodic=(0, 1), ops=scheme.face, convection=scheme.convection)
```

From TwoPhaseFlow paper §4.5 (`04d_uccd6.tex`) and §4.7 (`04e1_fuccd.tex`), with
σ = 1e-3 as there. FUCCD takes the projected face velocity `uf` as the face
speed (the paper's choice; `face_velocity="interpolated"` gives TwoPhaseFlow's
`P_f u` sampling).

| Check | central (FCCD flux) | UCCD6 | FUCCD₄ |
| --- | --- | --- | --- |
| Tendency vs exact, periodic, N = 16…128 | 2nd order (`D_f`) | 6.4–7.1 | 2nd order (`D_f`); face fluxes 4th |
| Tendency vs exact, Dirichlet walls | 2nd order | 5.6–6.3 (product `u_k u_j` with Dirichlet wall data) | 2nd order |
| Explicit (EXT2/BDF2) stability bound, σ = 1e-3 | — | CFL ≤ 0.157 per axis (`σ ω₂(π)⁸ CFL ≤ 4/3`, sharp: 0.9× stable, 1.1× blows up) | CFL ≤ 0.19 (`μ₄(π) = 6936.3`, matches the operator's eigenvalues; 0.27 and 4954.5 with the plain face difference) |
| Inviscid Taylor–Green, IMEX-BDF2, FCCD ops, N = 64 | 1.90e-7 (5th order) | 3.55e-7 (5th) | 1.90e-7 (5th) |
| Lid cavity Re = 1000, N = 64, t = 1.1 energy vs lid.ref | 0.21 % | 0.92 % (543 steps) | 0.25 % (315 steps) |
| Inviscid double shear layer, N = 64, t ≤ 1.5 | energy +13 % (t = 1.0), max\|u\| 3.95 | energy decreases, max\|u\| 1.65 | energy decreases, max\|u\| 1.63 |

The point-value order of the conservative forms is that of the face difference
`D_f F = (F_{i+1/2} − F_{i−1/2})/h` (2nd order), the same structure as
TwoPhaseFlow's `face_divergence`; the paper's 4th-order claim is for the face
values. The adaptive step of `IMEXBDF2NS` is capped by the term's
`max_stable_dt`; a fixed step above it warns.

With viscosity the Taylor–Green error is limited by the fd2 implicit viscosity
(Basilisk `viscosity()`), whatever the convection and the face operators:
μ = 0.01, N = 64, |u − exact| = 8.1e-5 (fd2 ops) and 6.45e-5 (FCCD ops, all three
convection terms), 2nd order; without viscosity FCCD gives 1.9e-7 against 3.4e-5
for fd2. `CCDViscosity` (next section) removes that limit.

## Viscosity: CCD full stress by defect correction

```python
scheme = build_scheme({"operators": {"face": "fccd", "cell": "ccd"},
                       "terms": {"convection": "uccd6", "viscosity": "ccd"}})
ns = IMEXBDF2NS(grid, ..., ops=scheme.face, convection=scheme.convection, viscous=scheme.viscous)
```

`CCDViscosity` (TwoPhaseFlow paper §6.3 `06d_viscous_3layer.tex`, §7.4
`07b_defect_viscous.tex`) solves `A_H u = u*` with `A_H = I − dt/ρ L_H`,
`L_H u = ∇·(μ(∇u + ∇uᵀ))` with CCD, correcting with Basilisk's fd2 viscosity
multigrid (`A_L`) under GCR; the stopping test is on the `A_H` residual.

`L_H` comes in two forms. `layered` is the paper's layers A/B/C literally
(CCD velocity gradients, cell stress, CCD divergence of the stress).
`split` (the default) takes the same-axis term as
`∂_b(μ ∂_b u) = μ D₂u + (D₁μ)(D₁u)` and keeps A/B/C for the cross terms.
Both are the full stress, valid for variable μ. The CCD first derivative
has no grid-scale mode (its symbol is 0 at θ = π), so `D₁D₁` leaves that mode
untouched while `A_L` damps it most, and the layered correction stalls:

| Corrections to 1e-10, N = 64, walls, white-noise rhs | κ = νdt/h² = 0.1 | 1 | 10 | 100 | 1000 |
| --- | --- | --- | --- | --- | --- |
| `layered` | 20 | 65 | 213 | > 300 | > 300 |
| `split` | 13 | 18 | 20 | 22 | 23 |
| `split`, μ ∈ [1, 10] variable, N = 32 / 64 / 128 | 18 / 18 / 18 | — | 22 / 22 / 22 | — | 26 / 26 / 25 |

| Check | fd2 (`basilisk`) | CCD (`ccd`, split) |
| --- | --- | --- |
| `L_H u` vs exact, periodic / walls (μ constant or variable) | 2nd | 6.0 / 3.1–3.3 at the wall cells (layered: 6.0 / 2.8–3.0, 13× larger wall error) |
| Taylor–Green μ = 0.01, IMEX-BDF2, FCCD ops, N = 16 / 32 / 64 | 1.03e-3 / 2.55e-4 / 6.45e-5 (2nd) | 1.16e-4 / 3.30e-6 / 1.70e-7 (5.1, 4.3) |
| Corrections per viscous solve in that run | — | 1–2 |
| Lid cavity Re = 1000, E(t = 1.1), N = 64 (fine-grid value ≈ 0.00969) | 0.008872 | 0.009134 |
| Stokes, self-convergence in dt | 2nd | 2nd |

Lid-cavity energies at N = 32 / 64 / 128 / 256 (IMEX-BDF2, central convection,
dt = 0.25/N): fd2 ops + fd2 viscosity 0.007304 / 0.008872 / 0.009486 / 0.009694;
FCCD ops + CCD viscosity 0.008250 / 0.009134 / 0.009614 / 0.009676. The
corner singularity of the lid limits both to about order 1.5; `lid.ref`
(Basilisk, N = 64: 0.008904) is itself under-resolved at t = 1.1.

## Non-uniform (mapped) grids — step 4f-1: operators

```python
from basilisk_cupy.grid.mapping import TanhMapping, MonitorMapping
grid = CartesianGrid((64, 64), mapping=(TanhMapping(2.0), MonitorMapping(lambda x: 1 + 3 * np.exp(-((x - 0.3) / 0.08) ** 2))))
```

An axis is the image `x(ξ)` of the uniform computational axis (TwoPhaseFlow
paper §10). CCD and FCCD work in ξ and convert with `J = dξ/dx`:
`f_x = J f_ξ`, `f_xx = J² f_ξξ + J J_ξ f_ξ` (CCD), `G_x = J_face G_ξ` (FCCD).
The metric comes from the CCD/FCCD derivatives of the coordinates
themselves (Dirichlet closure with the wall coordinates), so that `d x/d x = 1`
holds to round-off. Neumann data are converted with the exact `dx/dξ` of the
map at the wall. FCCD faces stay centred in ξ, so the paper's `O(H³)`
off-centre faces (§10c) do not occur. fd2 is finite volume: the gradient
divides by the physical centre distance and the divergence by the cell width.
Ghost centres are mirrored about walls. `MonitorMapping` integrates the
monitor with the Boole rule and inverts it by Hermite interpolation; the
paper's trapezoidal construction would cap the map at O(Δξ²).

| Check (N = 16…128) | tanh × tanh, Dirichlet | tanh × tanh, Neumann | sine × sine, periodic |
| --- | --- | --- | --- |
| CCD `f′` / `f″` (walls: max over the wall cells) | 4.0–4.4 / 2.8–3.6 | 4.0–4.4 / 2.9–3.1 | 6.1 / 6.0 |
| FCCD face gradient / value / face→cell | 4.2–4.6 / 4.0 / 4.0 | 3.9–4.0 / 4.0 / 4.0 | 4.0 / 4.0 / 4.0 |
| fd2 face gradient / divergence | 2.0 / 2.0 | 2.0 / 2.0 | 2.0 / 2.0 |
| GCL `d x/d x − 1` (CCD / FCCD / fd2) | 9e-14 / 1e-14 / 0 | | |

CCD full stress (`CCDStress`, split) on tanh × monitor: 4.1–4.3 (wall cells).
Boundary layer `exp(−x/0.02)` at N = 32: the CCD derivative error drops from
1.4e-2 (uniform) to 3.3e-5 (tanh, β = 3, first cell 0.001); the earlier wide
wall closures gave 5.6e-3 and 8.6e-7 (see *Wall closures* below).

### Step 4f-2: solvers

* Multigrid on mapped grids: every level is the same map. The residual
  restriction is volume weighted (`r_c = Σ V r / V_c`). The relaxation is
  alternating zebra line Gauss–Seidel along the wall axes, one batched
  Thomas solve per colour. Basilisk's point red/black smoother stalls on
  stretched (anisotropic) cells: 52 cycles on tanh(β = 2) × tanh(β = 2),
  64², against 11 on a uniform grid. Lines bring it back to 10, also at
  β = 3. Uniform grids keep Basilisk's point smoother, its GPU kernels and
  CUDA graphs.
* FCCD Neumann wall faces return the datum exactly. Without that the
  4th-order face metric breaks the compatibility of pure-Neumann problems,
  and the defect correction stalled at 5e-3.
* Viscosity on mapped grids: `CCDViscosity` and the new `FD2Viscosity`
  (Basilisk's stencil structure, i.e. compact same-axis face fluxes and
  centred cross terms through the velocity ghosts, by defect correction).
  On a mapped grid `A_L` is the componentwise scalar fd2 Helmholtz.
  `BasiliskViscosity` stays uniform-only.

| Check (N = 16 / 32 / 64 / 128) | fd2 multigrid | FCCD residual + fd2 multigrid |
| --- | --- | --- |
| Poisson, Dirichlet, tanh × monitor | 2.0 order, 10–13 cycles | 3.6–6.8 (6.5e-3 / 5.6e-5 / 4.5e-6 at N = 16 / 32 / 64), 16–17 |
| Poisson, Neumann, tanh × tanh | 2.0, 13–14 | 3.9–4.0, 10–11 |
| Poisson, periodic, sine × sine | 2.0, 14–19 | 3.9–4.0, 10–12 |

Viscous defect correction on tanh(β = 2)², 32², white-noise rhs: 24–37
(CCD) and 15–21 (fd2) corrections for κ = νdt/h² = 0.1…1000. Decaying
channel mode u = sin(πy) on tanh(β = 2) in y, ν = 1, 20 backward-Euler
viscous steps to t = 0.1, against the time-discrete factor (1 + νπ²dt)^−20
(spatial error only), N = 8/16/32: FD2Viscosity 1.2e-2 / 3.7e-3 / 9.6e-4,
CCDViscosity 6.6e-4 / 1.3e-5 / 2.6e-7.

BCG, UCCD6/FUCCD and the CFL step still refuse mapped grids (step 4f-3).
On the GPU the line relaxation's sequential Thomas sweep is slow (one
launch per row); a cyclic-reduction solver is planned with 4f-3.

## Two-phase flow (M4) — step M4a: VOF advection

```python
from basilisk_cupy.interface.fractions import fraction
from basilisk_cupy.interface.vof import VOFInterface, VOFTracer, vof_advection
f = CellField.from_interior(grid, fraction(grid, lambda x, y: 0.04 - (x * x + y * y)), BoundaryConditions())
vof_advection([VOFInterface(f, [VOFTracer(cf)])], uf, dt, i)
```

Port of Basilisk's `geometry.h`, `myc2d.h`, `fractions.h` and `vof.h` (2-D, uniform grid):
PLIC with the Mixed Youngs-Centred normal, direction-split geometric fluxes, the
Weymouth & Yue `cc = (c > 1/2)` term, sweeps alternating with the iteration index, and
VOF concentrations. The operations follow the C code's order. `cases/reversed_vof.py`
(`src/test/reversed.c`, constant grid) reproduces `reversed.cref` to the printed digits:

| N | volume sum (t = 0 and T) | error avg / rms / max at t = T |
| --- | --- | --- |
| 32 | 0.124638306824 | 0.0605584 / 0.21841 / 1 |
| 64 | 0.125405298502 | 0.00992636 / 0.0733979 / 1 |
| 128 | 0.125600659213 | 0.00143235 / 0.017043 / 0.474599 |

The volume fraction stays in [−1.4e-16, 1 + 4e-16] and the VOF concentration within
8e-13 of 1. N = 128 (3723 steps) takes 28 s with cupy. With FCCD operators the
advecting velocity must be `ops.wall_free_flux(uf, periodic)` (see *Face divergence*).
Plan and notes: `docs/notes/12_two_phase.md`.

### Step M4b: two-phase properties, height functions, reduced gravity

```python
tp = TwoPhase(ns, f, rho1=1.0, rho2=0.1, mu1=mu, mu2=mu, vof_first=True)   # hooks into CenteredNS
tp.add_reduced_gravity(G=(0.0, 50.0))
```

Ports of `two-phase.h` (`alpha = 1/rho(f_face)`, `rho(f)`, `mu(f_face)`), `heights.h`
(height functions, multigrid version; the column propagation runs as one GPU kernel,
bitwise equal to the array path), `position()` from `curvature.h`, `iforce.h` and
`reduced.h`. `cases/gravity_wave.py` (`src/test/gravity.c`), relative RMS error of the
amplitude against Prosperetti's solution:

| points per wavelength | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- |
| lexicographic relaxation (as Basilisk's CPU build) | 0.126711 | 0.031758 | 0.00807759 | 0.00455815 |
| `gravity.ref` (Basilisk, CPU) | 0.126713 | 0.031758 | 0.00807759 | 0.00455815 |
| red/black relaxation (default) | 0.126717 | 0.0317753 | 0.0080898 | 0.00455964 |
| Basilisk built with `-DGAUSS_SEIDEL` (red/black) | 0.126716 | 0.0317752 | 0.00808982 | 0.00455964 |

Matching Basilisk needed three corrections of the port and one constant (found by building
Basilisk from the mirror and comparing the fields after the first step, which now agree to
1e-15 for both relaxations; `tests/data/`): Basilisk's `project()` solves to
`TOLERANCE/dt²` (`project(..., basilisk_tolerance=True)`, used by `CenteredNS`); its red/black
sweep starts with the odd cells (`i + j`); its CPU build relaxes lexicographically
(`linear.lexicographic.set_relaxation("lexicographic")`, fronts `2i + j = const`, exact for
the 9-point viscous stencil too); and its `pi` is 3.14159265358979
(`basilisk_cupy.constants.PI`), which decides whether a cell cut near a vertex gets a
volume fraction of exactly 1. A flat interface under reduced gravity stays at rest to 1.4e-17.
N = 128 (738 steps) takes 37 s with cupy (red/black).

### Step M4c: surface tension

```python
tp = TwoPhase(ns, f, rho1=1.0, rho2=1.0, mu1=mu, mu2=mu, vof_first=True)
tp.add_surface_tension(1.0)          # phi = sigma kappa, dt <= sqrt(rho_m Delta^3 / (pi sigma))
```

Ports of `curvature()` (`curvature.h`: height-function curvature, then a parabola fitted to
mixed heights, the 3x3 average, a parabola fitted to centroids; `parabola.h`) and
`tension.h`. The curvature agrees bitwise with Basilisk's on five shapes that use all four
methods (`tests/data`, printed by Basilisk built from the mirror). With accurate volume
fractions the largest relative error on a circle (R = 0.2) is 3.7e-2 / 4.9e-3 / 1.2e-3 at
N = 32 / 64 / 128, the level of Basilisk's `curvature.ref`; `fraction()` alone is only
O(h²) accurate and leaves an O(1) curvature error. `cases/capillary_wave.py`
(`src/test/capwave.c`), relative RMS error against Prosperetti's solution:

| points per wavelength | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- |
| lexicographic relaxation | 0.138643 | 0.0242378 | — | — |
| `capwave.ref` (Basilisk, CPU) | 0.13865 | 0.0242375 | 0.00639279 | 0.00226914 |
| red/black relaxation (default) | 0.138631 | 0.0242639 | 0.00638451 | 0.00232291 |
| Basilisk `-DGAUSS_SEIDEL` | 0.138638 | 0.0242618 | 0.0063841 | 0.00232294 |

The first step agrees with Basilisk to 1e-15 in every field; the differences above come from
round-off growing over the run (1e-14 after 50 steps). Basilisk's `init` calls `dtnext()`
before any event time is known: the first step keeps that `dt` and the next one is shortened
to reach the event (`CenteredNS.start()` now does the same). A static drop (R = 0.25,
sigma = 1, equal densities, N = 32) has a pressure jump of 4.038 (sigma/R = 4) and parasitic
velocities of 7.4e-3 (7.4e-4 of sigma/mu) after 10 steps.

### TwoPhaseFlow's conservative level set (CLS) against VOF

```python
from basilisk_cupy.interface.cls import CLSInterface
cls = CLSInterface.from_level_set(grid, distance, bc)   # psi = H_eps(distance), eps = 1.5 Delta
cls.advect(uf, dt)          # TVD-RK3, flux (P_f psi) u_f with FCCD face values, clipping, mass closure
cls.reinitialize(4)         # compression--diffusion (provisional; Ridge--Eikonal next)
```

On Basilisk's reversed vortex (T = 15) the sharp indicator `psi > 1/2` has an L1 error of
0.0707 / 0.0306 / 0.0139 at N = 32 / 64 / 128 (re-initialising every 10 steps: 0.0707 /
0.0306 / 0.0080), against 0.0606 / 0.0099 / 0.0014 for VOF on the same velocity. A periodic
translation gives a psi L1 error of 6.0e-3 / 5.4e-3 / 4.3e-3 (VOF 1.5e-3 / 3.4e-4 / 8.7e-5).
Mass is kept to 1e-13.

`cls.reinitialize()` defaults to the paper's standard re-initialisation on uniform grids, the
Ridge--Eikonal distance reconstruction in its xi-SDF form (zero crossings by linear
interpolation, distance to the nearest crossing, `psi = H_eps`, mass closed by a uniform shift
of `phi`). Measured: on an exact profile it moves psi by 4.5e-2 at every resolution (the
distance to crossing points along the axes overestimates an oblique interface's distance by up
to sqrt(2)); the distance to the polyline through the crossings (`distance="segments"`) moves
it by 3.6e-3 / 1.8e-3 / 9.0e-4 (N = 32 / 64 / 128). In passive transport both make the
results worse than no re-initialisation (reversed vortex every 10 steps, N = 64: 0.068 and
0.079 against 0.031). Notes: `docs/notes/13_cls.md`.

`cls.curvature()` is the paper's curvature from the derivatives of `psi` (CCD `psi_x`, `psi_xx`,
`psi_xy`, zero outside `0.01 < psi < 0.99`). Measured on a circle (max over `|phi| < eps` of
`|kappa - 1/r| R`): on the exact profile 6.3e-4 / 1.2e-3 / 2.4e-3 / 4.8e-3 (N = 64 / 128 / 256 /
512; the profile is 3 cells wide at every N, so the error grows like 1/h), 4.9e-7 from
`phi = H_eps^{-1}(psi)` at N = 128; after a periodic translation 0.39 / 0.61 / 0.81 (N = 32 / 64 /
128) without re-initialisation, 0.13 / 0.037 / 0.017 with compression--diffusion every 10 steps.
Notes: `docs/notes/14_psi_curvature.md`.

`TwoPhaseCLS(ns, cls, rho1=..., rho2=..., mu1=..., mu2=...)` couples the CLS interface to
`CenteredNS` exactly as `TwoPhase` couples VOF (properties from `psi` with arithmetic face
averages, CSF surface tension `sigma kappa grad psi` in `iforce.h`'s balanced-force face form).
Static drop (R = 0.25, N = 64 / 128 / 256): pressure jump 4.0230 / 3.9410 / 3.9228 with the
paper's band `psi_min = 0.01` (the gradient outside the band, 2%, carries no curvature) and
4.1299 / 4.0298 / 4.0067 with `psi_min = 1e-4`; parasitic velocities 3.2e-4 / 1.7e-4 / 1.3e-4
(VOF 4.2e-3 / 2.0e-3 at N = 64 / 128). Capillary wave (`cases/capillary_wave.py`,
`interface="cls"`): 0.355 / 0.315 / 0.236 at 8 / 16 / 32 points per wavelength (VOF 0.139 /
0.024 / 0.0064); the wave is slow by 39% / 17% / 7.1% in the half period, set by `k eps` alone
(the CSF force spread over the interface width). Notes: `docs/notes/15_cls_ns.md`.

`TwoPhaseCLS(..., pressure_jump=True)` is the paper's pressure-jump closure in finite-volume form
(ghost-fluid method): the jump `sigma kappa` enters the face gradient `G p - B(j)` at the
`psi = 1/2` crossings, and the face coefficients are those of phase-wise constant densities
(GFM `1/(theta rho_L + (1 - theta) rho_R)` on cut faces). Static drop (N = 32 / 64 / 128): jump
4.0091 / 4.0027 / 4.0010, parasitic velocity 3.3e-4 / 4.9e-5 / 8.6e-6, 1.1e-8 after 400 steps
(N = 64; VOF 6.1e-8). At density ratio 1000 tension's time-step bound is too large (it
diverges after 200 steps; half the step is stable). Capillary wave: 0.201 / 0.0933 / 0.0279 /
0.0130 at 8 / 16 / 32 / 64 points per wavelength (CSF 0.355 / 0.315 / 0.236; VOF 0.139 /
0.024 / 0.0064 / 0.0023). Notes: `docs/notes/16_split_ppe.md`.

The curvature error after transport comes from the transported interface, not from the curvature
formula: without re-initialisation the `psi = 1/2` crossings carry a grid-scale scatter of 2.2e-4
at every N. Compression--diffusion after every step makes the curvature converge (translation,
max error 0.202 / 0.0139 / 0.00305 at N = 32 / 64 / 128) but thins filaments (reversed vortex
0.171 / 0.137 / 0.0687). Height functions of `psi` or a smoothed copy do not help, and the
capillary wave with the GFM jump does not improve with an ideal curvature (0.193 / 0.107 /
0.0448). Notes: `docs/notes/17_curvature_transport.md`.

That interface error is the paper's plain face difference: `D_f` of the FCCD face fluxes is 2nd
order on point values, and with `eps = 1.5 Delta` its error `-(h^2/24) psi_xxx` is -0.93% of
`psi_x` at the crossing at every N, so the interface lags by about 0.9% of the distance
travelled. `CLSInterface(..., divergence="fccd")` subtracts `(h^2/24)(psi_xx u + 2 psi_x u_x)`
(face-line CCD derivatives; without `psi u_xxx`, so a projected velocity keeps `psi = 1`).
Translation, psi L1 error at N = 32 / 64 / 128: 6.0e-3 / 5.4e-3 / 4.3e-3 (paper), 1.15e-3 /
1.06e-3 / 9.8e-4 (corrected), 1.4e-4 / 1.1e-4 / 1.1e-4 (corrected, 6th-order face values).
Capillary wave with the GFM jump: 0.188 / 0.0639 / 0.0109 / 0.00209 at 8 / 16 / 32 / 64 points
per wavelength (VOF 0.139 / 0.0242 / 0.0064 / 0.0023). Notes: `docs/notes/18_cls_transport.md`.

At density ratios 100 and 1000 (equal viscosities, N = 64) the GFM drop diverged with tension.h's
time step: the explicit capillary loop sees CCD's curvature, whose answer to a grid-scale wiggle
is 48/5 per Delta^2 instead of 4 (2nd-order differences; the bound, also the paper's, has a
margin of about 1.6 for those and none for CCD). `TwoPhaseCLS(..., capillary_dt_factor=
CCD_CAPILLARY_DT_FACTOR)` (the default) multiplies the bound by sqrt(5/12); the parasitic velocity then decays
at every density ratio (3.9e-8 at t = 0.4, ratio 1000, N = 64). Notes: `docs/notes/19_capillary_dt.md`.

Checked by bisection on the static drop (`cases/capillary_dt_scan.py`, density ratio 100, mu = 0.1):
the stability limit, as a multiple of tension.h's bound, is 1.05-1.1 / 0.95-1.0 / 0.91-0.95 /
0.85-0.88 with the CCD curvature and 1.4-1.5 / 1.4-1.5 / 1.3-1.4 / 1.2-1.3 with 2nd-order
differences of `psi` (N = 32 / 64 / 128 / 256): their ratio, 1.45-1.49 for N >= 64, matches the
stiffness ratio sqrt(12/5) = 1.55, but the limits fall with N (and with viscosity and density
ratio), which `omega dt <= 2` does not explain; Basilisk's VOF stays at 1.2-1.4 for N = 64 and
256. sqrt(5/12) is below every limit measured (lowest 0.82-0.85). Notes:
`docs/notes/20_capillary_dt_check.md`.

The mode that grows is a grid-scale capillary wave (sign alternating cell by cell along the
interface, velocity confined to the two cells across it). The CLS transport (central FCCD) does
not damp it; making the transport more accurate makes it worse, and only freezing the interface
or compression--diffusion after every step (4 pseudo-steps) removes it: the limits are then >= 1.6
/ 1.6 / 1.6 / 1.4 (N = 32 / 64 / 128 / 256) and no longer fall with N, at the price of parasitic
velocities that no longer decay and of thinned filaments. Notes: `docs/notes/21_capillary_mode.md`.

### Static drop against Basilisk (figures)

`cases/static_drop_compare.py` runs the static drop (R = 0.25, sigma = 1, mu = 0.1, densities 1 / 0.1,
64^2) with VOF, CLS + CSF and CLS + GFM and plots density, velocity and pressure at t = 0.2 next
to Basilisk's own fields (`tools/basilisk/static_drop.c`): `docs/figures/static_drop_compare.png`
and `docs/figures/static_drop_compare_lines.png`. The VOF port differs from Basilisk by 2.5e-10 in
velocity (parasitic velocity 5.3e-7) and 5.1e-9 in pressure; CLS + CSF keeps parasitic velocities
of 4e-4, CLS + GFM decays like Basilisk (7.5e-7) with a pressure jump of 4.0030.
Notes: `docs/notes/22_static_drop_figures.md`.

`cls.reinitialize(n, method="acls2008" | "acls2017")`: ACLS re-initialisation with the normal of a
reconstructed distance (the polyline through the `psi = 1/2` crossings, in place of fast
marching). Chiodi & Desjardins' 2017 form differentiates `phi_map = eps ln(psi/(1 - psi))` and
balances a planar profile to round-off at any angle (the 2008 form leaves 8e-4 to 2e-3); on a
static circle of 20 cells, 1000 re-initialisations change psi by 1.1e-3 (2008: 3.2e-2). It needs a
quarter of the pseudo-time step, and in these tests it does not beat the FCCD compression--
diffusion: translation curvature 0.066 / 0.015 / 0.007 against 0.202 / 0.014 / 0.003 (N = 32 / 64
/ 128), reversed vortex every 10 steps 0.118 / 0.097 / 0.063 against 0.071 / 0.030 / 0.0083.
Notes: `docs/notes/24_acls.md`.

`cls.curvature(method="heights", heights_method="ccd" | "fd2")`: height functions of the `psi = 1/2`
crossings (cubic interpolation of `phi_map` along the columns), differentiated along the interface
by CCD or central differences. On an exact circle (N = 64 / 128 / 256) the rms error at the
crossings is 2.4e-3 / 1.7e-4 / 2.4e-5 with CCD, against 9.6e-4 / 3.5e-4 / 2.3e-4 for the curvature
of `psi`; column sums instead of crossings are off by 1-3% (the diffuse profile is skewed where the
interface is curved). In flows the gain is small: capillary wave 0.183 / 0.0496 / 0.0100 / 0.00478
(psi 0.188 / 0.0639 / 0.0109 / 0.00209), and CCD used up to the ends of a run (walls) diverges;
2nd-order heights let the static drop (density ratio 100) decay to 1e-11 with tension.h's step.
Notes: `docs/notes/25_height_curvature.md`.

`cls.reinitialize(n, method="acls-fccd")`: the 2008 ACLS flux `(eps grad psi . n - psi (1 - psi)) n` with
FCCD face operators (no logarithm, so CCD can be used). On a static circle of 20 cells, 1000
re-initialisations change psi by 7.2e-4 (compression--diffusion 1.1e-3, 2nd-order ACLS 2008 3.2e-2),
explicit pseudo-steps are stable up to twice the usual step; backward Euler by defect correction
(2nd-order `div(eps n_a^2 grad)`, normals frozen) converges only up to four times. With the GFM drop
(density ratio 100) the grid-scale capillary mode of docs/notes/21 is removed by compression--diffusion
(isotropic diffusion), not by ACLS (diffusion along `n` only). Figures: `docs/figures/reinit_*.png`.
Notes: `docs/notes/26_acls_fccd.md`.

`TwoPhaseCLS(..., implicit_tension=theta)`: semi-implicit surface tension (Hysing 2006, isotropic
surface Laplacian) on the transport velocity: after the projection each component of `uf` solves
`u/alpha - div(theta dt^2 sigma |grad psi| grad u) = u*/alpha` (conjugate gradients on the face grid)
and is projected again. The GFM drop at density ratio 100 is then stable at tension.h's step
(factor 1, where the explicit loop grows) for N = 64-256 with theta = 4 (theta = 1: N = 64 and 128);
adding the same term to the predictor's viscous solve, or smoothing `uf` before the projection, does
not work. The capillary wave loses some accuracy (16 points per wavelength: 0.0639 -> 0.0660 / 0.0718
for theta = 1 / 4). Figure: `docs/figures/implicit_tension.png`. Notes: `docs/notes/27_implicit_tension.md`.

Interface width: with `eps = c Delta`, c = 1.5 (the paper's) leaves only three cells for the transition,
so the compact operators stall. At c = 2 / 3 / 4 the ACLS flux on a planar profile drops from 4.1e-4 to
1.3e-4 / 1.8e-5 / 4.6e-6, the curvature of an exact circle (N = 128) from 1.2e-3 to 1.2e-4 / 6.2e-6 /
9.7e-7, the psi error after a translation (N = 128) from 1.1e-4 to 3.9e-5 / 1.0e-5 / 4.2e-6; but where
the drop is only a few widths across (N = 32) the curvature error rises to 0.3-0.7, the capillary wave
does not change (0.064 at 16 points per wavelength for every c) and neither does the grid-scale
capillary instability. Figure: `docs/figures/eps_width.png`. Notes: `docs/notes/28_eps_width.md`.

The capillary wave's remaining error (CLS + GFM 0.0639 / 0.0109 at 16 / 32 points per wavelength against
VOF's 0.0243 / 0.0064) is under-damping: decay per period 0.7247 / 0.6992 against Prosperetti's 0.692,
converging at 2nd order (CLS is better than VOF at 64 points, 0.0021 / 0.0023). The amplitude reading,
mass closure, clipping, time step, jump position and curvature (even an exact one) do not change it.
Inviscid, VOF's transport damps the wave by 2.9 % per period and CLS's by 0.6 %: the interfacial vorticity
layer (sqrt(2 nu / omega) = 0.057, 0.9 / 1.8 cells) is under-resolved, and VOF's numerical dissipation
happens to make up for it. Figure: `docs/figures/capwave_damping.png`. Notes: `docs/notes/29_capwave_damping.md`.

Confirmed by scaling the viscosity (x0.5 / 1 / 2 / 4) at 16 / 32 / 64 points per wavelength against the normal
mode of two identical viscous fluids (`cases/capwave_modes.py`, which matches Prosperetti at the original
viscosity): the CLS damping-rate error depends on delta / h alone (-22 % at 0.65, -5.5 % / -4.8 % at 1.30
from two different grids, within 1 % above 2.5), the period error on the points per wavelength alone.
Figure: `docs/figures/capwave_layer.png`. Notes: `docs/notes/30_vorticity_layer.md`.

`CenteredNS(..., viscous=CCDViscosity())` solves the implicit viscous step with the CCD full stress (defect
correction on Basilisk's viscous multigrid). On a Taylor-Green flow with kx != ky it stays 2nd order with
Basilisk's face operators (the projection and the face interpolation set the order) and becomes 4th order
with FCCD faces as well (8.5e-4 / 5.7e-5 / 3.6e-6 at N = 16 / 32 / 64). On the capillary wave (GFM, fd2
faces) it does not change the damping: FCCD faces would be needed, and they cannot cross the pressure jump
without the paper's jump-corrected gradient and HFE. Figure: `docs/figures/ccd_viscous.png`.
Notes: `docs/notes/31_ccd_viscous_centered.md`.

The paper's jump-corrected face gradient `G_Gamma(p; j) = G p - B(j)` in its smooth-pressure form:
`TwoPhaseCLS(..., jump_mode="smooth")` solves for `p~ = p - H j_ext` (`j_ext` the jump at the nearest
crossing, so `p~` and its normal derivative are continuous for equal densities) with the face acceleration
`alpha_f (B(j) - D_f(H j_ext))`, so that FCCD faces (`CenteredNS(ops=FCCDFaceComplex(), viscous=CCDViscosity())`,
CLS `divergence="full"`) never cross the jump. Static drop (N = 64): parasitic velocity 4.1e-5 against 4.0e-3
with FCCD across the jump (fd2: 4.4e-5). Capillary wave: 0.0419 / 0.0082 at 16 / 32 points per wavelength
(fd2 faces 0.0639 / 0.0109), mostly from the period; the damping error barely moves. Figure:
`docs/figures/fccd_projection.png`. Notes: `docs/notes/32_fccd_projection.md`.

A linear model of CenteredNS's capillary loop (`cases/coupled_stability.py`: the interface moves with the
previous velocity, the predictor damps the previous step's force with the viscosity and removes it, the new
force enters with the projection) gives `a <= min(2(1+b)/(2-b), (1+b)/(1-b))`, `a = (omega dt)^2`,
`b = 1/(1 + d dt)`: the limit falls from omega dt = 2 to 1 as the viscosity grows, as measured (static drop,
N = 64: 1.60-1.65 times tension.h's step at mu = 0, 1.00-1.05 at mu = 1). With the force inside the implicit
viscosity the model gives `a <= 4 + 2 d dt`. Viscous operators alone: projected white noise decays alike with
fd2 and the CCD split form (E/E0 1.2e-3 after 40 steps), grows with the layered D1 D1 form (7.8).
Figure: `docs/figures/coupled_stability.png`. Notes: `docs/notes/33_coupled_stability.md`.

`CenteredNS(..., coupled_iterations=K)` computes the new acceleration first and solves the viscosity on
`u + dt g`, `g` from the new acceleration and the latest pressure, then projects (K outer iterations).
As the model predicts, the viscosity then raises the stable step instead of lowering it (static drop,
equal densities, N = 64, multiples of tension.h's step: 1.44-1.66 / 1.66-1.88 / 2.09-2.31 / 2.53-2.75 at
mu = 0 / 0.01 / 0.1 / 1, against 1.60-1.65 / 1.40-1.45 / 1.15-1.20 / 1.00-1.05), and N = 128 does not lower
it; the accuracy is unchanged and the capillary wave runs at four times the step. Not at density ratio 100.
Figure: `docs/figures/coupled_viscous.png`. Notes: `docs/notes/34_coupled_viscous.md`.

`cases/step_jacobian.py` linearises one whole step (psi, u, uf, p, g; matrix-free central differences,
Arnoldi, the pressure gauge and the total psi deflated). With the solvers at 1e-14, the factor where the
leading |lambda| crosses 1 falls inside the measured stability bracket in all eight cases checked (static drop,
N = 32, density ratios 1 and 100, K = 0, 1, 2 and converged). At density ratio 100, K = 1 fails through a band of
oscillatory modes (|lambda| 1.19, arg 0.22 pi at 1.6 x, on the oblique parts of the interface), not the
capillary sawtooth (arg = pi): a lagging pressure leaves `(B - I) dt alpha grad dp` after the viscous solve, which
the projection does not remove, and it grows with the gas-side alpha (0.039 / 0.70 / 8.1 / 46.5 relative at
density ratios 1 / 10 / 100 / 1000; viscosity ratio alone: 0.0026). `coupled_tolerance=` stops the outer
iterations when `dt |g_{k+1} - g_k|` falls below it; converged, density ratio 100 at N = 64 is stable up to
1.8-2.0 x (K = 1: below 1.0) with 4-5 iterations per step. Figures: `docs/figures/step_jacobian.png`,
`docs/figures/step_jacobian_modes.png`. Notes: `docs/notes/35_step_jacobian.md`.

The outer iterations now report and control their convergence: `coupled_criterion="change"` (`dt |g_{k+1} - g_k|`)
or `"residual"` (the momentum residual, which is exactly `(dt^2/rho) L (g_{k+1} - g_k)` and is 4-28 times the
change at density ratios 100-1000 because of the stiff gas viscosity, while the velocity error stays about half
the change), `coupled_rtol=` (relative to the first iteration), `coupled_on_failure="warn"|"raise"|"ignore"` and
`coupled_failures`. The lagging-pressure residue `P (B - I) w` splits into `[P, B] w + (B - I) P w`: on the
unstable mode 96 % is the second term (the cell-centred projection does not remove a face gradient averaged to
cells), not the commutator. Converged, the static-drop limit stays at 1.7-1.9 x tension.h's step (ratios 100 and
1000) and 2.1-2.3 x (ratio 1) for N = 16-128, while one iteration (K = 1) falls with N (1.75 / 1.28 / 0.93 at
ratio 100). Anderson acceleration of the pressure iterates (`coupled_anderson=m`) cuts the iterations by 35-50 %;
extrapolating the pressure (`coupled_predictor="linear"`) helps only with `TwoPhaseCLS(jump_mode="smooth")`,
where the jump is rebuilt from the moved interface. For a fixed physical time (oscillating drop, N = 32, ratio
100) Basilisk's splitting at 0.95 x is still faster (9.3 s against 22-31 s) and more accurate. Figure:
`docs/figures/coupled_solver.png`. Notes: `docs/notes/36_coupled_solver.md`.

## GPU (cupy)

On the GPU the multigrid hot loops run as fused `cupy.RawKernel`s
(`basilisk_cupy/kernels/`): red/black relaxation of the Poisson–Helmholtz and
viscosity problems, ghost-layer filling for constant Dirichlet/Neumann/periodic
conditions, restriction and prolongation. They reproduce the array path bitwise
(`--fmad=false`, same operation order; checked in `tests/test_gpu_kernels.py`).
Other conditions (callable values) fall back to the array path.

Each multigrid cycle is then recorded once as a CUDA graph and replayed
(`linear/cycle_graph.py`), which removes the ~10–20 µs host cost of every
launch. The cycle writes only into buffers allocated beforehand (allocation
is switched off while recording), and the Poisson, viscosity and
defect-correction problems are kept with their unknown field and reused with
refreshed coefficients, so the recorded graphs survive from one time step to
the next (dt and a constant ρ are read from device memory). For fd2
Poisson–Helmholtz and viscosity problems the graph also contains the residual
and its maximum norm (`kernels/residual_gpu.py`, warp-reduced `atomicMax` on
the bit pattern, exact), so one `mg_solve` iteration is one graph launch and
one 8-byte read; the nrelax heuristic and the stopping test stay on the host,
as in Basilisk. Results are bitwise those without graphs;
`BASILISK_CUPY_GRAPHS=0` turns them off.

Relaxation kernels launch threads for the cells of one colour only and use
32-bit indices when the arrays allow it. On a GeForce card the remaining cost
is double-precision arithmetic (FP64 runs at 1/64 of FP32): the divisions by
h and h² are kept, as in Basilisk, rather than replaced by multiplications
that would change the rounding.

Cell restriction sums the 2^d children in C order and divides by 2^d, as
Basilisk's `restriction_average`, on every backend.

Taylor–Green, ms per time step (RTX 3080 Ti vs one core of a Ryzen 9 5950X):

| Solver | N | numpy | cupy | speed-up |
| --- | --- | --- | --- | --- |
| `CenteredNS` (fd2) | 64 | 89.1 | 29.1 | 3.1 |
| `CenteredNS` (fd2) | 256 | 404.4 | 37.6 | 10.7 |
| `CenteredNS` (fd2) | 512 | 1332.7 | 51.7 | 25.8 |
| `IMEXBDF2NS` (FCCD) | 64 | 98.3 | 41.3 | 2.4 |
| `IMEXBDF2NS` (FCCD) | 256 | 567.4 | 51.4 | 11.0 |

3D Poisson (Dirichlet, tolerance 1e-8, 12 cycles), one solve:

| N | numpy | cupy | speed-up |
| --- | --- | --- | --- |
| 32³ | 75.0 ms | 7.6 ms | 9.9 |
| 64³ | 366.2 ms | 13.8 ms | 26.5 |
| 128³ | 4905.2 ms | 59.3 ms | 82.7 |

## Tests

```bash
pip install -e ".[dev]"      # add ",gpu" for cupy
pytest              # fast suite
pytest -m slow      # full lid-cavity run to steady state (~1 min)
```

Tests run on numpy; when cupy is importable every backend-parametrised test
(all solver, Poisson, CCD/FCCD, defect-correction and IMEX-BDF2 tests, and the
slow lid-cavity run) also runs on cupy, together with the kernel tests.

Why the layered CCD viscosity (`CCDViscosity(form="layered")`, the paper's literal D1 o D1) increased the energy
of projected white noise 7.8 times in 40 steps (`cases/layered_energy.py`, operators assembled as matrices):
with walls, layer A closes the velocity derivative with the Dirichlet condition and layer C closes the stress
derivative by extrapolation, so `L` is not symmetric. Its symmetric part has a positive eigenvalue (+12.7/h^2 at
N = 16), `||(I - kappa L)^{-1}||_2 = 8.7`, and the zero eigenvalue of the grid-scale modes (where the CCD first
derivative vanishes) is defective (nullity 4 for `L`, 5 for `L^2`), so the energy grows like a power of the step
count although `rho(A) - 1 = 8e-4`. With periodic boundaries the same composition is symmetric and nothing
grows; the defect correction converges and the projection only speeds the growth up (`rho(PA) = 1.048`). The
default split form has a negative symmetric part with walls and decays monotonically. Figure:
`docs/figures/layered_energy.png`. Notes: `docs/notes/37_layered_energy.md`.

Why the CLS capillary wave is under-damped on coarse grids (`cases/capwave_normal_mode.py`, the wave started on
the exact normal mode of two identical viscous fluids, so the amplitude is one damped cosine): the damping
error depends on delta / h alone (-27.8 / -16.4 / -9.1 / -3.8 / -2.0 % at 0.65 / 0.92 / 1.30 / 1.83 / 2.59) and
not on the time step, the CLS width, the order of the viscous and face operators (fd2, CCD, FCCD) or the jump
form; smearing the force (CSF) makes it much worse. The damping ratio equals, within about 1 %, the enstrophy of
the exact mode sampled at the cell centres over its true value: the vorticity has a cusp at the interface
(`[d_nn u_t] = d_t [p] / mu`) that cell values cannot carry, so that part of the dissipation is missing.
`1 / sqrt(1 + c (h / delta)^2)` with c = 0.376 fits all points. Figure: `docs/figures/capwave_layer_diag.png`.
Notes: `docs/notes/38_capwave_layer_diag.md`.

CLS and the sharp GFM jump on mapped grids (`CartesianGrid(..., mapping=(None, MonitorMapping(...)))`): the CLS
face difference divides by the physical cell widths, the mass uses the cell volumes, the GFM jump divides by
the centre distance (as the fd2 face gradient) and tension's step bound uses the smallest physical width
(re-initialisation, the smooth jump form, the `fccd`/`full` transport corrections, implicit tension and surface
viscosity still refuse mapped grids; momentum advection too, so the comparison runs Stokes). An identity map
reproduces the uniform grid to 1e-8. With 32 x 32 cells and the y axis refined alpha = 2 / 4 / 8 times about the
interface, the capillary-wave damping error drops from -20.6 % to -9.5 / -4.5 / -2.2 % (`cases/mapped_capwave_figures.py`),
but the line relaxation of the mapped multigrid makes it slower on the CPU than a uniform grid of the same
accuracy (43-51 s against 16 s for uniform 64^2 at -6.1 % and 58 s for 128^2 at -0.4 %). The static drop needs
eps from the coarsest cells the interface crosses. Figure: `docs/figures/mapped_cls.png`. Notes:
`docs/notes/39_mapped_cls.md`.

A jump-corrected viscous operator was tried for the vortex layer (`cases/jump_viscous.py`, IIM form): the kink
`[d_nn u_t] = d_t j / mu` is written as a divergence-free `J = H perp grad(-A chi d^3 / 6)` and
`mu (H L(J+) - L(H J+))` is added to the implicit viscous step. As an operator it removes most of the kink error
(fd2, tangential component near the interface: 0.31 -> 0.07), but on a frozen interface it helps only at
delta / h = 1.83 (6.5e-4 -> 3.5e-4) and hurts at 0.92, and with the moving interface (capillary wave) it is
unstable at N = 32 and 64 even at dt / 16: the tangential derivative of the curvature feeds grid-scale noise
back into the capillary loop. Not adopted. By-product: the height-function curvature lowers the damping error
much more (N = 64: -3.8 % -> -0.6 %; N = 32: -16.4 % -> -11.4 %), so the delta / h scaling of note 38 holds for
the psi curvature only. Figure: `docs/figures/jump_correction.png`. Notes: `docs/notes/40_jump_correction.md`.

Discrete dispersion relation of the capillary wave (`cases/capwave_jacobian.py`): one step's Jacobian about the
flat interface at rest, restricted to the fields cos kx / sin kx times a y profile (closed to 2e-5), gives the
scheme's eigenvalue directly (N = 32: -16.4 % damping, -3.6 % frequency, as the time integration). Swapping
one part at a time for an exact one: the exact linear curvature gives the same deficit (-16.6 %), and so do
dt / 4, the CCD viscosity and FCCD faces; moving the interface with the face velocity at the interface instead
of the CLS transport removes it (+3.8 %). The CLS transport moves the psi = 1/2 crossing with
`sum w_f v(y_f)`, weights 0.57 at the interface face and 0.23 at +-h (second moment 0.33 h^2), and v has a peak
of width delta at the interface, so the kinematic error is ~ (h / delta)^2. The normal-mode dispersion relation
with this discrete kinematic condition reproduces the deficit (-17.0 % against -16.6 % at N = 32). This corrects
notes 38 and 40: the deficit is kinematic, not the viscous resolution of the layer, and the height-function
curvature only cancels it. Figure: `docs/figures/capwave_theory.png`. Notes: `docs/notes/41_capwave_theory.md`.

A spectrally split CCD damping `gamma Q^T M Q` (`Q = I - (I + alpha L_h^m)^{-1}` from the CCD Laplacian; proposed
together with a high-wavenumber defect correction) was evaluated (`cases/split_hyperviscosity.py`): it is
energy-dissipative even with the non-symmetric wall closures, but it lowers the capillary wave's damping
(-16.4 % -> -18.9 % at gamma dt = 100, N = 32), because it trims the vortex layer that carries the dissipation,
and it does not stabilise the density-ratio-100 mode (|lambda| 1.189 -> 1.157; 7.3 % of that mode's energy lies
in Q's band, white noise 10.4 %). This damping term is not adopted; the defect correction and the structure-preserving parts of the proposal were not evaluated here. Figure: `docs/figures/split_hyperviscosity.png`.
Notes: `docs/notes/42_split_residual_eval.md`.

Surface tension as the adjoint of the CLS transport (`cases/adjoint_tension.py`): with the discrete area
`A = sum |G psi| V` and `mu = sigma dA/dpsi / V`, the face force `F = -psi_f G_f mu` does exactly the work that
the same face velocity removes from the surface energy (to 1e-14). It is far less accurate than the sharp GFM
jump (capillary wave, N = 32: -63.9 % damping, -32.8 % frequency against -20.7 % / -5.0 %; the error scales with
eps k, as the CSF force), and spreading the GFM jump with the CLS transport's own kinematic weights (an adjoint
pair of width h) also makes it worse (-25.9 % against -16.8 %). What matters is how narrow the kinematics and
the force are compared with the layer, not the adjoint pairing itself: sharp kinematics with the sharp jump
gives +3.8 %. Figure: `docs/figures/adjoint_tension.png`. Notes: `docs/notes/43_adjoint_tension.md`.

Sharp interface kinematics for CLS (`cases/velocity_extension.py`, a prototype; the library transport is
unchanged): the conservative transport by `uf` is kept and, in a band about the interface, the face-normal
velocity is replaced by its value at the foot point on the interface (`delta = chi (V - u . n) n`, built on the
faces and advected without compression). A uniform velocity gives `delta = 0` (identical to the transport).
Capillary wave (normal-mode start): -16.4 % -> +3.4 % damping and -3.4 % -> +0.5 % frequency at N = 32
(+3.5 % / +2.0 % at N = 64 / 128); reversed vortex 0.0139 -> 0.0084 (N = 128); mass and the static-drop jump
unchanged. Not yet met: the energy exchange is not exact (the corrected kinematics and the GFM force are not
adjoint), and static-drop spurious currents decay about 10 times more slowly. Figure:
`docs/figures/velocity_extension.png`. Notes: `docs/notes/44_velocity_extension.md`.

Energy consistency of the corrected kinematics with the GFM force (`cases/adjoint_kinematics.py`): for a frozen
psi the transport is linear in the face velocity, `psi_t = -T uf`, and `F_adj = T^T dE/dpsi / V_f` satisfies the
semi-discrete identity to 1e-14. Measured against the sharp-interface energy `sigma L(eta)` (the one the GFM jump
is consistent with), the work mismatch between `F_GFM` and `F_adj` predicts the default transport's damping
deficit (-19.7 % / -5.8 % predicted, -16.6 % / -4.7 % measured at N = 32 / 64); after the band correction it is
only -2 % and does not cause the remaining over-damping (+7.7 %, of which about half is the time step). The band
area `sigma A_h(psi)` is not the GFM's energy and explains neither damping nor frequency. No force correction is
needed. Figure: `docs/figures/adjoint_kinematics.png`. Notes: `docs/notes/45_adjoint_kinematics.md`.

Attribution of the over-damping left after the band correction (`cases/residual_attribution_figures.py`;
eigenvalues, N = 32, exact curvature): of +7.7 %, about 4.5 points are the time discretisation (+3.2 % as
dt -> 0, measured down to dt/64, first order from dt/16 on; the same mode is tracked, eigenvector overlap
>= 0.995), 2.1 points the fd2 viscosity (+1.1 % with the CCD viscosity as dt -> 0), and +1.1 % remains. Solving
viscosity, surface tension and projection together (converged coupled iterations) changes it by 0.1 point or
less, and there is no interaction between the viscosity and the splitting. Figure:
`docs/figures/residual_attribution.png`. Notes: `docs/notes/46_residual_attribution.md`.

Case C prototype (`cases/case_c.py`): viscosity, GFM force, projection and the band-corrected kinematics solved
together in each implicit stage (fixed point, about 3 iterations per stage), with BE, Crank-Nicolson and
L-stable SDIRK2. With the faces rebuilt from the cells every step (as CenteredNS does), the second-order
integrators do not change the time-step dependence (N = 32: CN +8.5 / +6.8 / +5.4 / +4.5 % at dt / 2 / 4 / 8,
CenteredNS +7.7 / +6.4 / +5.2 / +4.4 %): the per-step approximate projection dominates. Keeping the face velocity
gives clean second order but a different limit (+8.4 %), because the cell and face velocities then evolve
separately. Figure: `docs/figures/case_c.png`. Notes: `docs/notes/47_case_c_time.md`.

One velocity field with a consistent projection (`cases/single_velocity.py`, the linear capillary-wave system
as matrices): the cell-centred velocity with the exact projection `Pi_c = 1 - G_c (D_c G_c)^+ D_c`
(`D_c = D_f I`, `G_c = -D_c^T`) is an orthogonal projector (1e-15), its semi-discrete eigenvalue equals the
dt -> 0 limit of CenteredNS (+3.23 % fd2, +1.14 % CCD at N = 32), and Crank-Nicolson / SDIRK2 on it converge at
second order and reach that limit at the default step (+3.20 % / +1.11 %, against CenteredNS's +7.72 % / +4.43 %).
The static-drop balance is kept (div-free share of the GFM force 8.6e-4 against 8.1e-4). Caveat: in the cell
form checkerboard-modulated pressure modes have the same small eigenvalue as the smoothest mode. A MAC
velocity with these operators over-damps (+12.9 %). Figure: `docs/figures/single_velocity.png`. Notes:
`docs/notes/48_single_velocity.md`.

Summary of B, the capillary-wave damping work of notes 38-48 (`docs/notes/49_b_summary.md`,
`docs/figures/b_summary.png`): the damping deficit on coarse grids is set by the CLS interface kinematics (the
crossing moves with a velocity averaged over +-h), not by the order of the viscous or face operators; energy
consistency and physical accuracy are different properties; wavenumber alone cannot separate an unresolved
physical layer from numerical noise; the collocated approximate projection keeps higher-order integrators at
first order. Development stops here: the band velocity correction and the exact cell projection are kept as
experimental prototypes in `cases/`, high-wavenumber damping and the adjoint surface tension are dropped, MAC and a
full Case C are deferred. For damping within 1 %, raising the resolution (N = 128 for this wave: +0.5 %) is the
cheaper and surer route.

Paper review before the benchmarks (`docs/notes/10_paper_errata.md`, last section): chapter 14 does not run the
seven-stage step of §11b1 — the capillary wave transports a geometric cell fraction (swept volume) on an
interface-fitted grid rebuilt every step, and the oscillating drop integrates the linear Rayleigh–Lamb mode on a
closed-curve chart without coupling to Navier–Stokes (the paper's own `force_admissible=0`). The capillary wave's
amplitude ratio after one period, 0.7936, mixes damping with the phase lag of a 16-point wave (corrected in
`docs/notes/58_phase3_capwave.md`: frequency errors of 4-9.5 % alone bring the ratio to about 0.84; it is not a
damping rate 6.2 times the viscous one, as first stated), and its grid resolves the liquid vorticity layer with
delta/h = 0.20. The Rayleigh–Taylor growth rate is asserted, not fitted.

The paper's standard two-phase step as one combination (`docs/notes/50_two_phase_imex.md`,
`docs/figures/two_phase_imex.png`): `TwoPhaseIMEX(grid, phi0, rho1=, rho2=, mu1=, mu2=, sigma=, gravity=,
faces="fd2"|"fccd", convection="central"|"fuccd"|"uccd6", transport="projected"|"ab2")` is `IMEXBDF2NS` with
`TwoPhaseCLS` (sharp GFM) attached. A static drop stays at rest to t = 0.5 for density ratios 1 to 1000
(jump 4.0105 / 4.0030 at N = 32 / 64, mass to 1e-14), as with `CenteredNS`. On the capillary wave the paper's
stage 1 — psi moved by the frozen projected face velocity `u_f^n` — is first order in time: the damping error at
16 points per wavelength goes -18.8 / -15.9 / -14.4 / -13.6 / -13.2 / -13.0 % as the step is halved five times,
and moving psi with the AB2 midpoint velocity `(1 + w/2) u_f^n - (w/2) u_f^{n-1}` removes it (-12.0 ... -12.8 %,
the same limit as `CenteredNS`). The remaining -12.7 % is the CLS kinematics of B. Independent runs of the case
scripts are spread over CPU cores (`cases/parallel.py`).

Swappable time integration (`docs/notes/51_multistep_schemes.md`, `52_two_phase_imex_rk.md`): `IMEXMultistepNS(scheme=...)`
takes any multistep IMEX pair — `sbdf1`...`sbdf4`, `cnab2`, `mcnab2`, `cnlf`, or (`bdf<k>`/`am<k>`/`theta<x>`,
`ext<k>`/`ab<k>`) — with coefficients from Lagrange polynomials on the actual time levels (variable steps exact,
orders lowered at start-up); `sbdf2` reproduces `IMEXBDF2NS` to 1e-12. `TwoPhaseIMEX` adds the interface-transport
velocity (`frozen`, `ab2`, `ab3`, `pc` predictor-corrector) and the psi integrator (`ssprk3`, `ssprk2`, `heun3`,
`rk4`, `euler`); `TwoPhaseIMEXRK(tableau=...)` advances psi inside the stages of ARS(1,1,1), (1,2,1), (2,2,2),
(2,3,3), (3,4,3), (4,4,3). Measured with kx != ky: the approximate projection's cross term drops every scheme to
first order at N = 16 and vanishes by N = 64; the incremental pressure correction caps multistep schemes at second
order (sbdf3's error is 6.5 times sbdf2's), while IMEX-RK with a projection per stage reaches third order for
Stokes flow and stalls near 3e-6 with convection.

Equations (`docs/notes/53_equations.md`): the discrete equations as implemented, in one place, with the error
structure, the options and the correspondence to the paper's seven stages.

Re-initialisation with the paper's two closures (`reinit_method="xi_sdf_vw"`, `docs/notes/54_reinit_closures.md`):
the profile width that closes the diffuse mass is ill-conditioned for a nearly flat interface (eps_eff/eps = 3.96 /
0.25 from an exact profile at N = 32 / 64) and, used every 10 steps on a capillary wave, sits at the search bounds
and puts steps into the amplitude (RMS error 1.1-2.4 times); every re-initialisation also roughens psi
enough for its CCD curvature to scatter (band curvature 3.5...4.6 -> -6.3...18.0), shifting a static drop's jump by
+13 %.

Density-ratio projection with FCCD (`docs/notes/55_density_ratio_fccd.md`, manufactured `p_k = rho_k s + j0 H`): the
smooth form `p - H j_ext` is 4th order at equal densities (residual 1.3e-4 -> 5.3e-7, N = 32 -> 128) but does not
converge from a density ratio of 10; fd2's GFM is 2nd order at any ratio; switching the face gradient to fd2 near
the interface does not repair FCCD. A phase-wise closure of the CCD line systems (or the paper's HFE) is needed.

Phase 2, static drop compared three ways (`docs/notes/56_phase2_static.md`, `cases/phase2_static.py`): Basilisk's VOF
+ tension.h, `CenteredNS` + CLS/GFM and `TwoPhaseIMEX`, density ratios 1 to 1000, N = 32 and 64, to t = 1. All are
stable; the GFM jump error is 3.5-3.9 times smaller than VOF's (0.075 % against 0.29 % at N = 64; the paper's CSF
path reports 1.23 %), the peak parasitic velocity 25-90 times smaller, while VOF's decays further by t = 1; the
two time integrations differ by 1.5e-4 or less in the jump.

Phase 3, the paper's capillary wave (`docs/notes/57_water_air_stability.md`, `docs/notes/58_phase3_capwave.md`):
with water-air densities every CLS stepper grows unstable after 3-5 periods without re-initialisation (also at
density ratio 1 and at a quarter of the step; Basilisk's VOF decays physically), while the paper's xi-SDF every 10
or even 50 steps keeps it stable. Fitted against the two-fluid normal mode (beta = -0.803 1/s, omega = 134.34 1/s)
at 16 points per wavelength (amplitude from the column integral of phase 1): TwoPhaseIMEX with ab2 transport damps
0.5 times the physical rate with -9.3 % frequency, VOF 2.5 times with -4.0 % (1.4 and 1.3 times, -4.2 and -1.3 %,
at 32 points); the paper's own frozen transport amplifies (beta = +1.5). The paper's ratio at t = T falls in the
range of all methods (0.64-0.87) because of the phase lag, and depends on how the amplitude is measured.
The other three benchmarks (`docs/notes/59_phase3_drop_bubble.md`, `docs/figures/phase3_benchmarks.png`): the
oscillating drop's frequency is within 3 % of Rayleigh-Lamb for every method, but with psi's CCD curvature the CLS
amplitude grows even with xi-SDF every 10 steps (re-initialisation roughens the curvature, note 54) and stops with
height-function curvature; the rising bubble runs to 0.06 s with re-initialisation (without it, it blows up at
0.039 s, where the paper reports its unresolved breakdown), CLS and VOF agree to 1 % on the centroid while the paper
rises about 17 % more and its mean rise velocity is inconsistent with its own centroid; the Rayleigh-Taylor linear
growth rate is 1.721-1.731 against 1.754 for the viscous, capillary normal mode (the paper's 1.78 omits both).

Verdict on the paper (`docs/notes/60_paper_verdict.md`): fifteen claims checked against measurements, with the
recommended configuration of this port: SBDF2, ab2 interface transport, xi-SDF re-initialisation every 10 steps,
height-function curvature for closed interfaces, fd2 GFM faces, tension.h's step times sqrt(5/12), and a
volume-change projection tolerance for dimensional problems.

Phase-wise CCD projection for a density ratio (`docs/notes/61_phase_ccd.md`): `TwoPhaseIMEX(faces="phase-ccd")` closes
the CCD line systems at the cut faces (extrapolation closures), adds one-sided Taylor terms to the GFM difference on
cut faces and interpolates the jump at the crossings with CCD Hermite data; stable at density ratio 1000. On a static
drop the jump error is 3.5-4.9 times smaller on coarse grids (5.4e-4 against 2.6e-3 at N = 32) but levels off at
1.7e-4 by N = 128, where the curvature error appears to dominate; on the paper's capillary wave the frequency
improves slightly and the damping grows. It costs 2-4 times fd2's GFM on the CPU; fd2 stays the default.


Stage forces in IMEX-RK and the paper's code (`docs/notes/62_rk_force_weights.md`): `TwoPhaseIMEXRK(force_weights="scheme")`
mixes the stage jump accelerations with the implicit weights, which removes the first-order step dependence of the
2nd- and 3rd-order tableaux on the capillary wave (ars222: -5.8 / -9.3 / -11.0 % becomes -12.55 / -12.63 / -12.68 %),
as `force_weights` does for Crank-Nicolson. The paper's own implementation at its current commit stops in the first
step of each chapter-14 benchmark configuration at one of its built-in admission checks.

Curvature as the accuracy floor and VOF on the IMEX steppers (`docs/notes/63_phase_ccd_factors.md`,
`docs/notes/64_vof_imex.md`): with the exact curvature the static drop balances to round-off for every face
operator, so its whole error comes from the curvature. The curvature of the logit phi (`curvature_kw={"source": "phi"}`)
with `faces="phase-ccd"` removes the N = 128 floor (jump error 4.9e-4 / 4.7e-5 / 1.0e-5 at N = 32 / 64 / 128, 27 times
below the default), but on moving interfaces it does not help: the oscillating drop's amplitude still grows with fd2,
and phase-ccd blows up on the water-air drop whatever the curvature, step, tolerance or transport (stable at density
ratio 1 and 10). `TwoPhaseIMEX(interface="vof" | "vof-gfm")` runs Basilisk's VOF (PLIC transport, height-function
curvature) on the IMEX steppers, with tension.h's CSF or with the sharp ghost-fluid jump; both keep the mass to
round-off and are stable at density ratio 1000, and their static-drop jump error (1 % at N = 32) is set by the heights'
curvature, not by how the force enters. CCD's viscous operator on the VOF's discontinuous viscosity grows parasitic
currents at N = 64 (a halved step does not help), so the VOF interfaces default to the fd2 viscous operator; with it,
VOF on SBDF2 + ab2 matches Basilisk's VOF on the paper's capillary wave and drop (frequency errors -1.33 % / -1.04 % at
N = 64, three times smaller than the CLS's), while the ghost-fluid variant is less accurate on moving interfaces.

The cell-centred correction at a density ratio (`docs/notes/65_cell_coefficient.md`): the VOF ghost-fluid jump lost
accuracy on moving interfaces because the cell-centred velocity correction averaged the face accelerations with the
GFM coefficient, handing the light cells the heavy side's mass (with equal densities the GFM beats the CSF:
frequency error -0.39 % against -1.28 % at N = 64). `cell_coefficient="mean"` rescales the net face force to
two-phase.h's 1/rho(f_face) before the average, which keeps the static balance; it is the default of
`interface="vof-gfm"` and brings the capillary wave and drop to the CSF's accuracy. For the CLS it overshoots (the
frequency error changes sign), so the CLS keeps `"gfm"`; its frequency error turns out to depend strongly on the
density the cells inside the psi band see.

VOF curvature and phase-wise CCD faces (`docs/notes/66_vof_curvature.md`, `docs/notes/67_vof_phase_ccd.md`):
Basilisk's `fraction()` interpolates the level function linearly on the cell edges, which leaves a 5 % curvature
noise that does not converge with the grid; `fraction(..., refine=k)` averages k x k sub-cells (`vof_refine`) and
removes most of the static drop's parasitic currents. `vof_curvature="ccd"` differentiates the interface position
of every column (from Basilisk's heights) by CCD along runs of columns: far more accurate than tension.h once the
radius of curvature exceeds about 30 cells (1/54 of its error at N = 256 on a circle), and it lowers the capillary
wave's frequency error, but it needs the capillary step times sqrt(5/12). `interface="vof-gfm"` now runs with
`faces="phase-ccd"`, its transport velocity projected once more with fd2's ghost-fluid operator so that vof.h sees
a face velocity free of fd2 divergence. Phase-ccd's excess damping of moving interfaces (only with a density ratio)
came from the one-sided Taylor terms on the cut faces, added for third order on a static manufactured solution:
without them (`phase_ccd_taylor=False`, the VOF's default) VOF-GFM with phase-ccd faces is the most accurate
combination so far (frequency errors -0.48 % on the capillary wave and -0.04 % on the drop at N = 64), at four
times the static drop's jump error. The phase-ccd blow-up of the water-air drop also stops when the cell-centred
correction takes the mean coefficient on the cut faces (`cell_coefficient="cut"`); the CLS keeps its defaults.

The CLS's cell density in the viscous solve (`docs/notes/68_cls_cell_density.md`): the oscillating drop's damping
of about four times the 2-D viscous mode came from the implicit viscous solve dividing by the band's diffuse
density rho(psi). `cell_density="sharp"` (rho1 or rho2 by the side of psi = 1/2; the face viscosity and CCD's
viscous operator unchanged) brings the drop's damping to 0.84 times the mode's and the frequency errors of the
capillary wave and the drop to the VOF's level (-1.26 % and -1.38 % at N = 64, against -4.22 % and -3.38 %). It is
the default since `docs/notes/69_cls_sharp_default.md`; the static drop's parasitic currents at density ratio 1000
grow 1.1-2.9 times and the coupled outer iterations need 2.7 times as many iterations.

The IMEX VOF's capillary step (`docs/notes/70_vof_imex_capillary_step.md`): SBDF2's explicit capillary term
amplifies an undamped oscillation by about (omega dt)^4 per step (1.53 at omega dt = 1, which tension.h's step
allows at the grid scale), so the IMEX VOF's static drop blew up at N = 128 where Basilisk's own splitting is
stable. The IMEX steppers now take sqrt(5/12) of tension.h's capillary step for the VOF (CCD's factor, not
compounded); the capillary wave and drop results barely change.

Momentum-conserving VOF and centered.h's wall pressure (`docs/notes/71_conserving.md`): `TwoPhase(conserving=True)` is
Basilisk's `navier-stokes/conserving.h` (the momentum of each phase advected as a VOF concentration with the volume
fraction's fluxes, the centred advection switched off). On Basilisk's Rayleigh-Taylor test (`rt.c`, uniform 64^2)
it matches the C build to 1e-5 at t = 0.1 (`cases/conserving_compare.py`, `tools/basilisk/rt_conserving.c`). The
comparison exposed a gap in the port of `centered.h`: the wall pressure `neumann(a.n fm.n/alpha.n)`, which cancels a
wall-normal acceleration on the boundary faces; without it a fluid at rest under gravity moved at the walls.

Convection and stability in two-phase flow (`docs/notes/72_convection_stability.md` to `74_compact_flux.md`): on a
forcing-free two-phase double shear layer only the momentum-conserving VOF keeps the kinetic energy from growing;
UCCD6 / FUCCD4's upwind dissipation delays the central flux's blow-up but not at density ratio 100, and a different
multistep scheme does not help either. UCCD6 / FUCCD4's explicit step bound was stated for EXT2/BDF2 only; it is now
scaled by each scheme's real-axis limit (`schemes.explicit_real_limit`), CNLF refused. `conserving_gradient="ccd"`
takes the momentum concentrations' gradient by phase-wise CCD. Basilisk's `spurious.c` on a uniform grid matches the
C build to 3-4 digits. A compact BCG flux (fixed left-hand side, CFL-dependent right-hand side matched to the exact
swept-mean operator) is linearly stable for every CFL number and fifth-order on 1-D constant advection.

Momentum-conserving VOF with a CCD gradient, revisited (`docs/notes/75_conserving_ccd_cmin.md`): on a drop carried by a
uniform flow (Galilean invariance; error = mean over all steps of max|u - U|), the phase-wise CCD gradient of the
momentum concentrations makes the error grow under refinement (N = 128: 3.5-4 times the centred gradient's at density
ratios 10 and 1000), with or without the swept-parabola term (`conserving_gradient="ccd2"`). The cause is the
interfacial cells in the CCD runs: with `conserving_ccd_cmin=0.99` the error returns to the centred gradient's level,
but the capillary-wave damping gain reported in note 72 (1.12 -> 1.06 times) disappears with it. The CCD gradient is
not adopted (default unchanged); the velocity error in these tests is set by spurious currents, not by the momentum
advection.

Spurious currents of a moving interface (`docs/notes/76_moving_spurious.md`): for a drop at rest the curvature and the
spurious velocity converge (heights: second order; the CCD column curvature 5 times more accurate at N = 128), but for
the same drop carried by a uniform flow the curvature error stalls at about 2% and the velocity error at about 2e-3.
Moving the VOF field alone (no flow solve) reproduces it: the split PLIC transport leaves a grid-scale ruggedness that
the second derivative turns into an O(1) curvature error; the CCD curvature picks it up most (6% at N = 128). An
implicit curvature filter `ccd_curvature(filter_alpha=...)` reduces the error but does not restore convergence. On
the CLS side, one xi-SDF re-initialisation of the exact profile spoils psi's curvature by 60-270%.

Pure advection and momentum transport without surface tension (`docs/notes/77_pure_advection.md`): with a prescribed
divergence-free velocity, vof.h's concentration flux is about first order near the interface. An exact slope does not
help while the slope term keeps vof.h's full-cell geometry; with the centroids of the phase's part of the swept strip
and of the cell (`VOFTracer(geometric=True)`, `geometry.strip_moments`) the exact slope reduces the error tenfold and
converges, and the CCD slope no longer blows up at N = 256. Basilisk's `conserving.h` is first order in time even on
single-phase inviscid Taylor-Green (the C build gives the same errors, `tools/basilisk/tg_conserving.c`); adding the
pressure-gradient source to the momentum face values (`conserving_source=True`) divides the error by six, the rest is
unexplained. The research turns to building the momentum transport from conservation and energy structure first.

Energy-consistent implicit momentum transport (`docs/notes/78_energy_transport.md`, the user's design): with the
square-root-mass weighted time average w and pair momentum fluxes M_ij (w_i + w_j)/2 - |M_ij| lambda (w_j - w_i)/2,
small 1-D matrices with 1000:1 cell masses conserve momentum, keep a free stream and close the energy balance
(-1/2 sum |M| lambda |dw|^2) to round-off; the system's symmetric part is positive definite and the mass-weighted
amplification is at most one. A fourth-order pair structure (4/3, -1/6) keeps these properties and is fourth order in
space at constant density (second order in time; second order with a varying velocity, corrected in note 79). A
scheme that conserves the
cell-average energy E_2 exactly drops to second order on a deform-and-return shear: the exact cell averages' E_2
changes by O(h^2), while E_4 = E_2 + 1/2 sum m h^2/12 |D qbar|^2 is conserved to O(h^4).

Re-check and reconstruction (`docs/notes/79_energy_transport_recheck.md`): pair4's fourth order with a varying
velocity was an end-of-period cancellation (second order at intermediate times and in the local residual; pointed
out by the user). The user's similarity transform R^-1 A R (a skew transport of point values v = R qbar,
R = I - h^2/24 Delta_h, with point velocities) is fourth order on the deform-and-return shear and conserves
E_R = 1/2 |R qbar|^2 to round-off; with variable density (rho* = R rhobar, (rho q)* = R (rho q)bar, the split form) it
is fourth order at all times, conservative to round-off for a steady mass flux, but not exactly when the mass flux
varies (the discrete continuity of the reconstructed density does not hold exactly). Moving the density in point
space with the same skew operator (rho*_t = -D (rho* U*)) makes it fourth order with mass, momentum and E* conserved
exactly in the semi-discrete form; the cell-average mass is then R^-1 rho*, not a geometric VOF update.

Geometry-consistent Galerkin transport (`docs/notes/80_galerkin_transport.md`, the user's design): with a
reconstruction basis that reproduces constants and the mass-weighted cell averages, the Gram matrix
G = int rho phi_i phi_j and the mixed matrix C = int rho^n phi_i^{n+1}(Phi(x)) phi_j^n(x), the step
G^{n+1} u^{n+1} = C u^n carries a discontinuous density (ratio 1000, exact interface, 1-D) at fourth order with a quartic
local reconstruction, keeps a free stream and the total momentum to round-off, never increases the reconstructed
kinetic energy, and its update decays exponentially with the cell distance. A velocity whose gradient jumps at the
interface drops it to first order.

Piecewise reconstruction sharing the interface value (`docs/notes/81_piecewise_galerkin.md`, the user's design): near
the interface one piecewise polynomial P_-(xi) = a0 + sum a_r^- xi^r, P_+(xi) = a0 + sum a_r^+ xi^r, fitted to p full
cells on each side and the interfacial cell's mass-weighted average, restores fourth order (also at intermediate times)
for a gradient jump and for different non-polynomial functions per phase, reproduces per-phase polynomials to
round-off, and its Schur denominator, condition number and amplification match the user's estimates independent of
the density ratio; the structure (free stream, momentum, energy, G >= M) is kept and the Galerkin correction is not
concentrated at the interface. Open issue: the update operator jumps by O(1) when the interface crosses a cell
boundary (the stencil switches); a blend of stencils is continuous but less accurate.

Constrained weighted least squares (`docs/notes/82_constrained_ls.md`, the user's design): each cell's own average is an
exact constraint and the window of the piecewise fit slides with the interface (smooth end weights), so the
reconstruction, and the update, are continuous in the interface position. A square fit makes the weights useless and
is ill conditioned next to a cell boundary (condition number 5.8e3 at density ratio 1000); widening the window by one
cell on each side and weighting the cells by (mass)^0.75 keeps the condition number below 4.3 and the one-step
max-norm amplification below 7.7 for density ratios 1 to 1e6, with fourth order kept. Grid-scale data still lose a
Delta-t-independent fraction of energy per unit time (about 3/h).

Galerkin-transport dissipation (`docs/notes/83_galerkin_dissipation.md`, reproducing the user's Fourier analysis): the
cell-wise quartic loses energy at its face jumps, -dE/dt = 1/2 sum_f rho |U| [u_h]_f^2, a tenth-order hyperviscosity
(gamma = U h^9 k^10 / 900 at low wavenumber) that does not vanish as Delta t -> 0; a continuous quartic B-spline
reconstruction (pentadiagonal, condition number 7.5) makes it vanish with Delta t (230 times smaller for a 4h wave at
CFL 0.37). The worst modes of note 82 sit at the interface-fitted basis; the largest growth from any step is the
largest one-step norm, reached only by grid-scale data next to the interface.

Adjoint-corrected Galerkin transport (`docs/notes/84_adjoint_correction.md`, the user's proposal): T [I + beta (I - T^dagger T)]
with T^dagger = G0^-1 C^T maps the energy-norm singular values sigma to (3 sigma - sigma^3)/2 (beta = 1/2), so free
stream, total momentum and energy stability are kept exactly while a one-step loss e becomes 3e^2/4 + e^3/4: at
density ratio 1 the small-CFL dissipation per unit time vanishes with Delta t, fourth order is kept. Losses saturated
at O(1) in a light cell next to the interface are not recovered, and the max-norm amplification peaks (272 at density
ratio 1e6) where a heavy sliver enters a light cell.

Source of the amplification (`docs/notes/85_amplification_source.md`): comparing the piecewise-constant remap (always
1), the geometric high-order remap, the Galerkin and the corrected transports over the phase-mass ratio zeta, the peak
comes from the constrained fit pushing a mixed cell's average mismatch into the light phase's polynomial, amplified by
1 + zeta. An unconstrained fit plus a constant shift restoring the cell average (the correction of least rho-norm)
brings ||T||_inf from 272 to 13 at density ratio 1e6 with accuracy, continuity, conditioning and viscous stiffness
unchanged. The small-CFL saturated loss is rank one per interface (one oracle mode removes it); a mass-coordinate
continuity correction multiplies the viscous stiffness by up to 1e9 and is rejected.

Review checks (`docs/notes/86_review_checks.md`): the fit's rows now integrate the actual density (they assumed one
density on each side of the interface, wrong when a second interface lies in the window); with two interfaces less
than about 7 cells apart, accuracy drops to 1e-2 and the operator jumps again. The energy loss over physically
meaningful velocities is 1 to 3 orders below the all-state worst case; enriching both the old and new spaces with
interface-following tents does not reduce the worst loss. Direct high-order remap, Galerkin and adjoint-corrected
transports are all fourth order; the remap is the most dissipative and slightly gains energy. The 1-D study stops
here; next is the 2-D oblique planar interface.

2-D Galerkin transport (`docs/notes/87_galerkin2d.md`): a periodic oblique heavy band (integer slopes, exact
geometry), the interface polynomial P0 + max(xi, 0) P1 (continuous velocity, jumping normal gradient; 25
coefficients, over-determined window, shift), and G0, G1, C built on one common partition (new cell x moved old cell x
phase), so that [[G0, C^T], [C, G1]] is positive semi-definite and the energy cannot grow. At density ratio 1000 the
remap, Galerkin and corrected transports are all fourth order or better; at N = 64 Galerkin is 12 times more accurate
than the remap, which can still gain energy in 2-D.

Rank-safe 2-D reconstruction (`docs/notes/88_rank_safe_2d.md`): the 7 x 7 cell-centred window is rank deficient for
interfaces parallel to the grid (only 7 independent normal averages for 9 normal-only coefficients), so the piecewise
quartics are not reproduced and the transport does not converge at 0 degrees. An interface-centred window (radius
5.5 cells, compact weights), an angle-dependent switch to the single polynomial and the shift written on velocity
differences restore full rank at all angles, exactness to 1e-14, a continuous operator and fourth order; radius 4.5
still jumps when the interface lies on a cell face, and a continuous SVD filter loses exactness. The switch between
two nearby interfaces remains discontinuous.

Circular interface (`docs/notes/89_circle_hinge.md`, P1-2): a heavy disc translated at density ratio 1000, comparing
the hinge variable of the interface polynomial. The exact signed distance max(d/h, 0) (by Hadamard's lemma it keeps
the planar approximation order) and the osculating parabola xi + (h / 2 R0) eta^2 both converge at about fifth order
with nearly equal errors; the tangent line drops to second-to-third order. At N = 64 Galerkin is 4.5 times more
accurate than the direct remap. Fixes the window centre for curved hinges, and centres the single polynomial at the
cell instead of the interface foot (about 20 cells away the quartic monomials cancelled to 1e-9 free-stream error).

Correction (`docs/notes/90_shift_correction.md`): the "velocity-difference shift" of notes 88-89 subtracted the target
cell's row, which is the least squares constrained to the cell mean that note 85 rejected (found by the user's
review). Subtracting the weighted-mean row instead gives the unconstrained fit plus the constant (equal to the plain
shift to 2.5e-10); at density ratio 1e6 and phase-mass ratio 100 the reconstruction's amplification drops from 397 to
26 (corner-cut 45 degrees: 317 to 12).

Research pivot (the user, `docs/notes/91_pccd.md`): CCD is the core again; the least-squares Galerkin of notes 80-90
stays as a reference. P0 of the primitive-function CCD (PCCD): the 6th-order CCD applied to the primitive of the cell
averages gives face values and gradients (a 2 x 2 block tridiagonal system, condition number 21); a cubic Hermite plus
a mean-restoring bubble gives a C^1, mean-preserving, fifth-order reconstruction. On it the direct remap is fifth
order and the Galerkin transport ninth order or better (its symbol is a Rayleigh quotient: the error squares). At four
cells per wavelength and CFL 0.37 the dissipation is 8.1e-3 (remap) and 6.7e-5 (Galerkin), against 0.56 (BCG),
0.073 (FUCCD4) and 0.036 (the cell-wise quartic of notes 80-81); |T| <= 1 at all wavenumbers and CFL numbers tested.

PCCD with interfaces, P1 (`docs/notes/92_pccd_density.md` to `94_pccd_jump_estimate.md`): with a density jump and a
smooth velocity, the plain averages of the mixed cells are recovered from the mass-weighted ones (a Schur system,
condition number <= 1.40 up to density ratio 1e6) and the reconstruction stays fifth order. When the velocity's
derivatives jump, PCCD applied directly is first order and, through the implicit CCD coupling, pollutes cells far
from the interface; separating the jump (u = w + J, J the jump's Taylor polynomial under a smooth cut-off) restores
fifth order, with known jumps and with jumps estimated from the data. The one-sided estimate (five pure cells per
side) jumps when the interface crosses a face; fitting both sides at once, mixed cell included, with continuous
weights is continuous and amplifies the data at most 8.7 times.

Polynomial-approximated Galerkin, general theory (`docs/notes/96_polynomial_galerkin_theory.md`; implementation on
hold): replacing G1^{-1} by a polynomial p of A = M^{-1/2} G1 M^{-1/2} keeps the energy from growing whenever the
residual polynomial r = 1 - lambda p lies in [0, 2] on the spectrum (automatic for r = q^2); a root of q at 1 keeps the
free stream and the total momentum exact; a mean-preserving reconstruction gives G1 >= M, so the spectrum lies in
[1, b]. For the single-phase PCCD the spectrum is [1, 1.532] (Gershgorin bound 1.711). The least-squares Galerkin
prototypes of the 2-D work (deformation flow, thin bands, height-function hinge) are frozen on the branch
`hold-curved-poly-thin` (tag `archive/hold-curved-poly-thin-20261127`); their measurements used the wrong shift and are
reference values only.

Density-robust two-phase PCCD (`docs/notes/95_pccd_density_robust.md`): the Gram matrix's ill-conditioning comes from
the light phase's data leaking into the heavy phase through the implicit CCD coupling (lambda_max >= r times the leak;
the top eigenmode lives on the light cells). Correcting only the CCD rows that straddle an interface (no cut-off
function) is the most accurate but still grows with the density ratio; PCCD solved separately in each phase, joined at
the interface and made mean-preserving by the shift, keeps lambda_max below 57 at any density ratio (with end
closures optimised under quartic exactness), stays fifth order, and grows by at most 3.6 over a Floquet period for both
remap and Galerkin. The cut-off jump term makes the remap Floquet-unstable. The phase split jumps when an interface
crosses a cell face; blending the mixed cell into the majority phase's run (when the minority phase is small in both
volume and mass, with the minority part's integral replaced exactly) makes it continuous at no loss of order.

Partial-cell mixed cells for the two-phase PCCD (`docs/notes/97_pccd_partial_cell.md`): each phase's part of a mixed
cell is its neighbour's polynomial extended plus a Hermite correction to a common interface value, which the mixed
cell's mass-weighted average fixes. Over density ratios 1 to 1e6 and phase-mass ratios 1e-6 to 1e6 the mass-scaled
Gram matrix stays below 20.5 and the amplification below 21.3, the reconstruction is fifth order, C^1 at the faces and
continuous as interfaces cross faces; the optimised end closures of note 95 no longer help. Floquet analysis at CFL
1/16 to 9/10 shows no growth; Galerkin grows at most 2.0 per period (remap up to 29). As the user's argument predicts,
no variant keeps the viscous stiffness bounded uniformly in the density ratio: viscosity must be built separately.

Roadmap (`docs/notes/98_roadmap.md`): the user's stock-taking of PRs #1-#108. Operators are far along, but no
integrated high-order two-phase scheme exists yet; the work now follows the dependencies: one-dimensional PCCD (done,
note 97), two-phase viscosity and two-dimensional PCCD, variable-density projection, Navier-Stokes with exact
interfaces, real VOF interfaces, then GPU performance, each with explicit exit criteria. The note lists which
techniques are adopted, main candidates, on hold or rejected.

Compact-stress viscosity (`docs/notes/99_viscous_stress.md`, the user's proposal): the exact relation between
neighbouring mass-weighted averages and the stress, with mass-coordinate hat functions psi_f, gives a cyclic
tridiagonal relation for the face stresses; its row-lumped average H_4 yields K = D^T H_4^{-1} D, which conserves
momentum, reproduces a constant stress exactly, dissipates energy and keeps the stiffness below 6 nu/h^2 at any
density ratio and cut fraction (fourth order in one phase). Across density or viscosity jumps it is first to third
order; rows made exact for quadratic stresses (H_3) restore fourth order for steady flows, but their symmetric part can
be indefinite across large viscosity jumps and they do not help unsteady flows with density jumps.

Minimum-viscous-energy reconstruction (`docs/notes/100_viscous_minenergy.md`, the user's proposal): among continuous
velocities with the given mass-weighted averages, the one of least viscous dissipation has a stress linear in each
cell's mass coordinate, i.e. note 99's stress reconstruction. Its Ritz-Galerkin form G_nu q' = -D^T H^{-1} D q is
conservative and dissipative by construction and fourth order for unsteady two-layer Stokes flow with density and
viscosity jumps, where the lumped H_4 is second order; G_nu = M + D^T H^{-1} Q H^{-1} D keeps it compact. Its Gram
matrix is not bounded uniformly in the density ratio. Using the advection Gram G_A instead, G_A q' = -K_nu q shares
the advection's energy, keeps fourth-order decay rates and a single-phase-like stiffness for water-air properties.
Also corrects note 99's exact Stokes rates (a coarse scan had skipped the lowest modes).

Viscous method and walls (`docs/notes/101_viscous_d_walls.md`): the user's decision is to integrate method D
(G_A q' = -K_nu q, the advection's energy) and keep C as the accurate reference. D's larger errors come from the
phase-split PCCD's one-sided run ends next to the interface: with the true single-phase periodic PCCD, D is as
accurate as C. With walls, H tau = D_b q + b balances momentum and energy (wall work included) exactly; Couette flow is
exact, Poiseuille flow driven by an acceleration is exact for the minimum-energy stress and wall-bounded unsteady
Stokes flow is fourth order, while a volume force (a pressure gradient) across a density jump is second to third
order, a point for the projection to come.

Consistent force, 2-D viscous tensor, coupling (`docs/notes/102_force_2d_coupled.md`): discretising a volume force
consistently with the minimum-viscous-energy reconstruction (F + D_b^T H^{-1} d, the user's stress correction) makes
volume-driven two-layer Poiseuille flow exact. The full viscous stress tensor built from tensor products of the 1-D
minimum-energy reconstructions is fourth order, isotropic and correct in its mixed derivatives in 2-D (single phase).
Advection (PCCD-Galerkin) and viscosity (method D) on the same Gram matrix, Strang-split with the interface frozen
during the viscous half steps, solve the Galilean-boosted two-layer Stokes flow with no energy growth, exact momentum
and second- to fourth-order convergence; the splitting error is negligible.

Gate 0, records and the convergence protocol (`docs/notes/103_gate0_records.md`): after the independent audit
(issues #114-#121) the research order was changed to decide the design risks first (pressure projection, oblique
interfaces and short runs, general-flow advection, viscosity). Gate 0 corrects notes 91, 97, 100, 101 and 102 and
remeasures with 10+ grids and 3 interface offsets: method D is 2.4-3.3th order in the max error (not 4th; the residual
(G_nu - G_A) q'_C is first order), while C stays 4th order. The boost coupling keeps energy, momentum and the
period-boundary Gram match and converges at the order of D. Its difference to a CFL 1/128 run falls only at order
0.5-1.0; the continuous problem commutes, so this is discrete non-commutativity, and the statement above that the
splitting error is negligible is withdrawn (the boost test cannot measure it). The consistent force correction is
about 4th order in the start-up flow (2nd without it).

Gate 1-A, pressure projection (`docs/notes/104_projection_gate.md`): the projection
Pi = I - G^{-1} B^T (B G^{-1} B^T)^+ B is G-orthogonal for any face interpolation, so the user's skew high-order
correction v_f += alpha/32 delta^4 (q_f - q_{f-1}) keeps energy stability and removes the single-phase checkerboard
(alpha = 1.2: minimum Schur ratio 0.472 in 1-D and 0.382 in 2-D, as the user computed; the projection drops from 6th to
5th order). In two phases the phase-split PCCD face values do not depend on the mixed-cell average, so every mixed
cell adds a spurious null mode; applying the correction across the interface removes it but the smallest eigenvalue
then scales as 1/(density ratio). A cell-average projection built on these face values does not work for two phases
as it stands.

Gate 1-A2, divergence-consistent MAC-PCCD (`docs/notes/105_mac_pccd.md`, the user's proposal): the face-normal
velocities are the only velocity state and are reconstructed by R_F f = f_i + int R_C (D f), with R_C the cell-average
PCCD, so that d/dx R_F = R_C D and, with the tensor products R_F,x (x) R_C,y and R_C,x (x) R_F,y, a discretely
divergence-free state reconstructs to a pointwise divergence-free field. Reproduced independently in a single phase,
periodic: Gram g_F in [0.501, 1], minimum Schur ratio 0.656 (1-D) / 0.429 (2-D) against 0.405 for the classical MAC,
only the constant pressure in the null space, a G-orthogonal projection that keeps divergence-free waves to rounding,
and a superconvergent weak pressure gradient. Two phases, momentum conservation and cut faces are open; the choice of
state variable waits for Gate 1-B.

Roadmap revision (`docs/notes/98_roadmap.md`, 2026-11-27): after the audit the plan is organised as gates that decide
the design risks before integration: Gate 0 records (done), Gate 1-A pressure projection (cell-centred split-PCCD
projection fails in two phases; MAC-PCCD holds in one phase), Gate 1-B static reconstruction on oblique and curved
interfaces and short runs comparing cell-average and face-average state variables, Gate 1-C general-flow advection
and time-step dependence, Gate 1-D viscosity, then Gate 2 (design decision), Gate 3 (two-phase Navier-Stokes) and
Gate 4 (GPU). Method D stays provisional (not 4th order) and C is the viscous Oracle.

Gate 1-B part 1 and Gate 1-D part (`docs/notes/106_short_runs_2d_stiffness.md`): short phase runs, which the
phase-split PCCD leaves undefined below 5 pure cells, get a conservative degenerate reconstruction (SplitShort: the
degree n - 1 polynomial matching the n averages of a 1-4 cell run; for a film straddling a face with no pure cell,
linear between the two interface values from the two mixed-cell means). With the SplitBlend joins it is defined for
0-8 pure cells, keeps every cell mean, keeps the Gram lambda_max <= 22.5 and is continuous as an interface crosses a
face; at density ratios >= 1e3 the heavy phase is unaffected. The 2-D full viscous stress with a two-phase y
reconstruction (2N x 2N per x wavenumber) gives a method-D stiffness of 25-29 in ordinary cases and about 4.3 times
the 1-D value for thin constant-viscosity slices (2045); the tangential B_y = int mu Y Y^T does not bring back the
G_nu ill-conditioning.

T1, layered two-phase MAC (`docs/notes/108_layered_mac.md`, issue #132): with the reference inner products fixed in
advance (dual-cell mass for the normal velocity, harmonic density for the tangential one) the low-order MAC
reconstruction, the single-phase MAC-PCCD and two low-order density-adapted commuting reconstructions all fail the
uniform Gram / Schur equivalence (slopes +-1 in the density ratio), in agreement with the user's leak table and
impossibility theorem for reconstructions that share R_C. The density-adapted D0m (the phase with the larger mobility in a cut cell restores the volume average), however, has reference-free
(Jacobi-scaled) condition numbers that do not depend on the density ratio, and in an exact layered Helmholtz
projection it converges independently of the ratio, while the lumped MAC built from the reference inner products
themselves has O(1) errors when the heavy fraction of the cut cell exceeds 1/2. A first high-order prototype of the same structure (per-phase PCCD on volume
averages, the larger-mobility phase restoring the cut cell's average) gives 4.3-5.0th order max-norm projection
errors at density ratio 1e6 with ratio-independent Jacobi-scaled condition numbers (349-1110). Whether the
references should be revised is left to the user.

T4, momentum transform (`docs/notes/109_mac_momentum.md`, issue #134): for the layered two-phase MAC the normalised
transform Q = M^{-1/2} P G^{-1/2} from face velocities to control-volume momenta satisfies sigma <= 1 (theorem 7), but
with the usual dual control volumes its smallest singular value goes to zero with the density ratio for every
reconstruction tried, as the user's preliminary computation found. With phase-aware control volumes that follow the
ownership of the density-adapted reconstruction D0m (in a cut cell the minority-mobility phase is attached to the
face and the pure cell on its own side) the transform of D0m stays in [0.67, 1.00] (0.77 on the divergence-free
subspace) and its normal Gram is uniformly equivalent to the control-volume masses. Local momentum conservation
itself (fluxes of the moving control volumes) is not tested.

Transport with moving phase-aware control volumes (`docs/notes/110_mac_transport.md`): in 1-D with an exact
translation of the layered interface, the transfers m_ij, p_ij built from the common transport measure balance to
rounding even when the ownership switches and a control-volume mass changes by r^2 (9.1e11 at density ratio 1e6), and
the free stream is kept. With the density-adapted D0m and its own control volumes the tangential component is an
isometry, so Galerkin and the exact-momentum Remap coincide: local momentum conservation and energy non-increase hold
together. For the normal component they do not: the Remap has a worst one-step energy amplification of 1.3 that did
not compound over 259 steps (<= 1.13), Galerkin has a normalised local-momentum defect of 0.4. With the usual dual
cells the Remap blows up (energy x 6052 for a smooth field).

New research policy (`docs/notes/111_new_policy_r0_r4.md`, fixed on 2026-11-27): a fixed-grid conservative
finite-volume two-phase solver is the base and CCD is used to reduce the errors inside the pure phases; the order is
R0-P (basic discretisation fixes) -> R0 (baseline solver) -> R1 (error and performance budget) -> R2 (conservative CCD
advection) -> R3 (only the operators that R1 shows worth it) -> R4 (overall performance). The common-Gram / moving
phase-aware control volume / commuting MAC-PCCD route (notes 104-110) is frozen and kept as a record.

R0-P1, the first-order time error of the conserving momentum transport (`docs/notes/112_r0p1_time_order.md`): two
causes were identified. (1) The half-step prediction of the face value lacks the pressure source: an even O(dt^2)
local error (dt^2/2) u . grad g, which matches the measurement within 1.4-5.8%. (2) In this port the ghost cells of
the momentum are built from the step-start velocity, so with periodic boundaries they are stale in the second sweep.
The direction splitting and the frozen dilation term are an odd O(dt^2) error, (dt^2/2)([B, A] + d (A + B)) q as the
user derived (matched within 0.1-4%), and cancel under the alternating sweep order. With both fixes (the second one
applied from the test side; the library is unchanged) the conserving form reaches the accuracy of the non-conserving
one on the single-phase Taylor-Green flow (8.3e-3 / 1.22e-3 / 1.76e-4 at N = 32 / 64 / 128). The explicit feedback
instability of the source at high density ratios (note 77) is still open.

Correction (audit #149) and library fix (issue #146): cause (2) is not specific to this port or to periodic
boundaries. conserving.h builds the ghosts of the phase momenta from the step-start velocity (`boundary_q1_x`) at
every boundary; the second sweep's ghosts are stale at walls as well (the same first order: 1.09e-2 / 4.36e-3 /
1.85e-3 at N = 32 / 64 / 128 for periodic, walls and mixed boundaries alike, against 6.97e-3 / 1.81e-3 / 4.60e-4),
and the C build does the same on its multigrid grid (the audit's run). `TwoPhase(conserving=True)` now takes the
ghosts from each phase's current velocity q_k / (c_k rho_k) with u's boundary conditions (at a periodic boundary: the
periodic image of q itself), which makes a periodic two-phase transport step independent of where the boundary cuts
the flow to round-off; `conserving_stale_ghosts=True` keeps conserving.h's definition for comparisons with the C
build (`tests/test_momentum_ghosts.py`). The pressure source in the face value stays off by default.

A cell with c exactly 1/2 (audit #156): under vof.h's rule neither phase's momentum dilates there, and
`TwoPhase(conserving=True)` then loses a uniform velocity (1.0e-2 at N = 32 for rho1 / rho2 = 1e-3, second order in
h; the defect of `docs/notes/77_pure_advection.md`). The conserving form now gives that cell to the second phase
(`VOFTracer(complementary=True)`), which keeps a uniform velocity to round-off; `conserving_vof_half=True` keeps
vof.h's rule. The non-conserving path and `VOFTracer`'s own default are unchanged.

Library options for the defects of an interface on grid faces (audit #162; `docs/notes/118`-`123`, issue #166), off by
default (conserving.h): `TwoPhase(conserving=True, conserving_consistent=True)` builds the momentum from the
transported (unclamped) f, recovers the velocity with rho_lin(f) (floor min(rho)/2, counted in `rho_floor_hits` and
warned about) and gives a phase absent from the donor cell the mixture's face value instead of a zero momentum flux
(D1); `conserving_slope_limit=3.0` drops a phase's slope term where its momentum would stay behind with less than a
third of that mass (D2 limited, threshold 3). With both, a band on grid faces carried at the CFL bound keeps a
uniform velocity below 1e-8 at density ratios 1e3 and 1e6, where conserving.h grows to 0.1; without an interface the
fields are bit-identical. `CenteredNS.project_start = True` projects the first face velocity (Basilisk's init does
not; an unprojected one moves 1e-4 of the mass in the first VOF step of an oblique band, `docs/notes/121`).
`tests/test_conserving_r0_fixes.py`.
R0-P1 continued, unsteady and viscous single-phase flows (`docs/notes/113_r0p1_unsteady_viscous.md`): with the two
fixes of note 112 the conserving form is still first order in time once the flow is unsteady (a Taylor-Green flow
with a Galilean boost, exact for any viscosity: slopes 0.90-0.98 over 13 grids at a fixed CFL number). Three more
terms, each with its predicted local error: E1 the face velocity that carries the momentum is the one of time t^n;
E2 the half-step source in the face value has no viscous acceleration; E3 the viscous step is backward Euler. The
global coefficients of E2 and E3 match the predictions (-/+ lambda/2 for a shift of the pattern, lambda^2/2 for
the amplitude) to three digits, their shifts cancel, and fixing one of them alone makes the error larger. Without
the boost E1 and E2 are gradients and do not show at all. With the face velocity extrapolated to t^{n+1/2} (no
projection), the viscous (or the lagged total) acceleration in the face value and Crank-Nicolson with the explicit
half on u^n, the scheme is second order at a fixed CFL number (slopes 2.01-2.32, N >= 96, max and RMS, three times),
as with the exact face velocity. The non-conserving BCG form is first order in time with viscosity too. On a fixed
grid the error of every second-order variant grows when the time step is reduced (a space error h^2 f(CFL)), so the
time order cannot be read there. All of this is done from hooks (`cases/r0p1_unsteady_viscous.py`); the library is
unchanged and nothing is two-phase yet.

R0-P1, the feedback instability of that source at high density ratios (`docs/notes/114_r0p1_source_feedback.md`):
the fluxes carry the leaving mass with the velocity u + dt/2 g, so a cell loses the half impulse of the mass that
left while its velocity is then formed with the new mass: u* - U = (dt/2) [m_in g_in - m_out g_out] / m' (exact to
round-off for one sweep, also with a random g). In a cell the heavy phase has just left m_out / m' is of the order
of the density ratio; the spectral radius of the one-step map g^n -> g^{n+1} is proportional to the largest mass
ratio m^n / m^{n+1} of the step (0.105-0.107 times it for one geometry, density ratios 100 ... 1e4), which gives
the threshold between the ratios 100 and 300 and the dependence on the grid and on the CFL number. Averaging the
source differently does not help. Adding dt/2 g to the cells before the transport and subtracting it after is stable
up to the ratio 1e6 but changes the total momentum (1.5e-3 for a drop in a vortex); adding it and taking nothing
back (the projection supplies the other half: a trapezoidal pressure) is stable and conserving, but the pressure
then oscillates at 2 dt. Hooks only (`cases/r0p1_source_feedback.py`); no choice has been made.

R0-P2, the momentum with the pressure included and the hydrostatic balance of the cell-centred solver as it is
(`docs/notes/115_r0p2_pressure_momentum.md`): with the conserving transport the total momentum of a periodic
two-phase flow (a drop in a vortex, density ratio 1000, to t = 1) is conserved to 1e-12 with two-phase.h's face
density (without FILTERED: with `filtered=True` the face densities come from the smoothed f and the total momentum
changes by 1.4e-2 ... 2.3e-2) and to 2e-11 with `TwoPhaseVOFJump(cell_coefficient="mean")` (GFM for the face velocity, the arithmetic mean
for the cells' correction), as the identity dP/dt = -sum [(rho_L + rho_R) / (2 rho_f)] dp requires; it is not with
the GFM coefficient for the cells (3e-2 ... 0.3) or with the non-conserving transport. Two layers at rest in a closed
box with the gravity along the normal of an oblique plane interface stay at rest to round-off when the gravity is
reduced.h's interfacial potential (63 of 72 cases; the nine failures, three positions times the three face
densities, have the interface reaching a wall within one cell of a corner), and do not when it is a plain acceleration on the faces (velocities of 0.05-0.2, not decreasing
with the grid). No new pressure correction was needed for these two conditions. The unbalanced cases come from two limits of the height
functions (`docs/notes/120_r0p2_corner.md`, corrected after the audit of PR #165): the slip walls mirror f, which
bends an oblique plane meeting the wall (not only near corners), and round-off slivers of f (1e-22) change the
height functions' exact 0 / 1 tests, which moves the position of real interfacial cells near walls (a first claim that this
also happens in a periodic band far from walls was an artefact of a run without a step bound, #193). A plane at rest meeting a wall at any angle is an exact static
solution without surface tension: this is a limit of the discretisation, not of the test.

Audit #162, a free stream carrying an interface on grid faces (`docs/notes/118_aligned_free_stream.md`): the
conserving transport (and Basilisk's conserving.h) lets such a band or square grow to 3e-2 ... 0.3 at density ratios
1e3 and 1e6, from round-off. Two independent defects of the momentum transport leave a cell with a momentum that does
not match its mass, which u = q / rho then divides by a light cell's mass; the projection feeds the result back
(without it nothing grows). D1: where a phase is absent (c <= 1e-10, or slightly negative) its volume moves but its
momentum flux is zero, and the momentum is built from clamp(f) while f is transported unclamped. D2: the slope term of
the face value in a cell the phase fills only in part; when nearly all of the phase leaves in one sweep the slope's
momentum stays with the small mass left, u_T' - u_T = -rho1 (c - delta)(1 - C) g / 2 / (rho1 delta + rho2 (1 - delta))
(exact to round-off for one sweep, a gain up to ratio / 8), which an aligned interface at a CFL number just below 1/2
meets every other step. With both fixed (hooks: the unclamped f and density, the mixture's value where a phase is
absent; no slope in partial cells) every configuration of the audit and every shape of its stability test stays
below 1.2e-9, proportional to the pressure tolerance; without an interface the fields are bit-identical. D2 changes
the two-phase solution (a first-order face value at the interface); its effect on the order is not measured yet.
Hooks only (`cases/r0_aligned_free_stream.py`).

The form of the D2 fix (`docs/notes/119_d2_forms.md`, A-1 of issue #145): dropping the slope in every partial cell
triples the error of a passive drop in an exact Taylor-Green flow (3.5 x), and the centroid form of note 77 costs
1.4-1.6 x. Dropping it only on the faces where (D2)'s gain rho_k out (1 - C) / 2 over the mass the donor keeps would
exceed 1 keeps every free-stream case of the audit below 1.3e-9, conserves the momentum to 8e-13 and is identical to
the base scheme wherever it does not cut: it provably never cuts at the density ratio 1, and it did not cut once in
a drop in a vortex at the ratio 1000 (4 % of the partial faces in a band on faces at the CFL bound). Hooks only
(`cases/r0_d2_forms.py`).

R0's required test, the oblique two-layer shear flow with a Galilean boost (`docs/notes/121_r0_shear.md`,
`cases/r0_shear.py`): the exact solution as closed-form eigenmodes (transfer matrices) with exact cell averages
(second differences of the second antiderivative), equal to the audit's independent spectral-element reference to
5e-11. Before the R0 changes the library's velocity error is first order in every orientation (L2 slopes 0.99-1.03,
density ratio 1000; the arithmetic mean of the face viscosity at the interface dominates, not the time step: the
error does not change with the CFL number, and a harmonic mean makes the grid-parallel case nearly second order),
with mass and momentum kept to round-off once the first face velocity is divergence-free (the
library's start interpolates the cell averages without a projection, which moves 1e-4 of the mass in the first
step for the slope 1:2).

All R0-P modifications at once (`docs/notes/122_r0_combined.md`, hooks): note 113's Crank-Nicolson (E3) does not work
in two phases. Its explicit half added as an acceleration breaks the total momentum (0.3-0.6), and with or without
that fix the viscous free stream grows (to 20-30); only backward Euler keeps it. Without E3 the combination keeps
the free stream, the total momentum (6e-13), the hydrostatic balance (42 cases, 2.5e-10) and the local budgets.
Where the limited D2 fix does cut (an inviscid aligned shear flow moved at the CFL bound) its L1 error grows to
1.22 x that of D1 alone at N = 256. A verifier of the local mass and momentum budgets that takes only flux arrays
(`cases/r0_local_budget.py`) finds every library budget at round-off and detects #156's c = 1/2 rule and the D1
defect (faces moving volume with a zero momentum flux); D2 is not a flux inconsistency and is not seen there.

The bounded trials of issue #166 (`docs/notes/123_r0_trials.md`): Crank-Nicolson away from the interface band with
backward Euler on the band's faces keeps the momentum and the single-phase result of note 113 but grows once the
light phase's kappa_L = mu dt / (rho h^2) reaches 10; evaluating the interfacial force at the carrying velocity's
time removes E1's extra damping of a gravity wave but leaves the capillary damping slightly above the base scheme's.
The error jump at nearly coincident output events comes from the face-value pressure source, not from E1. The
limited D2 fix with the threshold 3 costs at most 7 % in L1 where it cuts.

## License

CCD Two-Phase (formerly basilisk-cupy) — Copyright (C) 2026 t0m0h1r0.

The software of this project is licensed under the GNU General Public License, version 3 only
(`GPL-3.0-only`); see [`LICENSE`](LICENSE). Parts of `basilisk_cupy/` are a port of
[Basilisk](http://basilisk.fr), whose source distribution carries the GPL version 3 in `src/COPYING`
and lists its authors in `src/AUTHORS`; this licence does not narrow any right that the code
derived from Basilisk already carries. `tools/basilisk/` holds Basilisk programs (two adapted from Basilisk's test programs) for the
comparisons. [`NOTICE.md`](NOTICE.md) records which files port or follow
Basilisk, where the reference data in `tests/data/` and `cases/prosperetti_*.txt` come from, and
what has not been confirmed.
