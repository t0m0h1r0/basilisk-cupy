# NOTICE

> Draft (#145, the user's decisions 133 and 134). This file states facts that were checked
> in the repository, and lists separately what has not been confirmed. It is not legal advice.

## This project

CCD Two-Phase (formerly basilisk-cupy)

Copyright (C) 2026 t0m0h1r0

The software that this project provides is licensed under the GNU General Public License,
version 3 only (SPDX: `GPL-3.0-only`). The full text is in [`LICENSE`](LICENSE).

This licence does not narrow any right that code derived from Basilisk already carries under
Basilisk's own licence (see the next section).

## Basilisk

Parts of the package `basilisk_cupy/` are a Python/CuPy port of, or follow, the
[Basilisk](http://basilisk.fr) flow solver.

- **Licence of Basilisk.** Basilisk's source distribution carries the GNU General Public
  License version 3 text in `src/COPYING`.
- **Authors of Basilisk.** Basilisk's authors and contributors are listed in its `src/AUTHORS`.
  This project does not name individual right holders of Basilisk. For the copyright of the
  Basilisk parts, refer to those two files in the Basilisk distribution.
- **Files that say "port of".** These modules state in their docstring that they port
  Basilisk code:

  | File | Basilisk source named in the docstring |
  | --- | --- |
  | `basilisk_cupy/__init__.py` | the package as a whole |
  | `basilisk_cupy/linear/multigrid.py` | `poisson.h` (`mg_cycle`, `mg_solve`) |
  | `basilisk_cupy/linear/viscosity.py` | `viscosity.h` |
  | `basilisk_cupy/terms/convection/bcg.py` | `bcg.h` (`prediction()`) |
  | `basilisk_cupy/time/basilisk_centered.py` | `navier-stokes/centered.h` |

- **Other files that name Basilisk.** Other modules of `basilisk_cupy/` name, in their
  docstring, the Basilisk header or function they correspond to, for example `vof.h`,
  `fractions.h`, `heights.h`, `curvature.h`, `tension.h`, `two-phase.h`,
  `poisson.h` (`project()`), `timestep.h` and `common.h`. The docstring of each file is the
  record of what it follows.
- **Changes.** The port re-implements Basilisk's algorithms in Python/NumPy/CuPy. It changes
  the code's structure so that each numerical layer can be swapped. How each part follows
  Basilisk and where it differs is recorded in the module docstrings, `README.md` and
  `docs/notes/`.
- **Code that is not from Basilisk.** The CCD family (`discretization/ccd.py`,
  `discretization/phase_ccd.py`, `terms/convection/fuccd.py`, `terms/convection/uccd6.py` and
  others) is this project's own work. A search of Basilisk's source found no CCD operator. The docstring of
  `discretization/ccd.py` names Basilisk only for the cell-centred grid that the operators
  act on.

## Basilisk programs in `tools/basilisk/`

These four C programs are built with Basilisk's `qcc` and use Basilisk's headers. They produce
the Basilisk side of comparisons in `cases/`:

| File | Relation to Basilisk (as stated in the file's first comment) |
| --- | --- |
| `tools/basilisk/spurious_uniform.c` | Basilisk's `src/test/spurious.c` without the adapt event. The rest of the file, including Basilisk's documentation text, is that test program. |
| `tools/basilisk/rt_conserving.c` | Adapted from Basilisk's `src/test/rt.c`: a uniform 64² grid without adaptivity, and output for the comparison. About half of its lines are the same as in `rt.c`. |
| `tools/basilisk/static_drop.c` | Written for this project (a static drop for `cases/static_drop_compare.py`), using Basilisk's headers. |
| `tools/basilisk/tg_conserving.c` | Written for this project (inviscid Taylor–Green for `cases/pure_advection.py`), using Basilisk's headers. |

The first is a modified copy of a Basilisk test program, and the second is adapted from one.
Both keep Basilisk's licence and authorship (see the section above). The changes are stated in each file's first comment.
In the mirror that this project used, the originals `src/test/spurious.c` and `src/test/rt.c` carry no copyright or licence
line of their own, so there was no such line to keep.

## Reference data

| Files | Source (as recorded in this repository) | Terms |
| --- | --- | --- |
| `tests/data/curvature_basilisk_*.txt` (5) | Printed by Basilisk itself (qcc built locally from the comphy-lab/basilisk-C mirror of Basilisk's source) for five interface shapes. Records: commit `5f495d24`, the docstring of `tests/test_tension.py`. | Not confirmed (see below) |
| `tests/data/capwave_step1_basilisk_redblack.txt` | The fields after the first step of Basilisk's `src/test/capwave.c` (red/black build), printed by Basilisk. Records: commit `5f495d24`, `tests/test_tension.py`. | Not confirmed |
| `tests/data/gravity_step1_basilisk_{lexicographic,redblack}.txt` | The fields after the first step of Basilisk's `src/test/gravity.c`, printed by Basilisk (CPU build, and the `-DGAUSS_SEIDEL` build). Records: commit `da38dfe8`, `docs/notes/12_two_phase.md`, `tests/test_two_phase.py`. | Not confirmed |
| `cases/prosperetti_capillary.txt`, `cases/prosperetti_gravity.txt` | Prosperetti (1981) wave amplitudes, taken from Basilisk's `src/test/prosperetti.h` and `src/test/prosperetti-gravity.h` (first line of each file). | Not confirmed |

`tests/data/wall_t6_K10R10.json` holds coefficients that this project computed. It is not
third-party data.

## Third-party software

Apart from the Basilisk-derived files described above, this repository does not bundle
third-party code. Its dependencies are installed with pip:

- run time: `numpy`, `pyyaml`;
- GPU: `cupy`;
- figures and tests: `matplotlib`, `pytest`, `pytest-xdist`, `sympy`.

The pinned versions and their hashes are in `requirements/`. Each dependency keeps its own
licence.

## External documents

Some notes in `docs/notes/` (for example 157, 158 and 168) summarise or quote published papers
and name their sources. Those papers keep their own terms of use.

## Not confirmed

- **Basilisk's licence version.** Whether Basilisk is "version 3 only" or "version 3 or any
  later version". `src/COPYING` holds the version 3 text, and no "or any later version" line
  was found at the top level of `src/`.
- **Licence of the reference data.** Whether the reference data printed by Basilisk (and the
  Prosperetti values copied from Basilisk's test headers) are covered by Basilisk's licence.
- **Which source revision was used.** The Basilisk revision from which the reference data
  were printed. The records name the comphy-lab/basilisk-C mirror but not its revision.
- **Which parts are derived.** Which modules beyond the five "port of" files and the two
  Basilisk test programs in `tools/basilisk/` count as derived from Basilisk. That is a judgement, not something the repository records mechanically.
