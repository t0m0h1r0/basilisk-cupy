"""#145 B 7480842399 6 (A's roundoff-line errors, #581 / #589): the lines of the pass / fail rows that read ROUNDOFF
are set only through this module, never as numbers written by hand, and before a run the most severe setting is
checked: quantity / line <= PRE_FRACTION (else the run does not start).

The two forms in use (their sources):
  matrix(ratio, n)   max(1e-9, 100 x ratio x 4n x eps)   D's #518 94.2 / V0 / V4 (the norm and the uniform field of a
                                                         step whose matrix scales with the density ratio)
  steps(nsteps)      max(1e-12, 10 x 1.3e-16 x nsteps)   #566's per-step roundoff (1.3e-16) with the 1/10 rule
                                                         (#422 7455736701); 1e-12 the short runs' line (#582)
A script declares its roundoff rows as Line objects (a name, the form, its arguments); `ok(line, value)` reads a
row and refuses a bare number (TypeError), so a hand-written line cannot be read; `precheck(rows)` takes the
(Line, value) pairs of the most severe setting and returns (ok, table) with value / line <= PRE_FRACTION.
"""

from __future__ import annotations

import numpy as np

EPS = float(np.finfo(float).eps)
PRE_FRACTION = 0.1
FORMS = ("matrix", "steps")


class Line:
    """A roundoff line: Line("matrix", ratio=1e3, n=32) or Line("steps", nsteps=4096). value = the line itself."""

    __slots__ = ("form", "args", "value")

    def __init__(self, form, **args):
        if form == "matrix":
            ratio, n = float(args["ratio"]), int(args["n"])
            if ratio < 1.0 or n < 1:
                raise ValueError("matrix: ratio >= 1, n >= 1")
            value = max(1e-9, 100.0 * ratio * 4 * n * EPS)
        elif form == "steps":
            nsteps = int(args["nsteps"])
            if nsteps < 1:
                raise ValueError("steps: nsteps >= 1")
            value = max(1e-12, 10.0 * 1.3e-16 * nsteps)
        else:
            raise ValueError("a roundoff line's form is one of %s" % (FORMS,))
        self.form, self.args, self.value = form, dict(args), float(value)

    def __repr__(self):
        return "Line(%s, %s) = %.3e" % (self.form, ", ".join("%s=%s" % kv for kv in sorted(self.args.items())), self.value)

    def to_json(self):
        return {"form": self.form, "args": self.args, "value": self.value}


def ok(line, value):
    """A roundoff row read against its line (value <= line). A bare number is refused."""
    if not isinstance(line, Line):
        raise TypeError("a roundoff row's line must be a roundline.Line, not %r" % (line,))
    return bool(float(value) <= line.value)


def precheck(rows, fraction=PRE_FRACTION):
    """rows: {name: (Line, value)} measured at the most severe setting BEFORE the run. Returns (ok, table):
    ok when every value / line <= fraction; table {name: {"value", "line", "ratio"}}."""
    table, good = {}, True
    for name, (line, value) in rows.items():
        if not isinstance(line, Line):
            raise TypeError("precheck: %s's line must be a roundline.Line" % name)
        r = float(value) / line.value
        table[name] = {"value": float(value), "line": line.to_json(), "ratio": r}
        good = good and r <= fraction
    return good, table
