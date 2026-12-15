"""#640 A-1: the two known-answer control methods of E's spec (#640 E 7732213557, 4 節): K-a 1st-order upwind (donor),
K-b 2nd-order central. Both are conservative flux forms on cell averages; U > 0. NOT CCD (comparison controls only)."""
import numpy as np


class Upwind1:
    name = "K-a 1st-order upwind (donor)"
    layout = "cell"
    default_time = "ssprk3"

    def rhs(self, Q, U, h):
        F = U * Q                                  # flux at the right face of each cell (U > 0: the donor value)
        return -(F - np.roll(F, 1, axis=1)) / h


class Central2:
    name = "K-b 2nd-order central"
    layout = "cell"
    default_time = "rk4"

    def rhs(self, Q, U, h):
        F = U * 0.5 * (Q + np.roll(Q, -1, axis=1))  # the right face: the mean of the two neighbouring averages
        return -(F - np.roll(F, 1, axis=1)) / h
