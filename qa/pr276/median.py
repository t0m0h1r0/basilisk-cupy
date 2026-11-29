"""E (QA) of PR #276: the added R7 reading is "the median of 3 perturbed runs"; no state rule is written for it. What a
median does when one of the three diverged or blew up (synthetic numbers)."""
import statistics as st
good = [1.00e-2, 1.01e-2]
for label, third in (("third run normal", 1.02e-2), ("third run blew up (stopped, max|u| = 1e6)", 1.0e6), ("third run NaN", float("nan"))):
    vals = good + [third]
    print("%-44s median = %.3g" % (label, st.median(vals)))
print("%-44s median = %.3g" % ("third run NaN, listed first", st.median([float("nan")] + good)))
