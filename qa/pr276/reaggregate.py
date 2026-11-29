"""E (QA) of PR #276: re-count design/264 section 7.2's statement on the existing records ("42 reduced runs: 14 meet the
ratio reading, 28 do not; of those 17 have max|u|(20)/max|u|(10) <= 2.5 and 11 are faster"). cwd = repository."""
import json, subprocess
d = json.loads(subprocess.run(["git", "show", "origin/main:docs/figures/r0_178_e2.json"], capture_output=True, text=True, check=True).stdout)
runs = [r for r in d if r["gravity"] == "reduced"]
v = lambda r, t: next(h["cells"] for h in r["history"] if abs(h["t"] - t) < 1e-9)
meet = [r for r in runs if not r["failed"] and v(r, 20.0) <= 1.1 * v(r, 1.0)]
rest = [r for r in runs if r not in meet]
ratio = [v(r, 20.0) / v(r, 10.0) if v(r, 10.0) > 0 else float("inf") for r in rest]
print("reduced runs %d | meet max|u|(20) <= 1.1 max|u|(1): %d | do not: %d | of those, (20)/(10) <= 2.5: %d, faster: %d | ratios of the first group %.2g .. %.2g"
      % (len(runs), len(meet), len(rest), sum(x <= 2.5 for x in ratio), sum(x > 2.5 for x in ratio),
         min(x for x in ratio if x <= 2.5), max(x for x in ratio if x <= 2.5)))
over = [r for r in runs if max(h["cells"] for h in r["history"]) > 1e-8]
print("runs whose max|u| exceeds 1e-8 at any recorded time:", len(over), "| of those, above 1e-8 at t = 1:", sum(v(r, 1.0) > 1e-8 for r in over))
