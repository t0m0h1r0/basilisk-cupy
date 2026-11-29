C audit of PR #290 (note 142, #178).
- count.py <count.json>: independent recount of the corner distances.
- run_loc.py FORM N EPS OUT OFFSET (run from the repository root with PYTHONPATH set to it): cases.r0_178_p.run with the
  velocity saved at every unit time. summary.json: envelope, sigma, location of the maximum at t = 20 and the share of
  the squared velocity in the two corner boxes (side 1/16). Offset 0.0137: the corner placement; 0.1171: control.
