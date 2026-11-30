"""E: PR 303 — (1) do the forms reach the solver (cell_coefficient, face density, dt)? a very short CPU run with the
constructor recorded; (2) does needs_run run the damaged records again?"""
import copy, json, os
from cases.r0_178_p import run
from cases.r0_178_scan import jobs, key, needs_run
from basilisk_cupy.interface import vof_jump
init = vof_jump.TwoPhaseVOFJump.__init__
seen = []
def rec(self, *a, **k):
    seen.append(k.get("cell_coefficient")); init(self, *a, **k)
vof_jump.TwoPhaseVOFJump.__init__ = rec
for form in ("P0", "P0x", "P0g", "P0xg"):
    seen.clear(); r = run(form, eps=0.0, kind_p="none", n=16, offset=3.25 / 16, theta=45.0, t_end=0.1)
    print("  %-5s TwoPhaseVOFJump(cell_coefficient=%s) | recorded by run(): %s axis_fixed_x %s" % (form, seen, r.get("cell_coefficient"), r.get("axis_fixed_x")))
doc = json.load(open("docs/figures/r0_178_scan_2p.json"))
J = next(j for j in jobs("2p") if j["n"] == 32 and j["offset_cells"] == 6.98 and j["form"] == "P0x")
base = doc["jobs"][key(J)]
print("needs_run on the committed record:", needs_run(base, J))
for label, f in (("attempts empty", lambda r: r.__setitem__("attempts", [])), ("U's probe absent", lambda r: r["U"].pop("probe")),
                 ("S1 without solves", lambda r: r["attempts"][-1]["S1"].pop("solves", None)), ("seeded flag lost", lambda r: r.pop("seeded"))):
    d = copy.deepcopy(base); f(d); print("  %-20s needs_run %s" % (label, needs_run(d, J)))
