"""E: rules L and G act only PASS -> INVALID / MISSING: random interval records read with and without the label."""
import math, random
from collections import Counter
from cases import r0_eval_seeded as S
rng = random.Random(1); tab = Counter()
def iv():
    base = 10 ** rng.uniform(-14, -6); return [base * 10 ** rng.uniform(-1.0, 1.0) if rng.random() < 0.5 else base for _ in range(8)]
for i in range(300000):
    n0 = 10 ** rng.uniform(-14, -8) if rng.random() < 0.9 else 0.0
    m1 = iv(); m2 = [v * 10 ** rng.uniform(0.3, 1.6) for v in m1] if rng.random() < 0.8 else iv()
    m0 = [max(n0, 1e-16) * 10 ** rng.uniform(-1, 1.3) for _ in range(8)]
    rec = {"n0": {"speed": n0}, "U": {"probe": {"intervals": {"speed": [n0] * 8}}}, "S0": {"probe": {"intervals": {"speed": m0}}},
           "attempts": [{"S1": {"probe": {"intervals": {"speed": m1}}}, "S2": {"probe": {"intervals": {"speed": m2}}}}]}
    old = S.reading(dict(rec), "speed")[0]
    new = S.reading(dict(rec, procedure=S.PROCEDURE_S0), "speed")[0]
    tab[(old, new)] += 1
print("(without the rules, with rules L and G) -> count:")
for k, v in sorted(tab.items()):
    print("  ", k, v)
