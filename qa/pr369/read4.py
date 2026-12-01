import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
from prototypes.mac_v2 import cost as C
ALL = C.CASES
for row, kind, n in (("W1", "shear", 32), ("W1", "shear_tol1e-12", 32), ("W3", "poiseuille", 32), ("W2", "viscous", 32), ("W2", "oblique", 32)):
    p, c = C.prototype(row, kind, n, 6, 1), C.current(row, kind, n, 6, 1)
    C.CASES = ((row, kind, n),)
    rd = C.read([dict(p, load_high=False), dict(c, load_high=False)])[0]
    print(row, kind, "| calls used", p["pressure_calls"]["calls_used"], "|", {k: (None if v["ratio"] is None else round(v["ratio"], 2)) for k, v in rd["ratios"].items()})
# a majority of repeats without a used solve: the median decides
p, c = C.prototype("W1", "shear_tol1e-12", 32, 6, 1), C.current("W1", "shear_tol1e-12", 32, 6, 1)
q = dict(p, pressure_calls=dict(p["pressure_calls"], calls_used=0))
C.CASES = (("W1", "shear_tol1e-12", 32),)
print("one of three repeats with no used solve ->", C.read([dict(p, load_high=False), dict(p, load_high=False), dict(q, load_high=False), dict(c, load_high=False)])[0]["ratios"]["pressure"]["ratio"] is not None)
