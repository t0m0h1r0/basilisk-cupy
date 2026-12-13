# #611 の確かめ：main を、小さい設定（本物の D の台本・本物の Model.rows）で、記録の書き出しまで通す（偽の march を使わない）。
# 小さい設定は、台本の定数の上書きだけ（台本のファイルは替えない）。並列は同じ過程の直列に替える。
import sys, os, json, shutil, tempfile
sys.path.insert(0, sys.argv[1])                       # 台本のある作業木（#611 の head）
from prototypes.g2 import model_ratio as M
dcode, dmarch = sys.argv[2], sys.argv[3]
M.CONFIGS = ((1e3, 4), (1e3, 2))
M.QS = (1, 4, 16); M.QREF, M.QCHK = 32, 64
M.CS = tuple(2.0 ** -k for k in range(2, 7)); M.CE = (0.25, 0.125); M.CF = M.CK = (0.25, 0.125, 0.0625); M.CREF = 2.0 ** -6
M.LINES = dict(M.LINES, cp_min=2.0 ** -5)
class Serial:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def map(self, f, it): return [f(x) for x in it]
import concurrent.futures as cf
cf.ProcessPoolExecutor = Serial
d = tempfile.mkdtemp(); store = sys.argv[4] if len(sys.argv)>4 else os.path.join(d, "store")
out = os.path.join(d, "out.json")
rc = M.main([os.path.join(d, "runs"), out, "--dcode", dcode, "--dmarch", dmarch, "--store", store])
print("main returned", rc)
rec = json.load(open(out)); print("out.json keys:", sorted(rec)[:14], "... n=", len(rec))
print("tools:", rec["tools"]); print("read_back:", rec["read_back"])
files = sorted(os.listdir(os.path.join(d, "runs"))); print("runs files:", files)
raw = json.load(open(os.path.join(d, "runs", files[0]))); print("probe keys:", list(raw["probe"]), "type", type(raw["probe"][list(raw["probe"])[0]]).__name__, "len", len(raw["probe"][list(raw["probe"])[0]]))
print("reads keys:", sorted(rec["reads"])[:8], "| cost keys:", sorted(rec["cost"])[:6])
shutil.rmtree(d)
