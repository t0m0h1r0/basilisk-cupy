import sys,os,json,collections
sys.path.insert(0,os.getcwd())
from prototypes.mac_v1 import t1_bands as T
out=sys.argv[1]+"/o.json"
real=T.bands
T.bands=lambda nu,n,dt,t,shas=None:{"current_file":"x","current_sha256_matches_record":False}
try: T.main(out); print("mismatch: WROTE")
except SystemExit as e: print("mismatch: stopped; file exists:",os.path.exists(out))
T.bands=real
os.environ["MAC_V1_FIELDS"]=sys.argv[1]
T.K.load=lambda *a,**k:None
r=T.main(out); print("no fields: rows",len(r),{k:v for k,v in json.load(open(out)).items() if k!="rows"})
G={(r["nu"],r["n"],r["dt"],r["t"]):r for r in json.load(open("docs/figures/mac_v1_t1_bands.json"))["rows"]}
for nu in (.05,.18):
    for key in ("prototype","prototype_point"):
        v=[G[(nu,64,d,t)]["bands"][b][key]/G[(nu,128,d,t)]["bands"][b][key] for d in (1/1024,1/2048,1/4096) for t in (.5,1.0) for b in range(8)]
        print(nu,key,"band grid ratio all t,dt %.2f..%.2f"%(min(v),max(v)))
