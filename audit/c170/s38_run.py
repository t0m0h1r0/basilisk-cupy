import numpy as np, math, sys
import s30_integral_force as S30, s38_volfrac_geometry as G38
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr
import warnings; warnings.simplefilter("ignore")
R=0.2; ratio=float(sys.argv[1]); Ns=[int(x) for x in sys.argv[2].split(",")]
OFF=[(0,0),(0.1,0),(0.25,0),(0.5,0),(0.5,0.5),(0.37,0.21),(0.83,0.61)]
res={m:{} for m in ("circle","hf","hflin")}; fails={}
for n in Ns:
    g=Grid3(n,True,True,rho=(1.0,1.0/ratio)); h=1.0/n
    rows={m:[] for m in res}; nf={m:0 for m in res}
    for (ox,oy) in OFF:
        cx,cy=0.5+ox*h+1e-9,0.5+oy*h+1e-9
        f=S30.fractions(n,cx,cy,R)
        for m in res:
            G=G38.Geometry(f,m); nf[m]+=len(G.fail)
            rows[m].append(Gr.residual_acceleration(g,f,*G38.forces(G)))
    for m in res: res[m][n]=np.array(rows[m])
    print("ratio %g N=%3d  a_⊥ 最大：円に厳密な当てはめ %.3e（当てはめ失敗 %d）| 高さの差分・正規化 %.3e（失敗 %d）| 高さの 1 次式のまま %.3e（失敗 %d）"%(ratio,n,res["circle"][n].max(),nf["circle"],res["hf"][n].max(),nf["hf"],res["hflin"][n].max(),nf["hflin"]),flush=True)
ns=sorted(Ns)
for m in res:
    y=np.log([res[m][n].max() for n in ns]); x=np.log([1.0/n for n in ns]); print("ratio %g 次数（傾き）%s %.2f"%(ratio,m,np.polyfit(x,y,1)[0]))
