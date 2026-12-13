import numpy as np, math, sys, json
import s30_integral_force as S, s31_integral_h as H
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr
import warnings; warnings.simplefilter("ignore")
R=0.2; ratio=float(sys.argv[1]); Ns=[int(x) for x in sys.argv[2].split(",")]
OFF=[(0,0),(0.1,0),(0.25,0),(0.5,0),(0.5,0.5),(0.37,0.21),(0.83,0.61)]
res={}
for n in Ns:
    g=Grid3(n,True,True,rho=(1.0,1.0/ratio)); h=1.0/n; rows=[]
    for (ox,oy) in OFF:
        cx,cy=0.5+ox*h+1e-9,0.5+oy*h+1e-9
        f=S.fractions(n,cx,cy,R)
        row=[]
        for corr in ("curv","exact","none"):
            row.append(Gr.residual_acceleration(g,f,*H.forces(n,cx,cy,R,corr)))
        rows.append(row)
    r=np.array(rows); res[n]=r
    print("ratio %g N=%3d  a_⊥ 最大  integral.h：曲率 distance_curvature %.3e  曲率 厳密 %.3e  補正項なし %.3e"%(ratio,n,r[:,0].max(),r[:,1].max(),r[:,2].max()),flush=True)
ns=sorted(res)
def order(col):
    y=np.log([res[n][:,col].max() for n in ns]); x=np.log([1.0/n for n in ns]); return np.polyfit(x,y,1)[0]
print("ratio %g 次数（傾き）曲率 distance_curvature %.2f  曲率 厳密 %.2f  補正項なし %.2f"%(ratio,order(0),order(1),order(2)))
