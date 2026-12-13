import numpy as np, math, sys
import s30_integral_force as S, s31_integral_h as H, s33_exact_geometry as E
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
        rows.append((Gr.residual_acceleration(g,f,*E.exact_forces(n,cx,cy,R)),Gr.residual_acceleration(g,f,*H.forces(n,cx,cy,R,"exact"))))
    r=np.array(rows); res[n]=r
    print("ratio %g N=%3d  a_⊥ 最大  厳密な幾何 %.3e  近い幾何（integral.h の式、κ 厳密）%.3e"%(ratio,n,r[:,0].max(),r[:,1].max()),flush=True)
ns=sorted(res)
y=np.log([res[n][:,0].max() for n in ns]); x=np.log([1.0/n for n in ns]); print("ratio %g 次数（傾き）厳密な幾何 %.2f"%(ratio,np.polyfit(x,y,1)[0]))
