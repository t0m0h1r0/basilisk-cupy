import sys, math, numpy as np
exec(open(sys.argv[0].replace("on.py", "c1.py")).read())
from cases.r0_shear import MU, Shear
from prototypes.mac_v3.s1v3 import S1V3
from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
from prototypes.mac_v3.y5 import exact
for ratio, mode in ((1e5,"seq"),(1e5,"c1"),(1e6,"c1")):
    n=32; ex=Shear(n=(1,2),U=(0.0,0.0)); g=TwoPhaseGridV3(n,"periodic",rho=(ratio,1.0),mu=MU,shear="area")
    f=np.asarray(ex.fraction_cells(n,0.0),float); u,v=exact(ex,n,0.0); dt=0.125/n
    I=S1V3(g,tol=1e-10,uref=1.0); T=make(g,mode); I.T=T
    T.stats={"coef":0,"thmin":1,"xi":0,"d":0}
    try:
        for k in range(30):
            T.stats["coef"]=0
            f,u,v=I.step(f,u,v,k*dt,dt)
            r=T.records[-1]; um=max(abs(u).max(),abs(v).max())
            print("RAT %g %s step %2d |u| %.4g coef %.3g margin %.2e W %.2e"%(ratio,mode,k+1,um,T.stats["coef"],r["margin_min"],r["W_min"]))
            if um>10: break
    except Exception as e: print("RAT failed",type(e).__name__)
