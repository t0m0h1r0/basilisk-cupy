import sys, math, numpy as np
from concurrent.futures import ProcessPoolExecutor
exec(open(sys.argv[0].replace("scan.py", "c1.py")).read())
from cases.r0_shear import MU, Shear
from prototypes.mac_v3.s1v3 import S1V3
from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
from prototypes.mac_v3.y5 import exact
def run(job):
    mode, ratio, dtn, tol, tend = job
    n=32; ex=Shear(n=(1,2), U=(0.0,0.0)); g=TwoPhaseGridV3(n,"periodic",rho=(ratio,1.0),mu=MU,shear="area")
    f=np.asarray(ex.fraction_cells(n,0.0),float); u,v=exact(ex,n,0.0); dt=dtn/n
    I=S1V3(g,tol=tol,uref=1.0); T=make(g,mode); I.T=T
    um=[]; Wm=1e9; onset=None; err=""; k=0
    try:
        for k in range(int(round(tend/dt))):
            f,u,v=I.step(f,u,v,k*dt,dt)
            um.append(max(abs(u).max(),abs(v).max())); Wm=min(Wm,T.records[-1]["W_min"])
            if um[-1]>1.5: onset=(k+1)*dt; break
    except Exception as e: err=type(e).__name__
    return job, "blow-up t=%.4f"%onset if onset else ("%s at t=%.4f"%(err,k*dt) if err else "stable, |u|max end %.3f"%um[-1]), Wm
if __name__=="__main__":
    T=0.3125   # 80 steps at dt N = 0.125
    jobs=[("seq",1e6,0.125,1e-10,T),("c1",1e6,0.125,1e-10,T),("c1",1e6,0.0625,1e-10,T),("c1",1e6,0.03125,1e-10,T),("c1",1e6,0.125,1e-12,T),
          ("c1",1e3,0.125,1e-10,T),("c1",1e4,0.125,1e-10,T),("c1",1e5,0.125,1e-10,T),("seq",1e3,0.125,1e-10,T),("c1",1e3,0.25,1e-10,T),("seq",1e6,0.25,1e-10,T),("seq",1e6,0.0625,1e-10,T)]
    with ProcessPoolExecutor(12) as p:
        for j,s,W in p.map(run,jobs): print(j[:4], s, "W_min %.2e"%W, flush=True)
