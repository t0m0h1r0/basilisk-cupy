import sys, math, numpy as np
exec(open(sys.argv[0].replace("ver.py", "c1.py")).read())
from cases.r0_shear import MU, Shear
from prototypes.mac_v3.s1v3 import S1V3
from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
from prototypes.mac_v3.y5 import exact
from prototypes.mac_v3.advect3 import advect_rate_T
R_=np.roll
for ratio in (1e3,1e5,1e6):
    n=32; ex=Shear(n=(1,2),U=(0.0,0.0)); g=TwoPhaseGridV3(n,"periodic",rho=(ratio,1.0),mu=MU,shear="area")
    f=np.asarray(ex.fraction_cells(n,0.0),float); u,v=exact(ex,n,0.0); dt=0.125/n
    rng=np.random.default_rng(1); psi=0.05*rng.standard_normal(u.shape)/n; cu=u+(R_(psi,-1,1)-psi)*n; cv=v-(R_(psi,-1,0)-psi)*n
    res={}
    for mode in ("seq","c1","full"):
        T=make(g,mode); res[mode]=T.step(f.copy(),u.copy(),v.copy(),cu,cv,dt)+(T,)
    # unsplit C2 written independently: m2 u* = m0 u^n - sum over both sweeps of M donor(Uh)
    T=res["full"][3]; f2=res["full"][0]; m0=g.face_mass(f); m2=g.face_mass(f2)
    for q,(w,c) in enumerate(((u,cu),(v,cv))):
        p=m0[q]*w
        for ax,a,b,_ in T.log:
            Fm=(a,b)[q][0]; G=Fm*np.where(Fm>0,c,R_(c,-1,ax)); p=p-(G-R_(G,1,ax))
        # with the dilatation correction K*u^n (sums to zero over the two sweeps)
        c2=p/m2[q]; got=res["full"][1+q]
        scale=np.abs(c2).max()
        tot={m:float((m2[q]*res[m][1+q]).sum()) for m in res}
        xi=max(np.abs(c-w).max(),0)
        print("ratio %g comp %d: |full - unsplit C2|/|C2| %.1e ; total momentum seq %.12g c1 %.12g ; max|c1-seq|/max|Uh-u| %.3g; max|full-seq|/.. %.3g; margin %.2e W %.2e"%(
            ratio,q,np.abs(got-c2).max()/scale, tot["seq"],tot["c1"], np.abs(res["c1"][1+q]-res["seq"][1+q]).max()/xi, np.abs(got-res["seq"][1+q]).max()/xi, res["seq"][3].records[-1]["margin_min"], res["seq"][3].records[-1]["W_min"]))
