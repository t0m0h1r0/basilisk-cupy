import numpy as np, sys
from numpy.polynomial import chebyshev as Ch
import s15_pressure_in_step as P
ic=sys.argv[1]
print("ic",ic,"：ステップの中の p(τ) の、チェビシェフ多項式での近似（最小自乗、601 点）：相対誤差 ≤1e-2・1e-3 に要る最小の次数")
for rho in (10.0,100.0,1000.0,10000.0):
    for C in (0.25,1/16,1/64):
        u0=P.init_u(ic); taus,ps,_=P.sample_p(rho,0.0,C,u0,600)
        x=2*(taus-taus[0])/(taus[-1]-taus[0])-1; sc=np.abs(ps).max()
        need={}
        for tol in (1e-2,1e-3):
            for s in list(range(1,40))+list(range(40,200,5)):
                cf=Ch.chebfit(x,ps,s); err=np.abs(Ch.chebval(x,cf).T-ps).max()/sc
                if err<=tol: need[tol]=s; break
            else: need[tol]=">200"
        print("rho %.0e C 1/%d  C*rho %7.1f sqrt(C*rho) %5.1f  degree for 1e-2: %s  for 1e-3: %s"%(rho,round(1/C),C*rho,np.sqrt(C*rho),need[1e-2],need[1e-3]),flush=True)
