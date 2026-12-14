import numpy as np, sys
from s87_alpha2a_closure import *
p,b,th=2,3,float(sys.argv[1]); n=14
maps=setup(p,th,n); nfree=sum(m[1].shape[1] for m in maps); nb=6
rng=np.random.default_rng(1)
for s in range(6):
    x0=np.concatenate([rng.normal(0,1,nfree),np.eye(b)[np.triu_indices(b)]+0.3*rng.normal(size=nb)])
    sol=least_squares(residual,x0,args=(maps,b,n),xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=2000)
    x=sol.x; hb=x[nfree:]; Hb=np.zeros((b,b));t=0
    for a in range(b):
        for c in range(a,b): Hb[a,c]=Hb[c,a]=hb[t];t+=1
    print("θ=%.2f max残り %.2e｜|助変数| %.2e｜H_B 固有値 %s｜nfev %d"%(th,np.abs(sol.fun).max(),np.abs(x[:nfree]).max(),np.round(np.linalg.eigvalsh(Hb),4),sol.nfev))
