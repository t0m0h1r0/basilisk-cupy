import numpy as np
rH=1e3; n=400001; z=np.linspace(-1,1,n); w=0.05
sh=np.where(z<0,1.0,rH)
bump=np.exp(-((z+0.3)/0.1)**2)
def rho(a,c): return 1+(rH-1)*0.5*(1+np.tanh((z-c)/w))+a*bump
F=lambda p:np.array([np.mean(rho(*p))-np.mean(sh),np.mean(1/rho(*p))-np.mean(1/sh)])
p=np.array([-0.3,0.0])
for _ in range(60):
    f0=F(p);J=np.zeros((2,2))
    for j in range(2):
        q=p.copy();q[j]+=1e-7;J[:,j]=(F(q)-f0)/1e-7
    p=p-np.linalg.solve(J,f0)
r=rho(*p);print("params",p,"resid",F(p),"min",r.min(),"max",r.max())
