# 補題 173-4 の逃げ道の探し：読みを隣のセルへ広げた時、(C)(R) を厳密に満たし、算術の質量を保てるか（0 次の条件だけ。局所の読みの外れ）
import numpy as np
def solve(r,th,W=2,tries=1):
    # bins: cells -W..-1 pure light, c0L (theta), c0H (1-theta), cells 1..W pure heavy ; volumes in units of h
    vol=np.array([1.0]*W+[th,1-th]+[1.0]*W); beta=np.array([1.0]*W+[1.0,1/r]+[1/r]*W)   # light rho=1, heavy rho=r
    nb=len(vol); dofs=list(range(2*W+1))          # dof g -> own cell: -W..-1 -> bins 0..W-1 ; c0 -> special ; 1..W -> bins W+2..
    mass=np.array([1.0]*W+[th*1+(1-th)*r]+[r]*W)  # arithmetic mass /h*... (rho integrated over cell, h=1)
    light=np.array([1,1]*1)[:0]
    isL=np.array([1]*W+[1,0]+[0]*W,float); isH=1-isL
    nd=len(dofs)
    def unpack(x): return x.reshape(nd,nb)
    def F(x):
        nu=unpack(x); sig=nu.sum(1)
        c=sig**2-mass*(nu@beta)
        RL=(nu*isL).sum()-(vol*isL).sum(); RH=(nu*isH).sum()-(vol*isH).sum()
        return np.concatenate([c,[RL,RH]])
    # own reading init: pure dof reads its own bin with sigma=1 ; c0 reads (theta,1-theta) with sigma set by local sol (inconsistent) -> start there
    x=np.zeros((nd,nb))
    for g in range(W): x[g,g]=1
    x[W,W]=th; x[W,W+1]=1-th
    for g in range(W): x[W+1+g,W+2+g]=1
    x=x.ravel()
    for it in range(200):
        f=F(x)
        if np.abs(f).max()<1e-13: break
        J=np.zeros((len(f),len(x)))
        for i in range(len(x)):
            d=np.zeros_like(x); d[i]=1e-7; J[:,i]=(F(x+d)-f)/1e-7
        x=x-np.linalg.lstsq(J,f,rcond=None)[0]
    return x.reshape(nd,nb),np.abs(F(x)).max()
for r in [3,10,100,1e3]:
    nu,res=solve(r,0.5)
    sig=nu.sum(1)
    own=np.zeros_like(nu)
    print("r",r,"resid %.1e"%res,"sigma",np.round(sig,3),"max|nu|",np.abs(nu).max().round(3),"min nu",nu.min().round(3),"c0 row",np.round(nu[2],3))
