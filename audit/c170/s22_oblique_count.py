# D の順 178 の「案 A の全体の切り方の数」を、幾何から独立に数え直す（質量の式は自分で組む：セルの体積率は半平面の面積の厳密な式、面の質量は両隣の平均）
import numpy as np, sys, math
N=18; h=1.0/N
def A(s,a,b):          # 単位正方形 ∩ {a x + b y <= s} の面積（厳密：包除）
    p=lambda z: np.maximum(z,0.0)
    if b==0: return np.clip(s/a,0.0,1.0)
    return (p(s)**2-p(s-a)**2-p(s-b)**2+p(s-a-b)**2)/(2*a*b)
def cellfrac(t,mx,my):
    I,J=np.meshgrid(np.arange(N),np.arange(N),indexing="ij")
    base=mx*(I*h-t)+my*J*h
    a=mx*h; b=my*h; out=np.zeros((N,N))
    for k in range(-8,10):
        for c,sg in ((0.63,1.0),(0.13,-1.0)):
            out+=sg*A(c+k-base,a,b)
    return out
def facemass(t,mx,my,eps):
    m=eps+(1-eps)*cellfrac(t,mx,my)
    return np.concatenate([((m+np.roll(m,1,axis=0))/2).ravel(),((m+np.roll(m,1,axis=1))/2).ravel()])
def ok(m0,m1,d): r=m1/m0; return bool(np.all((r<=1+d)&(r>=1/(1+d))))
def cut(t0,t1,mx,my,eps,d):
    t=t0; n=0
    while t<t1-1e-15:
        m0=facemass(t,mx,my,eps); hi=t1-t
        if ok(m0,facemass(t1,mx,my,eps),d): t=t1; n+=1; continue
        dt=hi*2.0**-60; last=0.0
        while dt<hi and ok(m0,facemass(t+dt,mx,my,eps),d): last=dt; dt*=1.5
        lo,up=last,min(dt,hi)
        for _ in range(60):
            mid=(lo+up)/2
            if ok(m0,facemass(t+mid,mx,my,eps),d): lo=mid
            else: up=mid
        t+=max(lo,hi*2.0**-60); n+=1
    return n
def count(mx,my,rho,C,d,offs=(0.0,0.37,0.71)):
    eps=1.0/rho; tot=[]; K=int(round(1/C))
    for o in offs:
        n=sum(cut(o*h+k*C*h,o*h+(k+1)*C*h,mx,my,eps,d) for k in range(K)); tot.append(n/K)
    return float(np.mean(tot)),tot
if __name__=="__main__":
    for rho in (1e3,1e6):
        for (mx,my) in ((3,1),(3,0)):
            m,t=count(mx,my,rho,0.25,1.0)
            print("rho=%.0e (mx,my)=(%d,%d) C=1/4 d=1：1 ステップの平均 %.2f（位相ごと %s）"%(rho,mx,my,m,["%.2f"%x for x in t]),flush=True)
