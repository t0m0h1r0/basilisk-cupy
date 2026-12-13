import numpy as np
rng=np.random.default_rng(1)
# ---- S1: 1-D (mu u')' = -f. own quadrature. sharp x_I=0.5, mu1=1, mu2=r. smoothing m(xi): arith (mu linear in sigma), harm (1/mu linear in sigma)
def solve(mufun,f,N=400001):
    x=np.linspace(0,1,N); xm=0.5*(x[1:]+x[:-1]); inv=1/mufun(xm); dx=np.diff(x)
    J0=np.concatenate([[0],np.cumsum(inv*dx)])
    J1=np.concatenate([[0],np.cumsum(xm*inv*dx)])
    tau=(1+f*J1[-1])/J0[-1]
    return x,tau*J0-f*J1
def mk(r,eps,kind):
    sig=lambda z:0.5*(1+np.tanh(z/2))
    if kind=='sharp': return lambda x: np.where(x<0.5,1.0,r)
    if kind=='arith': return lambda x: 1+(r-1)*sig((x-0.5)/eps)
    if kind=='harm':  return lambda x: 1/(1+(1/r-1)*sig((x-0.5)/eps))
print("S1 f=0 r=1e3: err near interface / eps, far-left err/eps (arith,harm)")
for eps in [4e-3,2e-3,1e-3,5e-4]:
    x,us=solve(mk(1e3,0,'sharp'),0.0)
    out=[]
    for kind in ['arith','harm']:
        x,ue=solve(mk(1e3,eps,kind),0.0)
        near=np.abs(ue-us)[np.abs(x-0.5)<10*eps].max(); far=abs(ue-us)[np.argmin(abs(x-0.25))]
        out+= [near/eps,far/eps]
    print(eps,["%.4g"%v for v in out])
print("S1 f=1 harm (kappa0=0): far-left err/eps^2")
for eps in [4e-3,2e-3,1e-3]:
    x,us=solve(mk(1e3,0,'sharp'),1.0); x,ue=solve(mk(1e3,eps,'harm'),1.0)
    i=np.argmin(abs(x-0.25)); print(eps,(ue-us)[i]/eps**2)
# ratio mu=1 -> no error
x,us=solve(mk(1.0,0,'sharp'),0.0); x,ue=solve(mk(1.0,1e-3,'arith'),0.0); print("r=1 err",abs(ue-us).max())
# ---- S2 lemmas
bad=0;mn=[]
for _ in range(3000):
    rH=10**rng.uniform(0.3,6); n=400; z=np.linspace(-1,1,n)
    phi=np.clip(np.sort(rng.random(n)) if rng.random()<.5 else rng.random(n),0,1)
    rho=1+(rH-1)*phi; th=(rho.mean()-1)/(rH-1); inv_sharp=(1-th)+th/rH
    d=np.mean(1/rho)-inv_sharp; mn.append(d); 
    if d>1e-14: bad+=1
print("S2 lemma170-1 violations",bad,"max diff",max(mn))
# overshoot counterexample: rho outside [1,rH] can match both zeroth moments
rH=1e3; n=2001; z=np.linspace(-1,1,n)
sh=np.where(z<0,1.0,rH); 
# rho = a + b*tanh-ish plus undershoot bump: solve two params (amp of two bumps) to match mean rho and mean 1/rho
base=1+(rH-1)*0.5*(1+np.tanh(z/0.1))
b1=np.exp(-((z+0.5)/0.05)**2); b2=np.exp(-((z-0.5)/0.05)**2)
F=lambda p:[np.mean(base+p[0]*b1+p[1]*b2)-np.mean(sh),np.mean(1/(base+p[0]*b1+p[1]*b2))-np.mean(1/sh)]
p=np.zeros(2)
for _ in range(50):
    f0=np.array(F(p));Jm=np.zeros((2,2))
    for j in range(2):
        q=p.copy();q[j]+=1e-6;Jm[:,j]=(np.array(F(q))-f0)/1e-6
    p=p-np.linalg.solve(Jm,f0)
rho2=base+p[0]*b1+p[1]*b2
print("S2 overshoot match: residual",F(p),"rho range",rho2.min(),rho2.max(),"positive",rho2.min()>0)
