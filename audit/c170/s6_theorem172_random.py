import numpy as np
rng=np.random.default_rng(7)
def build(n=30,nf=90,nc=12,ratio=1e3,neg=True):
    # random graph of nf faces between n CVs (some boundary-free: periodic-like, each face has +/- endpoint)
    Dv=np.zeros((n,nf))
    for f in range(nf):
        i,j=rng.choice(n,2,replace=False);Dv[i,f]=+1;Dv[j,f]=-1       # out of i, into j  -> 1^T Dv = 0
    Pi=rng.normal(size=(nf,n))*(1.0 if neg else 0); 
    if not neg: Pi=np.abs(Pi)
    Pi=Pi/Pi.sum(1,keepdims=True)     # Pi 1 = 1
    # constraint rows with D 1 = 0
    D=rng.normal(size=(nc,n)); D-=D.mean(1,keepdims=True)
    M0=10**rng.uniform(0,np.log10(ratio),n)
    F=rng.normal(size=nf)
    return Dv,Pi,D,M0,F
def step(Dv,Pi,D,M0,F,dt,u0,momF=None,PiOverride=None,symm=True):
    n=len(M0);momF=F if momF is None else momF
    DF=np.matmul(Dv,F); M1=M0-dt*DF
    assert (M1>0).all()
    N=np.matmul(np.matmul(Dv,np.diag(momF)),Pi)
    Ns=0.5*(N-N.T)+0.5*np.diag(np.matmul(Dv,momF)) if symm else N
    s0,s1=np.sqrt(M0),np.sqrt(M1)
    # ubar=(s0 u0+s1 u1)/(s0+s1); M1 u1 - M0 u0 = -dt Ns ubar - dt D^T p ; D ubar=0
    w1=s1/(s0+s1);w0=s0/(s0+s1)
    # unknown (u1,p): [M1+dt Ns W1, dt D^T ; D W1, 0]
    A=np.block([[np.diag(M1)+dt*np.matmul(Ns,np.diag(w1)),dt*D.T],[np.matmul(D,np.diag(w1)),np.zeros((D.shape[0],)*2)]])
    rhs=np.concatenate([M0*u0-dt*np.matmul(Ns,w0*u0),-np.matmul(D,w0*u0)])
    sol=np.linalg.solve(A,rhs);u1=sol[:n];p=sol[n:]
    return M1,u1,p
Dv,Pi,D,M0,F=build()
dt=0.9*np.min(M0/np.maximum(np.abs(np.matmul(Dv,F)),1e-30))*0.5   # keep M1>0 (b<1)
u0=D.shape and np.linalg.svd(D)[2][-1]*0   # placeholder
# u0 satisfying D u0 = 0? not required: step enforces D ubar=0 ; take random u0 with D u0=0 via nullspace
ns=np.linalg.svd(D)[2][D.shape[0]:].T
u0=np.matmul(ns,rng.normal(size=ns.shape[1]))
M1,u1,p=step(Dv,Pi,D,M0,F,dt,u0)
print("M1 min/M0 ratio range",(M1/M0).min(),(M1/M0).max(),"mass-ratio span",M0.max()/M0.min())
print("(1) mass sum",abs(M1.sum()-M0.sum())/M0.sum())
print("(2) momentum sum",abs((M1*u1).sum()-(M0*u0).sum())/abs((M0*u0)).sum())
E0=0.5*(M0*u0*u0).sum();E1=0.5*(M1*u1*u1).sum();print("(4) energy rel",abs(E1-E0)/E0)
# (3) uniform velocity: u0 = c 1
M1c,u1c,pc=step(Dv,Pi,D,M0,F,dt,3.7*np.ones(len(M0)));print("(3) uniform: max|u1-3.7|",abs(u1c-3.7).max(),"max|p|",abs(pc).max())
# necessity probes
# a) momentum transport uses different flux (1% perturbed) -> uniform velocity breaks
_,u1x,_=step(Dv,Pi,D,M0,F,dt,3.7*np.ones(len(M0)),momF=F*(1+0.01*rng.normal(size=len(F))));print("  mismatch mass/momentum flux 1%: uniform err",abs(u1x-3.7).max())
# b) Pi 1 != 1
Pi2=Pi.copy();Pi2[:,0]*=1.01
_,u1y,_=step(Dv,Pi2,D,M0,F,dt,3.7*np.ones(len(M0)));print("  Pi1!=1 (1% on column 0): uniform err",abs(u1y-3.7).max())
# c) unsymmetrised N (plain flux difference) with same midpoint weights: energy change
_,u1z,_=step(Dv,Pi,D,M0,F,dt,u0,symm=False);print("  plain N (no skew split): energy rel",abs(0.5*(M1*u1z*u1z).sum()-E0)/E0)
# d) 2-point average Pi with plain N: energy equality requires which? build 1-D periodic chain, divergence-free flux
n=40;Dv1=np.zeros((n,n))
for f in range(n):Dv1[f,f]+=1;Dv1[(f+1)%n,f]-=1       # face f between f and f+1
Pi_avg=np.zeros((n,n));Pi_up=np.zeros((n,n))
for f in range(n):Pi_avg[f,f]=Pi_avg[f,(f+1)%n]=0.5;Pi_up[f,f]=1
Fc=np.ones(n)*0.7   # divergence-free (constant) flux, M const
for name,Pi_ in [("2pt avg",Pi_avg),("upwind",Pi_up)]:
    N=np.matmul(np.matmul(Dv1,np.diag(Fc)),Pi_);sym=0.5*(N+N.T)-0.5*np.diag(np.matmul(Dv1,Fc));print("  plain N, ",name,": ||sym(N)-1/2 diag(DvF)||",np.linalg.norm(sym))
# 3rd-order face value (centered 4-pt: -1,9,9,-1)/16 with flux-difference form:
Pi4=np.zeros((n,n))
for f in range(n):
    for o,wt in zip([-1,0,1,2],[-1/16,9/16,9/16,-1/16]):Pi4[f,(f+o)%n]+=wt
N=np.matmul(np.matmul(Dv1,np.diag(Fc)),Pi4);print("  plain N, 4-pt 4th-order face: sym(N) norm",np.linalg.norm(0.5*(N+N.T)-0.5*np.diag(np.matmul(Dv1,Fc))))
# time-average weight: replace sqrt weights by arithmetic mean of u -> energy error
s0,s1=np.sqrt(M0),np.sqrt(M1)
