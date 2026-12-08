# C の独立の確かめ（D の台本・数を使わずに）：#518 131 節（定理 163-1・系 1・3・163-2）
import numpy as np
from functools import reduce
MM=lambda *a: reduce(np.matmul,a)
rng=np.random.default_rng(11)
def W(a,b):
    if abs(a-b)<1e-12*max(1,a): return -np.expm1(-a)/a
    if b<1e-300: return np.log1p(a)/a
    return (1-(1+a-b)**(-b/(a-b)))/b
# (0) η=(b/a)(1-W) ∈ [0,1] と 系 163-2（b<=1 なら μ>=1/2・鎖の率<=1/2）
mx_eta=0; worst_mu=9; worst_ch=0; n=0
for _ in range(300000):
    a=10**rng.uniform(-4,6); b=10**rng.uniform(-4,6)
    if 1+a-b<=1e-9: continue
    w=W(a,b); eta=(b/a)*(1-w); mx_eta=max(mx_eta,eta)
    if b<=1:
        mu=1-0.5*(1+b/a)*(1-w); worst_mu=min(worst_mu,mu); worst_ch=max(worst_ch,np.sqrt(b/a)*(1-w)); n+=1
print("(0) η の最大 %.12f ；b<=1 の %d 組で μ の最小 %.6f ，鎖の率の最大 %.6f"%(mx_eta,n,worst_mu,worst_ch))
def trial(nc,r,scale,through=False):
    # 流束の網：F[k,i]（k→i）。全ての制御体積に入る流束が正
    if through:
        F=np.zeros((nc,nc)); nu=scale
        for k in range(nc): F[k,(k+1)%nc]=nu
        m0=np.ones(nc)
    else:
        F=rng.uniform(0,1,(nc,nc))*(rng.uniform(size=(nc,nc))<0.45); np.fill_diagonal(F,0)
        for i in range(nc):
            if F[:,i].sum()==0: F[(i-1)%nc,i]=rng.uniform(0.1,1)
        F*=scale*10**rng.uniform(-1,1)
        Fo0=F.sum(1); Fi0=F.sum(0)
        m0=np.maximum(10**rng.uniform(-0.3,0.3,nc)*np.maximum(Fi0,Fo0)/scale,1e-3)
        m0=np.maximum(m0,(Fo0-Fi0)*1.05+1e-3)
    Fin=F.sum(0); Fout=F.sum(1); a=Fin/m0; b=Fout/m0
    if np.any(1+a-b<=1e-6): return None
    Wv=np.array([W(x,y) for x,y in zip(a,b)]); om=1-Wv
    X=om/Fin; eta=Fout*X
    if through: Z=np.column_stack([np.ones(nc)]+[rng.normal(size=nc) for _ in range(r-1)])
    else: Z=rng.normal(size=(nc,r))
    K0=MM(Z.T,np.diag(1/X),Z)
    Pi=MM(Z,np.linalg.solve(K0,MM(Z.T,np.diag(1/X))))       # v = Pi b0
    R=(np.transpose(F)/Fin[:,None]                              # (R v)_i = Σ_k F[k,i] v_k / Fin_i
    A=MM(R,Pi,np.diag(om))                               # c -> c'
    D=np.sqrt(Fin); nA=np.linalg.norm(MM(np.diag(D),A,np.diag(1/D)),2)
    # 内の連立
    Kmat=K0-MM(Z.T,np.diag(Fin),R,Z)
    L=np.linalg.cholesky(K0); Li=np.linalg.inv(L)
    T=MM(Li,MM(Z.T,np.diag(Fin),R,Z),Li.T)
    nT=np.linalg.norm(T,2); ev=np.linalg.eigvals(MM(Li,(Kmat+Kmat.T)/2,Li.T)).real
    tau=np.sqrt(eta.max()*om.max()); nu=max(a.max(),b.max())
    bound_b=np.sqrt(1-1/(2*(1+nu)))
    return nA,tau,bound_b,nT,ev.min(),eta.max(),nu
viol=[0,0,0,0]; N=0; mxr=0
for _ in range(3000):
    nc=rng.integers(4,10); r=rng.integers(1,4)
    t=trial(nc,r,10**rng.uniform(-1,3))
    if t is None: continue
    nA,tau,bb,nT,evmin,etam,nu=t; N+=1
    viol[0]=max(viol[0],nA-tau); viol[1]=max(viol[1],tau-bb); viol[2]=max(viol[2],nT-tau); viol[3]=max(viol[3],(1-tau)-evmin)
    mxr=max(mxr,nA)
print("(a)(b)(c) 乱数 %d 組：‖𝒜‖−√(ηω) の最大 %.2e ，√(ηω)−√(1−1/(2(1+ν))) の最大 %.2e ，‖𝒯‖−√(ηω) の最大 %.2e ，(1−τ)−強制性 の最大 %.2e（負＝破れ無し）。‖𝒜‖ の最大 %.4f"%(N,*viol,mxr))
# 系 3：通り抜ける系（輪、一様な場が Z に在る）
for nu in (0.25,1,10,250):
    nA,tau,bb,nT,evmin,etam,nu_=trial(8,3,nu,through=True)
    print("系 3 ν=%g：‖𝒜‖_F %.9f 式 %.9f ，強制性 %.9f 式 W=%.9f"%(nu,nA,1-W(nu,nu),evmin,W(nu,nu)))
