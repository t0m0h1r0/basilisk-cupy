"""P-α の (c) 正定値：(a)＋(N1)・X=0 の解の集合の中で、相ごとの計量の塊（窓の 7 列：λ・切られた部分・節点 1..5）の尺度つきの最小の固有値を最大化（滑らかな最小・倍精度）。尺度 D=diag(ρ×体積)、トレースは ρ×1（段階 2 と同じ）。方式の名：(ii)・読みの中は CCD（s109 の組み立て）。"""
import numpy as np, sympy as sp, sys
from scipy.optimize import minimize
import s109_palpha_rank as Q
R=sp.Rational
def run(rho_l,rho_r,th,seed=0):
    n,A,b=Q.build(rho_l,rho_r,th,'P11',1,True,True); syms=Q.SYMS; rho=Q.GEOM['rho']; thw=Q.GEOM['thw']
    An=np.array(A.tolist(),dtype=float); bn=np.array(b.tolist(),dtype=float).ravel()
    x0=np.linalg.lstsq(An,bn,rcond=None)[0]; U,S,Vt=np.linalg.svd(An); rk=int((S>1e-9).sum()); N0=Vt[rk:].T
    res=np.abs(np.dot(An,x0)-bn).max()
    idx={str(s):i for i,s in enumerate(syms)}; win=[-1,0,1,2,3,4,5]
    def block(a,x):
        M=np.zeros((7,7))
        for i,ci in enumerate(win):
            for j,cj in enumerate(win):
                if i<=j: nm='C_%s%d_%d'%(a,ci,cj); M[i,j]=M[j,i]=float(x[idx[nm]])
        rr=float(rho[a]); D=np.array([rr*(float(thw[a]) if c==0 else (1.0 if c>=1 else 0.0)) for c in win]); base=np.diag(D)
        Dsc=np.array([rr*(float(thw[a]) if c==0 else 1.0) for c in win])
        Mf=base+rr*M; return Mf/np.sqrt(np.outer(Dsc,Dsc))
    def mineig(z):
        x=x0+np.dot(N0,z); return min(np.linalg.eigvalsh(block(a,x)).min() for a in 'lr')
    def obj(z):
        x=x0+np.dot(N0,z); w=np.concatenate([np.linalg.eigvalsh(block(a,x)) for a in 'lr']); return np.log(np.sum(np.exp(-30*w)))/30
    rng=np.random.default_rng(seed); best=(-9,None)
    for t in range(4):
        r=minimize(obj,rng.normal(0,0.1,N0.shape[1]),method='L-BFGS-B',options=dict(maxiter=300)); m=mineig(r.x)
        if m>best[0]: best=(m,r.x)
    return res,best[0],N0.shape[1]
if __name__=='__main__':
    cfg=[('I',R(1,4)),('I',R(3,4)),('J',R(1,2)),('J',R(1,4))]
    for typ,th in cfg:
        for rho_B in (1,10,1000):
            rl,rr=((1,rho_B) if typ=='I' else (rho_B,1))
            res,m,free=run(rl,rr,th); print("界面%s θ_ℓ=%s ρ_ℓ=%s ρ_r=%s：自由 %d・条件の残り %.1e・尺度つきの最小の固有値（探した最大）%.4f"%(typ,th,rl,rr,free,res,m),flush=True)
