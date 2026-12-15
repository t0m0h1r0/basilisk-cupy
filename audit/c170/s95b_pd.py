"""s95 の P-7 の解の集合の中で、尺度つきの最小の固有値を上げる自前の探し（D の「見つけた解」は入力にできない：D の台本は未公開のため、自前で探す）。
S = D^{-1/2} 𝓜 D^{-1/2}、D=diag(ρ×体積)（トレース λ は ρ×1）。罰則：γ Σ(X/ρ_軽)²。最後に、条件の残り・最小の固有値・X÷ρ_軽・運動量の読みの寄与 c_lin を並べる。"""
import numpy as np, sympy as sp, sys
from scipy.optimize import minimize
import s95_q3 as Q
def run(rho_r,th,seed=0):
    A,b,syms,rows=Q.system(rho_r,th,'P7'); L=Q.LAST
    An=np.array(A.tolist(),dtype=float); bn=np.array(b.tolist(),dtype=float).ravel()
    x0=np.linalg.lstsq(An,bn,rcond=None)[0]; U,S,Vt=np.linalg.svd(An); rk=int((S>1e-9).sum()); N0=Vt[rk:].T
    res0=np.abs(np.linalg.multi_dot([An,x0])-bn).max()
    n=L['n']; M=L['M']; fM=sp.lambdify(syms,sp.Matrix(n,n,lambda i,j: M.get((min(i,j),max(i,j)),0)),'numpy')
    cols=L['cols']; rho=L['rho']; vol=L['vol']
    dd=np.array([rho[c[0]]*(vol(*c) if c[1]>=0 else 1.0) for c in cols],dtype=float)
    ci=L['ci']; 
    def Mat(z): return np.array(fM(*(x0+np.linalg.multi_dot([N0,z]))),dtype=float)
    def Ssc(z): Mm=Mat(z); return Mm/np.sqrt(np.outer(dd,dd))
    xl=[(ci[a],ci[b]) for (a,b) in L['Xs']]
    def xr(z): Mm=Mat(z); return max(abs(Mm[i,j])/min(dd[i],dd[j]) if False else abs(Mm[i,j])/min(rho['l'],rho['r']) for (i,j) in xl)
    # 窓の列だけ（遠い列は対角）
    def mineig(z):
        S_=Ssc(z); return np.linalg.eigvalsh(S_).min()
    rng=np.random.default_rng(seed); best=(-9,None)
    def obj(z):
        S_=Ssc(z); w=np.linalg.eigvalsh(S_); soft=-np.log(np.sum(np.exp(-30*w)))/30   # 滑らかな最小
        pen=3*sum((Mat(z)[i,j]/min(rho['l'],rho['r']))**2 for (i,j) in xl)
        return -(soft)+pen
    for t in range(3):
        z0=rng.normal(0,0.1,N0.shape[1]); r=minimize(obj,z0,method='L-BFGS-B',options=dict(maxiter=400))
        m=mineig(r.x)
        if m>best[0]: best=(m,r.x)
    z=best[1]; Mm=Mat(z); res=np.abs(np.linalg.multi_dot([An,(x0+np.linalg.multi_dot([N0,z]))])-bn).max()
    return dict(res=res,res0=res0,mineig=best[0],Xmax=xr(z),zmin_norm=mineig(np.zeros(N0.shape[1])),free=N0.shape[1],Mm=Mm,L=L,syms=syms,x=x0+np.linalg.multi_dot([N0,z]))
if __name__=='__main__':
    th=sp.Rational(sys.argv[1])
    for rho_r in (1,10,1000):
        o=run(rho_r,th)
        L=o['L']; ci=L['ci']; Mm=o['Mm']; cols=L['cols']; cs=L['cs']
        # c_lin：端の塊の運動量の読みへの寄与 = Σ_{窓}(𝓜−対角) の 1 次のモーメント = 1ᵀ(M−diag(ρ vol))s のうち、窓の列
        dm=np.array([L['rho'][c[0]]*(L['vol'](*c) if c[1]>=0 else 0.0) for c in cols],dtype=float)
        s_vec=np.array([float(cs(*c)) for c in cols]); clin=np.linalg.multi_dot([np.ones(len(cols)),(Mm-np.diag(dm)),s_vec])
        print("ρ_r=%d θ=%s：自由 %d｜条件の残り %.1e｜最小ノルム解の尺度つき最小固有値 %.4f→探した後 %.4f｜X÷ρ_軽 の最大 %.4f｜c_lin=%.5f（式 (ρ_r−ρ_l)/24=%.5f）"%(rho_r,th,o['free'],o['res'],o['zmin_norm'],o['mineig'],o['Xmax'],clin,(rho_r-1)/24),flush=True)
