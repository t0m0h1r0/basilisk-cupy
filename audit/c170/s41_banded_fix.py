# 局所の保存と直交（Σ m u²）を、同時に厳密に保つ 1 ステップ：E=exp(Ω+Γ)、Γ は歪対称・帯幅 2 の局所の補正（最小ノルム）で、E v0=v1（v=M^{1/2}1）を厳密に満たす。拘束なし・2 点の平均・a=0（1 ステップに 1 区間）。
import numpy as np, math, sys
import scipy.linalg as sla
import s35_magnus as S35
N=S35.N
pairs=[(i,(i+d)%N) for i in range(N) for d in (1,2)]
def Gam(x):
    G=np.zeros((N,N))
    for (p,(i,j)) in zip(x,pairs): G[i,j]+=p; G[j,i]-=p
    return G
def fixed_step(R,j,t0,t1,stage=2):
    Om=S35.omega(R,j,t0,t1,stage); m0=R.m0(t0); m1=R.m0(t1); v0=np.sqrt(m0); v1=np.sqrt(m1)
    x=np.zeros(len(pairs))
    for it in range(12):
        E=sla.expm(Om+Gam(x)); r=np.matmul(E,v0)-v1
        if np.abs(r).max()<1e-14*np.abs(v1).max(): break
        Jc=np.zeros((N,len(pairs))); e=1e-7
        for q in range(len(pairs)):
            xx=x.copy(); xx[q]+=e; Jc[:,q]=(np.matmul(sla.expm(Om+Gam(xx)),v0)-np.matmul(E,v0))/e
        dx=np.linalg.lstsq(Jc,-r,rcond=1e-12)[0]; x=x+dx
    E=sla.expm(Om+Gam(x))
    return E,np.abs(np.matmul(E,v0)-v1).max(),np.abs(x).max(),m0,m1
if __name__=="__main__":
    rho=float(sys.argv[1]); ic=sys.argv[2]; a=0.0; Cs=[1/4,1/16,1/64]
    psi=S35.init_u(ic); R0=S35.Ring(rho); m0a=R0.m0(a); g0=np.sqrt(m0a)*psi; n0=np.linalg.norm(g0); gr=S35.reference(rho,g0,a)
    out=[]
    for C in Cs:
        g=g0.copy(); K=int(round(1/C)); res=0.0; gmax=0.0; ofd=0.0
        for k in range(K):
            t0,t1=a+k*C,a+(k+1)*C; j=int(math.floor(0.5*(t0+t1)))
            E,r,gm,m0,m1=fixed_step(R0,j,t0,t1); res=max(res,r); gmax=max(gmax,gm); g=np.matmul(E,g)
            P=np.sqrt(m1)[:,None]*E*np.sqrt(m0)[None,:]; ofd=max(ofd,np.abs(P.sum(axis=0)-m0).max()/np.abs(P).max())
        mend=R0.m0(a+1.0); u=g/np.sqrt(mend)
        mom=abs((mend*u).sum()-(m0a*psi).sum())/np.abs(m0a*psi).sum()
        out.append((np.linalg.norm(g-gr)/n0,mom,abs(np.linalg.norm(g)/n0-1),res,gmax,ofd))
    o=[math.log(out[i][0]/out[i+1][0])/math.log(Cs[i]/Cs[i+1]) for i in range(2)]
    print("rho %.0e %s 帯幅 2 の補正 Γ：誤差 %s 次数 %s | 運動量のずれ %s | Σmu² の変化 %s | E v0−v1 の残差 %s | ‖Γ‖max %s | 列の和の欠け %s"%(rho,ic,["%.2e"%x[0] for x in out],["%.2f"%x for x in o],["%.1e"%x[1] for x in out],["%.1e"%x[2] for x in out],["%.1e"%x[3] for x in out],["%.1e"%x[4] for x in out],["%.1e"%x[5] for x in out]),flush=True)
