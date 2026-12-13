# C の独立の理論（G2・その 119/120）：構成の側の最初の検証。質量の折れ（a=0：ステップの境）の直後の速い変化を、
# 幾何的に寄せた小区間（折れの直後へ向けて刻みを 2 倍ずつ細かく）で解く A1m（定理 172-1 の形：g の中点則＋拘束つきガラーキン＋終わりの質量重みの射影）。
# 同じ解きの数（全体の拘束つきの解きの回数）の一様な刻みと、終わりの状態の誤差（細かい参照解に対する）を比べる。
import numpy as np, math
import s14_own_band_model as M
N=M.N; Z=M.Z
def init_g(ic,rho):
    if ic=='S': psi=np.sin(2*math.pi*np.arange(N)*M.h)+0.3*np.cos(4*math.pi*np.arange(N)*M.h)
    else:
        psi=np.zeros(N); psi[(3*N)//8+1]=1.0
    du=(np.roll(psi,-1)-psi)/M.h
    x0=np.concatenate([psi,np.zeros(N),np.zeros(N),du/M.K]); x0=np.matmul(Z,np.matmul(Z.T,x0))
    m0=np.concatenate([M.cellmass(rho,0.0,'u')]*2+[M.cellmass(rho,0.0,'v')]*2)
    return np.sqrt(m0)*x0, m0
def mass4(rho,tau): return np.concatenate([M.cellmass(rho,tau,'u')]*2+[M.cellmass(rho,tau,'v')]*2)
def step(g,rho,ta,tb,theta=0.0,constrained=True):
    """τ=ta→tb の 1 つの A1m 小ステップ（質量は幾何から厳密。流束 F は質量の差の積み上げ、軽い相の奥で (tb-ta)×質量）。"""
    m0,m2=mass4(rho,ta),mass4(rho,tb); s0,s2=np.sqrt(m0),np.sqrt(m2); S=0.5*(s0+s2); dt=tb-ta
    L=np.zeros((4*N,4*N))
    for b in range(4):
        mb0,mb2=m0[b*N:(b+1)*N],m2[b*N:(b+1)*N]
        F=M.flux(mb0,mb2,dt); L[b*N:(b+1)*N,b*N:(b+1)*N]=M.ringL(F,theta)
    My=2*np.matmul(Z.T*(S*S)[None,:],Z)-np.matmul(np.matmul(Z.T,L),Z)
    yy=np.linalg.solve(My,2*np.matmul(Z.T*S[None,:],g)); gh=2*S*np.matmul(Z,yy)-g
    Pz=np.matmul(s2[:,None]*Z,np.linalg.solve(np.matmul(Z.T*(s2*s2)[None,:],Z),Z.T*s2[None,:]))
    return np.matmul(Pz,gh)
def run(rho,ic,macro_C,q,graded,theta=0.0,where='start'):
    g,_=init_g(ic,rho); nmac=int(round(1/macro_C)); solves=0
    for k in range(nmac):
        t0=k*macro_C
        if graded and q>1:
            bs=[0.0]+[macro_C*2.0**-(q-j) for j in range(1,q+1)]; bs[-1]=macro_C   # 0, C/2^(q-1), ..., C/2, C（始めへ寄せる）
            if where=='start': bps=bs
            elif where=='end': bps=sorted(macro_C-x for x in bs)
            else:
                h2=[macro_C*0.5*x/macro_C for x in bs]; bps=sorted(set([x for x in h2]+[macro_C-x for x in h2]))
        elif q>1: bps=[macro_C*j/q for j in range(q+1)]
        else: bps=[0.0,macro_C]
        for a,b in zip(bps[:-1],bps[1:]):
            g=step(g,rho,t0+a,t0+b,theta); solves+=1
    return g,solves
if __name__=="__main__":
    import sys
    rho=float(sys.argv[1]); ic=sys.argv[2]
    gref,_=run(rho,ic,2.0**-10,1,False)
    n0=np.linalg.norm(init_g(ic,rho)[0])
    print("rho %.0e ic %s：寄せる向きの比べ（macro C=1/4。解きの数 n、誤差）"%(rho,ic))
    for where in ('start','end','both'):
        row=[]
        for q in (2,3,4,6,8):
            gg,sol=run(rho,ic,0.25,q,True,where=where); row.append((q,sol,np.linalg.norm(gg-gref)/n0))
        print(" 寄せる先：%s  "%where," | ".join("q%d n%d %.1e"%r for r in row),flush=True)
