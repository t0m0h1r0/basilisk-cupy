# D の案 A（小区間を質量の変わる割合で切る：どの制御体積の質量も、1 つの小区間で (1+δ) 倍より変えない）を、C の独立の模型で。
# 中の式は C の A1m（中点則・拘束つき）、運ぶ値は θ=0（両側の平均）・θ=1（提供側）の両方。
import numpy as np, math, sys
import s14_own_band_model as M
import s16_graded as G
def mass_breaks(rho,C,delta,t0=0.0):
    """macro ステップ [t0, t0+C] の小区間の境（τ）。質量は区間内で線形（折れはステップの境）：各制御体積の質量が 1 つの小区間で (1+δ) 倍・1/(1+δ) 倍を超えない最大の幅。"""
    m_a=G.mass4(rho,t0); m_b=G.mass4(rho,t0+C); slope=(m_b-m_a)/C
    t=t0; bps=[t0]; end=t0+C
    while t<end-1e-15:
        m=m_a+slope*(t-t0)
        w=np.full(m.shape,np.inf)
        up=slope>1e-30; dn=slope<-1e-30
        w[up]=delta*m[up]/slope[up]
        w[dn]=(1.0-1.0/(1.0+delta))*m[dn]/(-slope[dn])
        t=min(end,t+float(w.min())); bps.append(t)
    return bps
def run_mass(rho,ic,macro,delta,theta):
    g,_=G.init_g(ic,rho); nmac=int(round(1/macro)); n=0
    for k in range(nmac):
        t0=k*macro; bps=mass_breaks(rho,macro,delta,t0)
        for a,b in zip(bps[:-1],bps[1:]):
            g=G.step(g,rho,a,b,theta); n+=1
    return g,n
if __name__=="__main__":
    rho=float(sys.argv[1]); ic=sys.argv[2]; theta=float(sys.argv[3])
    n0=np.linalg.norm(G.init_g(ic,rho)[0])
    gref,nref=G.run(rho,ic,1/16,12,True,theta=theta,where='both')
    print("rho %.0e ic %s theta %d  参照（両端へ寄せた 1/16・q12：解き %d）"%(rho,ic,theta,nref),flush=True)
    for delta in (1.0,0.5,0.25):
        row=[]
        for macro in (0.25,0.125,1/16):
            g,n=run_mass(rho,ic,macro,delta,theta); gu,nu=G.run(rho,ic,1.0/(n),1,False,theta=theta) if False else (None,None)
            row.append((macro,n,np.linalg.norm(g-gref)/n0))
        print(" δ=%.2f ："%delta," | ".join("C=1/%d n%d err %.1e"%(round(1/m),n,e) for m,n,e in row),flush=True)
    # 同じ解きの数の一様（C=1/n）
    uni=[]
    for n in (16,32,64,128):
        gu,_=G.run(rho,ic,1.0/n,1,False,theta=theta); uni.append((n,np.linalg.norm(gu-gref)/n0))
    print(" 同じ解きの数の一様（C=1/n）：","  ".join("n%d %.1e"%x for x in uni),flush=True)
