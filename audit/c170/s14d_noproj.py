# 機構の探り：拘束つきで、終わりの質量重みの射影 Pz を外した版（ガラーキンの y だけ）で、比がどう変わるか
import numpy as np, math
import s14_own_band_model as M
N=M.N; Z=M.Z
def march_noproj(rho,C,theta,ic):
    nstep=int(round(1/C))
    mu=[M.cellmass(rho,k*C,'u') for k in range(nstep+1)]; mv=[M.cellmass(rho,k*C,'v') for k in range(nstep+1)]
    Ms=[np.concatenate([a,a,b,b]) for a,b in zip(mu,mv)]
    g0=M.march.__defaults__ and None
    # 同じ初期値
    h=M.h; K=M.K
    if ic=='S': psi=np.sin(2*math.pi*np.arange(N)*h)+0.3*np.cos(4*math.pi*np.arange(N)*h)
    else:
        psi=np.zeros(N); psi[(3*N)//8+1]=1.0
    du=(np.roll(psi,-1)-psi)/h
    x0=np.concatenate([psi,np.zeros(N),np.zeros(N),du/K]); x0=np.matmul(Z,np.matmul(Z.T,x0))
    g=np.sqrt(Ms[0])*x0; n0=np.linalg.norm(g)
    for k in range(nstep):
        s0,s2=np.sqrt(Ms[k]),np.sqrt(Ms[k+1]); S=0.5*(s0+s2)
        Fu=M.flux(mu[k],mu[k+1],C); Fv=M.flux(mv[k],mv[k+1],C)
        Lu=M.ringL(Fu,theta); Lv=M.ringL(Fv,theta)
        L=np.zeros((4*N,4*N))
        for b,Lb in enumerate((Lu,Lu,Lv,Lv)): L[b*N:(b+1)*N,b*N:(b+1)*N]=Lb
        My=2*np.matmul(Z.T*(S*S)[None,:],Z)-np.matmul(np.matmul(Z.T,L),Z)
        yy=np.linalg.solve(My,2*np.matmul(Z.T*S[None,:],g)); g=2*S*np.matmul(Z,yy)-g
    return g/n0
for ic in ("L","S"):
    gs=[march_noproj(1e3,2.0**-j,0.0,ic) for j in range(1,10)]
    d=[np.linalg.norm(gs[i]-gs[i+1]) for i in range(len(gs)-1)]
    print("no final projection, central, rho1e3, ic",ic,"ratios"," ".join("%.2f"%(d[i]/d[i+1]) for i in range(len(d)-1)),"| norms C=1/4,1/16,1/256: %.5f %.5f %.5f"%(np.linalg.norm(gs[1]),np.linalg.norm(gs[3]),np.linalg.norm(gs[7])),flush=True)
