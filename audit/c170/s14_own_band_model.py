# C の独立の模型：帯の並進（周期・N=32・波数 m=4・U=(1,0)・粘性 0）。D の 482_74 / 482_123c / 482_125 は使わない（定義は 88 節の文書の式から：
#   g=√m u、g1-g0 = S^{-1} L S^{-1} ḡ（S=(√m0+√m2)/2）、L u = -Δ(F ĉ(u)) + ½ u ΔF、拘束 ū∈ker D（ガラーキン）と終わりの質量重みの射影）
import numpy as np, math
N=32; K=2*math.pi*4; h=1.0/N
def cellmass(rho,edges_shift,which):
    """u: CV 中心が面 i (x=i h)、v: セル i。質量 = ∫ρ。帯 [N/8, 3N/8) h を shift だけ +x へ。"""
    lo,hi=(N/8+edges_shift)*h,(3*N/8+edges_shift)*h
    m=np.zeros(N)
    for i in range(N):
        a,b=(i-0.5)*h if which=='u' else i*h,(i+0.5)*h if which=='u' else (i+1)*h
        ov=0.0
        for w in (-1.0,0.0,1.0):                      # 周期
            l,u=lo+w,hi+w; ov+=max(0.0,min(b,u)-max(a,l))
        m[i]=(b-a)+(rho-1.0)*ov
    return m
def ringL(F,theta):
    n=F.size; I=np.eye(n); R=np.roll(I,-1,axis=0)
    FC=F[:,None]*(0.5*(I+R)-0.5*theta*(R-I))
    return -(FC-np.roll(FC,1,axis=0))+0.5*np.diag(F-np.roll(F,1))
def flux(m0,m2,C):
    i0=(3*N)//4; F=np.zeros(N); F[i0]=C*m0[i0]
    for j in range(1,N):
        i=(i0+j)%N; F[i]=F[(i-1)%N]+m0[i]-m2[i]
    return F
def Dmat():
    # unknown [Re u(N), Im u(N), Re v(N), Im v(N)]; cell i between faces i,i+1: (u_{i+1}-u_i)/h + i K v_i = 0
    D=np.zeros((2*N,4*N))
    for i in range(N):
        j=(i+1)%N
        D[i,j]+=1/h; D[i,i]-=1/h; D[i,3*N+i]-=K       # Re: d(Re u) - K Im v
        D[N+i,N+j]+=1/h; D[N+i,N+i]-=1/h; D[N+i,2*N+i]+=K   # Im: d(Im u) + K Re v
    return D
from scipy.linalg import null_space
DD=Dmat(); Z=null_space(DD)
def march(rho,C,theta,ic,constrained=True):
    nstep=int(round(1/C)); 
    mu=[cellmass(rho,k*C,'u') for k in range(nstep+1)]; mv=[cellmass(rho,k*C,'v') for k in range(nstep+1)]
    M=[np.concatenate([a,a,b,b]) for a,b in zip(mu,mv)]
    # initial: streamfunction on faces: Re u = psi(face), Im u = 0 ; v from continuity: v = -(u_{i+1}-u_i)/(h i K) -> Re v = 0? i K v = -D u : v = i (Du)/K -> Re v=0, Im v = (Du)/K
    if ic=='S': psi=np.sin(2*math.pi*np.arange(N)*h)+0.3*np.cos(4*math.pi*np.arange(N)*h)
    else:
        psi=np.zeros(N); psi[(3*N)//8+1]=1.0
    du=(np.roll(psi,-1)-psi)/h
    x0=np.concatenate([psi,np.zeros(N),np.zeros(N),du/K])          # Re v = 0, Im v = (D u)/K
    assert np.abs(np.matmul(DD,x0)).max()<1e-9
    x0=np.matmul(Z,np.matmul(Z.T,x0))
    g=np.sqrt(M[0])*x0
    for k in range(nstep):
        s0,s2=np.sqrt(M[k]),np.sqrt(M[k+1]); S=0.5*(s0+s2)
        Fu=flux(mu[k],mu[k+1],C); Fv=flux(mv[k],mv[k+1],C)
        Lu=ringL(Fu,theta); Lv=ringL(Fv,theta)
        L=np.zeros((4*N,4*N)); 
        for b,Lb in enumerate((Lu,Lu,Lv,Lv)): L[b*N:(b+1)*N,b*N:(b+1)*N]=Lb
        if not constrained:
            y=np.linalg.solve(2*np.diag(S*S)-L,2*S*g); g=2*S*y-g
        else:
            My=2*np.matmul(Z.T*(S*S)[None,:],Z)-np.matmul(np.matmul(Z.T,L),Z)
            yy=np.linalg.solve(My,2*np.matmul(Z.T*S[None,:],g)); gh=2*S*np.matmul(Z,yy)-g
            Pz=np.matmul(s2[:,None]*Z,np.linalg.solve(np.matmul(Z.T*(s2*s2)[None,:],Z),Z.T*s2[None,:])); g=np.matmul(Pz,gh)
    return g/np.linalg.norm(np.sqrt(M[0])*x0), np.sqrt(M[0])*x0
def ratios(rho,theta,ic,constrained,js=range(1,10)):
    Cs=[2.0**-j for j in js]; gs=[march(rho,C,theta,ic,constrained)[0] for C in Cs]
    d=[np.linalg.norm(gs[i]-gs[i+1]) for i in range(len(Cs)-1)]
    return [d[i]/d[i+1] for i in range(len(d)-1)],d
if __name__=="__main__":
    for rho in (1.0,1e3):
        for th in (0.0,1.0):
            for ic in ("L","S"):
                for con in (True,False):
                    r,d=ratios(rho,th,ic,con)
                    print("rho %.0e theta %d ic %s %s ratios"%(rho,th,ic,"con" if con else "free")," ".join("%.2f"%x for x in r),"| last diff %.2e"%d[-1],flush=True)
