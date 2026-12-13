# C の独立の理論（G2・その 119）(1)：1 ステップの中の圧力 p(t) の時間の構造。連続時間の拘束つき系（質量は帯の幾何から厳密に線形・区分線形）を細かい RK4 で積分し、
# ステップの中の p(t) を取り、多項式での近似の誤差（チェビシェフ補間）が、次数 s と C×密度比 にどう依るかを測る。s14_own_band_model の幾何・質量・発散を使う。
import numpy as np, math, sys
import s14_own_band_model as M
N=M.N; Z=M.Z; DD=M.DD
def masses_at(rho,tau):                      # tau：進んだセル数（連続）
    return np.concatenate([M.cellmass(rho,tau,'u'),M.cellmass(rho,tau,'u'),M.cellmass(rho,tau,'v'),M.cellmass(rho,tau,'v')])
def flux_rate(rho,tau,dtau=1e-7):             # 質量流束の率：質量の時間変化から F_i - F_{i-1} = -dm/dtau （軽い相の奥 F=m）をリングで積み上げ
    mp=masses_at(rho,tau+dtau); mm=masses_at(rho,tau-dtau); dm=(mp-mm)/(2*dtau)
    Fs=[]
    for b in range(4):
        m0=masses_at(rho,tau)[b*N:(b+1)*N]; d=dm[b*N:(b+1)*N]
        i0=(3*N)//4; F=np.zeros(N); F[i0]=1.0*m0[i0]/h_*0 + m0[i0]/ (1.0/N) * (1.0/N)  # F=ρ_light U h ... 速度 1・断面 1：m0/h * 1 (= 軽い相で ρ=1 → 1) を質量/ h
        F[i0]=m0[i0]*N                        # 1 セルあたりの質量 m0 = h → F = 1
        for j in range(1,N):
            i=(i0+j)%N; F[i]=F[(i-1)%N]-d[i]    # F_i - F_{i-1} = -dm_i/dtau
        Fs.append(F)
    return Fs
h_=1.0/N
def Lhat(rho,tau,theta=0.0):
    Fs=flux_rate(rho,tau); L=np.zeros((4*N,4*N))
    for b in range(4):
        n=N; I=np.eye(n); R=np.roll(I,-1,axis=0)
        FC=Fs[b][:,None]*(0.5*(I+R)-0.5*theta*(R-I))
        L[b*N:(b+1)*N,b*N:(b+1)*N]=-(FC-np.roll(FC,1,axis=0))
    return L,np.concatenate(Fs)
def rhs_and_p(rho,tau,u,theta=0.0):
    m=masses_at(rho,tau); L,Fall=Lhat(rho,tau,theta)
    dF=np.concatenate([Fall[b*N:(b+1)*N]-np.roll(Fall[b*N:(b+1)*N],1) for b in range(4)])
    A=L+np.diag(dF)                          # M u' = A u - D^T p ;  A = L + diag(ΔF)  （M' = -diag(ΔF)）
    Mi=1.0/m
    S=(DD*Mi[None,:])@DD.T
    r=(DD*Mi[None,:])@(A@u)
    p=np.linalg.solve(S,r)
    up=Mi*(A@u-DD.T@p)
    return up,p
def sample_p(rho,tau0,tau1,u,nsub,theta=0.0):
    taus=np.linspace(tau0,tau1,nsub+1); dt=taus[1]-taus[0]; ps=[]
    for k in range(nsub+1):
        _,p=rhs_and_p(rho,taus[k],u,theta); ps.append(p)
        if k==nsub: break
        t=taus[k]
        k1,_=rhs_and_p(rho,t,u,theta); k2,_=rhs_and_p(rho,t+dt/2,u+dt/2*k1,theta); k3,_=rhs_and_p(rho,t+dt/2,u+dt/2*k2,theta); k4,_=rhs_and_p(rho,t+dt,u+dt*k3,theta)
        u=u+dt/6*(k1+2*k2+2*k3+k4)
    return taus,np.array(ps),u
def evolve(rho,tau0,tau1,u,nsub,theta=0.0):
    taus=np.linspace(tau0,tau1,nsub+1); dt=taus[1]-taus[0]
    for k in range(nsub):
        t=taus[k]
        k1,_=rhs_and_p(rho,t,u,theta); k2,_=rhs_and_p(rho,t+dt/2,u+dt/2*k1,theta); k3,_=rhs_and_p(rho,t+dt/2,u+dt/2*k2,theta); k4,_=rhs_and_p(rho,t+dt,u+dt*k3,theta)
        u=u+dt/6*(k1+2*k2+2*k3+k4)
    return u
def init_u(ic='L'):
    psi=np.zeros(N)
    if ic=='S': psi=np.sin(2*math.pi*np.arange(N)*h_)+0.3*np.cos(4*math.pi*np.arange(N)*h_)
    else: psi[(3*N)//8+1]=1.0
    du=(np.roll(psi,-1)-psi)/h_
    x0=np.concatenate([psi,np.zeros(N),np.zeros(N),du/M.K]); return np.matmul(Z,np.matmul(Z.T,x0))
if __name__=="__main__":
    from numpy.polynomial import chebyshev as Ch
    for rho in (10.0,100.0,1000.0):
        for C in (0.25,0.0625):
            u0=init_u('L'); taus,ps,_=sample_p(rho,0.0,C,u0,600)
            x=2*(taus-taus[0])/(taus[-1]-taus[0])-1; sc=np.abs(ps).max()
            res=[]
            for s in (2,4,8,16,32,64,128):
                cf=Ch.chebfit(x,ps,s); fit=Ch.chebval(x,cf).T; res.append(np.abs(fit-ps).max()/sc)
            print("rho %.0e C %.4f  C*rho %.1f  max|p| %.2e | rel. poly-fit error at degree 2,4,8,16,32,64,128:"%(rho,C,C*rho,sc)," ".join("%.1e"%e for e in res),flush=True)
