# D の (E1)(E2) と小区間の数の式の、独立の数値の確かめ（式は #518 の 176.1・176.2 節の文から。導出は自分でも行った）
import numpy as np, math
rng=np.random.default_rng(3)
n,m=40,9
Dm=rng.normal(size=(m,n)); Dm-=Dm.mean(axis=1,keepdims=True)           # 拘束 D（行の和 0）
Z=np.linalg.svd(Dm)[2][m:].T                                            # D の零空間の基底
M0=10**rng.uniform(0,2,n); S=[3,7,11,20]                                # 質量が変わる制御体積の集合 S
dM=np.zeros(n); dM[S]=rng.uniform(5,500,len(S))                         # ΔM（対角、S の上だけ）
T=rng.normal(size=(n,n)); T=T-T.T+np.diag(rng.normal(size=n))           # 運ぶ行列（形は問わない）
u0=np.matmul(Z,rng.normal(size=Z.shape[1]))
def P(M): return np.matmul(Z,np.linalg.solve(np.matmul(Z.T,np.matmul(np.diag(M),Z)),Z.T))
# (E1)：d(M(θ)u)/dθ = T u − Dᵀπ, D u=0  を RK4 で積分した u(1) と、u(θ)=𝒫(θ)(M0 u0 + T U(θ))（U=∫u）を比べる（連立: 正方の線形系で解く）
def rhs(th,u): 
    M=M0+th*dM; Pm=P(M)
    # (M u)' = T u − Dᵀπ ⇒ M u' + M' u = T u − Dᵀπ, D u = 0 ⇒ u' = 𝒫'... 射影の形：u' = M^{-1}(T u − dM u) − M^{-1}Dᵀ π,  D u'=0
    A=np.matmul(T,u)-dM*u; Mi=1.0/M
    S_=np.matmul(Dm,Mi[:,None]*Dm.T); pi=np.linalg.solve(S_,np.matmul(Dm,Mi*A)); return Mi*(A-np.matmul(Dm.T,pi))
def rk4(f,y,a,b,N=4000):
    h=(b-a)/N; t=a
    for _ in range(N):
        k1=f(t,y);k2=f(t+h/2,y+h/2*k1);k3=f(t+h/2,y+h/2*k2);k4=f(t+h,y+h*k3); y=y+h/6*(k1+2*k2+2*k3+k4); t+=h
    return y
th=0.7
# U(θ)=∫0^θ u dσ を、u の軌道から求積（RK4 の拡張系 [u,U]）
def rhs2(t,y): u=y[:n]; return np.concatenate([rhs(t,u),u])
y=rk4(rhs2,np.concatenate([u0,np.zeros(n)]),0.0,th,2000)
u_th,U_th=y[:n],y[n:]
rhsE1=np.matmul(P(M0+th*dM),M0*u0+np.matmul(T,U_th))
print("(E1) |u(θ) − 𝒫(θ)(M0u0 + T U(θ))| / |u| = %.2e"%(np.linalg.norm(u_th-rhsE1)/np.linalg.norm(u_th)))
# (E2)：Woodbury
th_ref,thx=0.3,0.9
Pref=P(M0+th_ref*dM); E=np.zeros((n,len(S))); E[S,range(len(S))]=1.0
K=np.matmul(E.T,np.matmul(Pref,E)); dMS=np.diag(dM[S])
lhs=P(M0+thx*dM); rhs_=Pref-np.matmul(Pref,np.matmul(E,np.linalg.solve(np.linalg.inv((thx-th_ref)*dMS)+K,np.matmul(E.T,Pref))))
print("(E2) |𝒫(θ) − [𝒫_ref − 𝒫_ref E((θ−θ_ref)ΔM_S)^{-1}+K)^{-1}Eᵀ𝒫_ref]| / |𝒫| = %.2e"%(np.linalg.norm(lhs-rhs_)/np.linalg.norm(lhs)))
# 既知の違反：K を落とす
bad=Pref-np.matmul(Pref,np.matmul(E,np.matmul((thx-th_ref)*dMS,np.matmul(E.T,Pref))))
print("     K を落とした形との差 / |𝒫| = %.2e（大きい事の確認）"%(np.linalg.norm(lhs-bad)/np.linalg.norm(lhs)))
# 小区間の数の式：質量が m0(1+aθ) の制御体積に、(1+δ) 倍則を当てた時の数
for a in (250.0,2500.0,2.5e5):
    for delta in (1.0,0.5,0.25):
        th_=0.0; cnt=0; m=1.0
        while th_<1.0-1e-15:
            m_now=1+a*th_; th_=min(1.0,(((1+delta)*m_now)-1)/a); cnt+=1
        print("a=%.0e δ=%.2f: 数え %d, 式 log(1+a)/log(1+δ) = %.2f"%(a,delta,cnt,math.log(1+a)/math.log(1+delta)))
