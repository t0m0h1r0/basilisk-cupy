# T3：適合の条件 VᵀF+FᵀV+VᵀṀV=0 を、CCD の輸送 C=C₀+C₁A⁻¹B（u の試験関数だけ）と、物理の質量 M=R*ρR（エルミート 5 次の再構築 R：(u,u′,u″)）の組で、周期・単相から。静止の場合（Ṁ=0）：C+Cᵀ=0 と M=Mᵀ。
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s152_nonuniform_rows import row_family, Zmat
from numpy.polynomial.legendre import leggauss
def hermite5(L):
    # [0,L] の 5 次のエルミート基底（データ：u(0),u′(0),u″(0),u(L),u′(L),u″(L)）：係数行列 Cf（6×6）：φ_i(x)=Σ_k Cf[i,k] x^k
    V=np.zeros((6,6))
    for k in range(6):
        V[0,k]=0.0**k if k==0 else 0.0
        V[1,k]=k*0.0**(k-1) if k>=1 and k-1==0 else 0.0
        V[2,k]=k*(k-1)*0.0**(k-2) if k>=2 and k-2==0 else 0.0
        V[3,k]=L**k
        V[4,k]=k*L**(k-1) if k>=1 else 0.0
        V[5,k]=k*(k-1)*L**(k-2) if k>=2 else 0.0
    return np.linalg.inv(V)      # 列 i が φ_i の係数
def element_mats(L,rho=1.0):
    Cf=hermite5(L); g,w=leggauss(8); x=(g+1)/2*L; w=w*L/2
    P=np.array([x**k for k in range(6)]).T            # q×6
    dP=np.array([k*x**(k-1) if k>=1 else 0*x for k in range(6)]).T
    Phi=np.dot(P,Cf); dPhi=np.dot(dP,Cf)                                  # q×6
    G=rho*np.einsum('q,qi,qj->ij',w,Phi,Phi); G1=rho*np.einsum('q,qi,qj->ij',w,Phi,dPhi)
    return G,G1
def assemble(xs,Z,uperiod=1.0):
    M=len(xs); G=np.zeros((3*M,3*M)); G1=np.zeros((3*M,3*M))
    for j in range(M):
        jj=(j+1)%M; L=(xs[jj]-xs[j])%1.0
        g,g1=element_mats(L); idx=[3*j,3*j+1,3*j+2,3*jj,3*jj+1,3*jj+2]
        G[np.ix_(idx,idx)]+=g; G1[np.ix_(idx,idx)]+=g1
    return G,G1
def run(N,theta):
    h=1.0/N
    if theta is None:
        xs=np.arange(N)*h; M=N
        # 一様：ライブラリの CCD の Z（周期）を、同じ組み立てから
        Zfull=Zmat(N,1.0,0)  # θ=1 は一様な格子ではなく、挿入点が節点に重なる：使わない
    return None
def uniform_Z(N):
    # ライブラリの周期の CCD（係数）：z=Z u（z¹=h u′, z²=h² u″）
    h=1.0/N; M=np.zeros((2*N,2*N)); R=np.zeros((2*N,N))
    for k in range(N):
        km,kp=(k-1)%N,(k+1)%N; i,j=2*k,2*k+1
        M[i,i]=1; M[i,2*km]+=7/16; M[i,2*kp]+=7/16; M[i,2*km+1]+=1/16; M[i,2*kp+1]-=1/16; R[i,kp]+=15/16; R[i,km]-=15/16
        M[j,j]=1; M[j,2*km+1]+=-1/8; M[j,2*kp+1]+=-1/8; M[j,2*km]+=-9/8; M[j,2*kp]-=-9/8; R[j,km]+=3; R[j,kp]+=3; R[j,k]-=6
    T=np.linalg.solve(M,R); return T[0::2],T[1::2]      # z¹ = T1 u, z² = T2 u
def report(xs,Z1,Z2,h,label):
    M=len(xs)
    Psi=np.zeros((3*M,M))
    Psi[0::3]=np.eye(M)
    Psi[1::3]=Z1/h; Psi[2::3]=Z2/h**2
    G,G1=assemble(xs,None)
    MG=np.dot(Psi.T,np.dot(G,Psi)); CG=np.dot(Psi.T,np.dot(G1,Psi))                       # ガレルキン（試験＝基底）
    Mu=np.dot(G,Psi)[0::3]; Cu=np.dot(G1,Psi)[0::3]                    # u の試験関数だけ：C=C₀+C₁A⁻¹B
    nrm=lambda A:np.abs(A).max()
    print("%s：ガレルキン ‖C+Cᵀ‖=%.1e ‖M−Mᵀ‖=%.1e ｜ u の試験だけ ‖C_u+C_uᵀ‖=%.1e（‖C_u‖=%.1e）‖M_u−M_uᵀ‖=%.1e（‖M_u‖=%.1e）"%(label,nrm(CG+CG.T),nrm(MG-MG.T),nrm(Cu+Cu.T),nrm(Cu),nrm(Mu-Mu.T),nrm(Mu)))
# 1) 一様な周期
for N in (16,32):
    h=1.0/N; xs=np.arange(N)*h; Z1,Z2=uniform_Z(N); report(xs,Z1,Z2,h,"一様 N=%d"%N)
# 2) 非等間隔：1 点を挿入（s152 の最小ノルムの行）：静止（Ṁ=0）
for th in (0.5,0.1,0.01):
    N=16; h=1.0/N; xs=list(np.arange(N)*h); xs.insert(N//4+1,(N//4)*h+th*h); xs=np.array(xs)
    Z=Zmat(N,th,N//4)      # z=(z¹,z²) の交互（2M×M）
    report(xs,Z[0::2],Z[1::2],h,"挿入 θ=%g N=%d"%(th,N))
