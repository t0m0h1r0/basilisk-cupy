# D の形 Pπ（#518 の 94.1 節 (c-1)(c-2) と 176.3 節の文だけから：D の台本は開いていない）を C の模型（s14：N=32・波数 4・平らな帯）に実装。
# 1 ステップ [bps] の小区間 j：v_j=(1-W_j)c+W_j u_j - X_j π_j、π_j=Dᵀλ_j（ガラーキンで λ を消す）、D v_j=0、
#   m_{j+1}u*=m_j u_j+Fin_j c-Fout_j v_j、u_{j+1}=射影(m_{j+1} の内積で ker D へ)。c=上流の渡す値の時間平均（重み wt='flux' か 'width'）。
import numpy as np, math
import s14_own_band_model as M, s16_graded as G
N=M.N; Z=M.Z; nz=Z.shape[1]; n4=4*N
def Lq(m0,m1):
    r=m1/m0; d=r-1.0; out=np.ones_like(r); big=np.abs(d)>1e-9
    out[big]=np.log(r[big])/d[big]; return out
def fluxes(rho,ta,tb):
    ma,mb=[(M.cellmass(rho,t,'u'),M.cellmass(rho,t,'v')) for t in (ta,tb)]
    Fu=M.flux(ma[0],mb[0],tb-ta); Fv=M.flux(ma[1],mb[1],tb-ta)
    return np.concatenate([Fu,Fu,Fv,Fv])      # F[i]：CV i から i+1 へ出る量。入る量は上流 i-1 の F
def up(x):   # 上流の値 x_{i-1}（ブロックごとの環）
    return np.concatenate([np.roll(x[b*N:(b+1)*N],1) for b in range(4)])
def upmat():
    S=np.zeros((n4,n4))
    for b in range(4):
        for i in range(N): S[b*N+i,b*N+(i-1)%N]=1.0
    return S
SH=upmat()
def pi_step(u0,rho,bps,wt='flux'):
    q=len(bps)-1
    ms=[G.mass4(rho,t) for t in bps]; Fo=[fluxes(rho,bps[j],bps[j+1]) for j in range(q)]
    Fi=[np.matmul(SH,f) for f in Fo]                      # 入る量＝上流の出る量
    W=[];X=[]
    for j in range(q):
        L=Lq(ms[j],ms[j+1]); beta=Fo[j]/ms[j]
        Ij=np.where(beta>1e-14,(1-np.exp(-beta*L))/np.where(beta>1e-14,beta,1),L)
        Wj=Ij; Xj=(1-Wj)/Fi[j]; W.append(Wj); X.append(Xj)
    # 小区間の重み T_j：c = Σ_j T_j v_j（T_j は 行列：c_i = Σ_j w_ij v_{j,i-1}）
    if wt=='flux': wts=[Fi[j] for j in range(q)]
    else: wts=[np.full(n4,bps[j+1]-bps[j]) for j in range(q)]
    tot=sum(wts); T=[np.matmul(np.diag(wts[j]/tot),SH) for j in range(q)]
    I=np.eye(n4)
    # u_j = A_j u0 + Σ_k B_{j,k} v_k（v_k=Z y_k の前の、全ベクトル v_k に対する係数）
    A=[I]; B=[[np.zeros((n4,n4)) for _ in range(q)]]
    Pj=[]
    for j in range(q):
        m2=ms[j+1]; Pj.append(np.matmul(Z,np.linalg.solve(np.matmul(Z.T*m2[None,:],Z),Z.T*m2[None,:])))
    for j in range(q):
        # u_{j+1}=P_{j+1} diag(1/m_{j+1}) (diag(m_j)u_j + diag(Fi_j)c - diag(Fo_j)v_j)
        pre=Pj[j]/ms[j+1][None,:]
        Aj=np.matmul(pre*ms[j][None,:],A[j])
        Bj=[np.matmul(pre*ms[j][None,:],B[j][k]) for k in range(q)]
        for k in range(q): Bj[k]=Bj[k]+np.matmul(pre*Fi[j][None,:],T[k])
        Bj[j]=Bj[j]-pre*Fo[j][None,:]
        A.append(Aj); B.append(Bj)
    # 方程式：Zᵀ X_j^{-1} (Z y_j - (1-W_j) c - W_j u_j)=0
    nu=q*nz; Mx=np.zeros((nu,nu)); rhs=np.zeros(nu)
    for j in range(q):
        Zx=Z.T/X[j][None,:]
        row=slice(j*nz,(j+1)*nz)
        # 係数：y_k の列へ
        for k in range(q):
            blk=-np.matmul(Zx*(1-W[j])[None,:],np.matmul(T[k],Z)) - np.matmul(Zx*W[j][None,:],np.matmul(B[j][k],Z))
            if k==j: blk=blk+np.matmul(Zx,Z)
            Mx[row,k*nz:(k+1)*nz]=blk
        rhs[row]=np.matmul(Zx*W[j][None,:],np.matmul(A[j],u0))
    y=np.linalg.solve(Mx,rhs)
    vs=[np.matmul(Z,y[k*nz:(k+1)*nz]) for k in range(q)]
    return np.matmul(A[q],u0)+sum(np.matmul(B[q][k],vs[k]) for k in range(q))
def run_pi(rho,ic,C,mk,a=0.0,wt='flux'):
    g,m0=G.init_g(ic,rho); u=g/np.sqrt(m0);   # 速度の場 x0（発散 0）を固定（D の 3 節 1(a) の指摘：g=√m(a)·x0）
    assert np.abs(np.matmul(M.DD,u)).max()<1e-9, '始めの速度が発散 0 でない'   # 再発の止め（#482 7672360926）
    K=int(round(1/C)); n=0
    for k in range(K):
        bps=mk(a+k*C,a+(k+1)*C); u=pi_step(u,rho,bps,wt); n+=len(bps)-1
    return u*np.sqrt(G.mass4(rho,a+1.0)), n/K

def init_a(ic,rho,a):
    """帯の位置 a の始めの g：速度の場 x0（発散 0）を固定して g=√m(a)·x0。"""
    g,m0=G.init_g(ic,rho); x0=g/np.sqrt(m0); assert np.abs(np.matmul(M.DD,x0)).max()<1e-9
    return np.sqrt(G.mass4(rho,a))*x0
