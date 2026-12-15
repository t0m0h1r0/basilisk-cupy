# 2b-1 の数値の確かめ（設計の文書の根拠。時間は進めない：行列の恒等式・条件数・多項式の再現だけ）
import numpy as np
from scipy.linalg import eig
U=1.0
Me=np.array([[4,2,-1],[2,16,2],[-1,2,4]])/30.0
def Re_(ca,cb):
    # R_e(c(ξ)=ca(1−ξ)+cb ξ) の 3×3：−∫φ_k c φ_j′ dξ（ρ=1）を数値積分で
    g,w=np.polynomial.legendre.leggauss(8); xi=(g+1)/2; w=w/2
    ph=np.array([(1-xi)*(1-2*xi),4*xi*(1-xi),xi*(2*xi-1)]); dph=np.array([-3+4*xi,4-8*xi,4*xi-1])
    c=ca*(1-xi)+cb*xi
    return -np.einsum('kq,q,jq,q->kj',ph,w*c,dph,np.ones_like(xi))
def assemble(pts,vel,rho,periodic=True):
    # pts：位置の順（周期）・各要素 e=(e,e+1)・自由度の並び：点 0,中 0,点 1,中 1,…（2M 個）
    M=len(pts); n=2*M
    K=np.zeros((n,n));R=np.zeros((n,n));Kd=np.zeros((n,n))
    for e in range(M):
        a,b=e,(e+1)%M
        Lh=(pts[b]-pts[a])%1.0
        idx=[2*a,2*e+1,2*b]
        ca,cb=U-vel[a],U-vel[b]
        K[np.ix_(idx,idx)]+=rho[e]*Lh*Me
        R[np.ix_(idx,idx)]+=rho[e]*Re_(ca,cb)
        Kd[np.ix_(idx,idx)]+=rho[e]*(vel[b]-vel[a])*Me
    return K,R,Kd
rng=np.random.default_rng(3)
# (4) 周期・界面 2 つ・動く点：K̇+R+Rᵀ の恒等式、(5) 定数
N=24; h=1.0/N
pts=np.sort(np.concatenate([np.arange(N)*h,[0.31*h+5*h,0.77*h+14*h]])); vel=np.array([U if (abs(p-(0.31*h+5*h))<1e-12 or abs(p-(0.77*h+14*h))<1e-12) else 0.0 for p in pts])
M=len(pts); rho=np.ones(M); i1=int(np.argmin(abs(pts-(0.31*h+5*h)))); i2=int(np.argmin(abs(pts-(0.77*h+14*h)))); rho[i1:i2]=10.0
K,R,Kd=assemble(pts,vel,rho)
print("(4) |R+Rᵀ+K̇| 最大 =%.1e"%np.abs(R+R.T+Kd).max())
one=np.ones(2*M); print("(5) |R·1|=%.1e  |1ᵀ(K̇+R)|=%.1e"%(np.abs(R@one).max(),np.abs(one@(Kd+R)).max()))
# (2) 条件数と作用素の大きさ：切られた要素の幅 L→0（密度比 1・10・1000）
print("(2)(8)(9) 切られた幅 θ（重い相の要素の長さ／h）を縮めた時の cond(K) と ρ(K⁻¹R)h/U：")
for rr in (1,10,1000):
    row=[]
    for th in (0.5,1e-1,1e-2,1e-3,1e-4):
        pts=np.sort(np.concatenate([np.arange(N)*h,[(5+1-th)*h,0.77*h+14*h]]))   # 重い相が X1 の右・節点の直前で th h
        vel=np.array([U if (abs(p-(5+1-th)*h)<1e-12 or abs(p-(0.77*h+14*h))<1e-12) else 0.0 for p in pts])
        M=len(pts); rho=np.ones(M); i1=int(np.argmin(abs(pts-(5+1-th)*h))); i2=int(np.argmin(abs(pts-(0.77*h+14*h)))); rho[i1:i2]=rr
        K,R,Kd=assemble(pts,vel,rho)
        lam=np.abs(np.linalg.eigvals(np.linalg.solve(K,R))).max()*h
        row.append("θ=%g:cond=%.1e ρh=%.1f"%(th,np.linalg.cond(K),lam))
    print("  r=%d："%rr," | ".join(row))
# P1 の同じ配置（比較）

# ---- 局所の消去：幅 L<δh の要素（節点と界面の点が両端）の中点の自由度を m=m*(w_a,w_b) に拘束（ガレルキンを部分空間の上で：試験＝試行）
def condense(K,R,Kd,pts,vel,tiny):
    M=len(pts); n=2*M
    # 縮約した自由度：全ての自由度から、拘束した中点を除く
    keep=[i for i in range(n) if not any(i==2*e+1 for e in tiny)]
    idx={d:k for k,d in enumerate(keep)}
    T=np.zeros((n,len(keep)))
    for d in keep: T[d,idx[d]]=1.0
    for e in tiny:
        a,b=e,(e+1)%M
        if vel[a]==0 and vel[b]==U: al,be=7/4,-3/4
        elif vel[a]==U and vel[b]==0: al,be=-3/4,7/4
        else: raise ValueError("両端が節点と界面の点でない")
        T[2*e+1,idx[2*a]]=al; T[2*e+1,idx[2*b]]=be
    return T.T@K@T, T.T@R@T, T.T@Kd@T, T
print("局所の消去（幅 θh の要素の中点を m* に拘束）の後：")
for rr in (1,10,1000):
    row=[]
    for th in (0.5,1e-1,1e-2,1e-3,1e-4,1e-6):
        X1=(5+1-th)*h
        pts=np.sort(np.concatenate([np.arange(N)*h,[X1,0.77*h+14*h]]))
        vel=np.array([U if (abs(p-X1)<1e-12 or abs(p-(0.77*h+14*h))<1e-12) else 0.0 for p in pts])
        M=len(pts); rho=np.ones(M); i1=int(np.argmin(abs(pts-X1))); i2=int(np.argmin(abs(pts-(0.77*h+14*h)))); rho[i1:i2]=rr
        K,R,Kd=assemble(pts,vel,rho)
        tiny=[i1] if th<=0.1 else []
        Kc,Rc,Kdc,T=condense(K,R,Kd,pts,vel,tiny)
        lam=np.abs(np.linalg.eigvals(np.linalg.solve(Kc,Rc))).max()*h
        e1=np.abs(Rc+Rc.T+Kdc).max()
        row.append("θ=%g:cond=%.1e ρh=%.1f 恒等式=%.0e"%(th,np.linalg.cond(Kc),lam,e1))
    print("  r=%d："%rr," | ".join(row))
