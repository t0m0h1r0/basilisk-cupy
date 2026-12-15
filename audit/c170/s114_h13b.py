"""H-13 段 B（#640 D の問いの固定 cb1b2a1・B 7729766636）：自前の解き方 1 回。方式の名：CCD（内部の 2 行・係数はライブラリ）の端の行（S-α2b と同じ (W2)・p=1：自由 9）と、再構築の 2 乗の積分の計量（𝔐₁：1 次・𝔐₃：3 次エルミート・𝔐₅：5 次エルミート／端は 4 次）。単相・静止・1 次元。
**D の解は見ていない**。やり方（D の「符号の条件」とは別の道）：有限の区間（節点 24・左の端は鏡）で、端の行の自由 9 個の関数として、部分積分の等式の残り max|H D + Dᵀ H − (e_右e_右ᵀ − e_左e_左ᵀ)|（H = 再構築の Gram を、CCD の連立を通して w=(τ_L,u_1..u_n,τ_R) の上に引き戻した物：助変数なし）を、乱数の出発点から最小 2 乗で最小化する。
道具の行：(i) 内部が単位・端の塊が自由（S-α2b：s87 の p=1・b=2）で残り ~1e-15（既知の答え）。(ii) 𝔐₁ の端の塊が θ[[1/3,1/6],[1/6,1/3]]（Gram の既知の成分）。"""
import numpy as np, sys
from scipy.optimize import least_squares
n=24
Rrows=None
def setup(th,p=1):
    xi=[-(th+1),-th]; pis=[]
    for k in range(p+1):
        v=[]
        for x in xi:
            v+=[x**k, (k*x**(k-1) if k>=1 else 0.0), (k*(k-1)*x**(k-2) if k>=2 else 0.0)]
        v+=[1.0 if k==0 else 0.0, 1.0 if k==1 else 0.0]; pis.append(v)
    P=np.array(pis); free=[0,1,2,3,6]; fixed={0:4,1:5,2:7}; maps=[]
    for k in range(3):
        c0=np.zeros(8); c0[fixed[k]]=1.0; Pf=P[:,free]; sol=np.linalg.lstsq(Pf,-np.dot(P,c0),rcond=None)[0]
        U,S,Vt=np.linalg.svd(Pf); rank=int((S>1e-12).sum()); base=c0.copy(); base[free]+=sol; maps.append((base,Vt[rank:].T))
    return maps
def rows_from(params,maps):
    q=0; rows=[]
    for base,N0 in maps:
        m=N0.shape[1]; c=base.copy(); c[[0,1,2,3,6]]+=np.dot(N0,params[q:q+m]); q+=m; rows.append(c)
    return rows
def system(rows):
    iz1=lambda i:i-1; iz2=lambda i:n+i-1; iTL,iTR=2*n,2*n+1; iu=lambda i:i; iT0L,iT0R=0,n+1
    A=np.zeros((2*n+2,2*n+2)); B=np.zeros((2*n+2,n+2)); r=0
    for i in range(2,n):
        A[r,iz1(i)]+=1; A[r,iz1(i-1)]+=7/16; A[r,iz1(i+1)]+=7/16; A[r,iz2(i+1)]+=-1/16; A[r,iz2(i-1)]+=1/16; B[r,iu(i+1)]+=15/16; B[r,iu(i-1)]+=-15/16; r+=1
        A[r,iz2(i)]+=1; A[r,iz2(i-1)]+=-1/8; A[r,iz2(i+1)]+=-1/8; A[r,iz1(i+1)]+=9/8; A[r,iz1(i-1)]+=-9/8; B[r,iu(i+1)]+=3; B[r,iu(i)]+=-6; B[r,iu(i-1)]+=3; r+=1
    for c in rows:
        A[r,iz1(n-1)]+=c[1]; A[r,iz2(n-1)]+=c[2]; A[r,iz1(n)]+=c[4]; A[r,iz2(n)]+=c[5]; A[r,iTR]+=c[7]; B[r,iu(n-1)]+=-c[0]; B[r,iu(n)]+=-c[3]; B[r,iT0R]+=-c[6]; r+=1
    for c in rows:
        A[r,iz1(2)]+=-c[1]; A[r,iz2(2)]+=c[2]; A[r,iz1(1)]+=-c[4]; A[r,iz2(1)]+=c[5]; A[r,iTL]+=-c[7]; B[r,iu(2)]+=-c[0]; B[r,iu(1)]+=-c[3]; B[r,iT0L]+=-c[6]; r+=1
    Z=np.linalg.solve(A,B); return Z
def gram(positions_orders,a,b):
    """データ：[(x, 微分の階)]：多項式（次数 = データ数−1）の係数を v から出す Vandermonde 形。G = ∫_a^b p² を v の 2 次形式として返す（t = x−a で数値の安定化）"""
    m=len(positions_orders); V=np.zeros((m,m))
    for i,(x,o) in enumerate(positions_orders):
        t=x-a
        for k in range(m):
            if k>=o:
                f=1.0
                for j in range(o): f*=(k-j)
                V[i,k]=f*t**(k-o)
    L=b-a; M=np.array([[L**(k+l+1)/(k+l+1) for l in range(m)] for k in range(m)])
    Vi=np.linalg.inv(V); return np.dot(Vi.T,np.dot(M,Vi))
def metric(Z,th,kind):
    """w=(τ_L,u_1..u_n,τ_R) の上の H：区間ごとの Gram を引き戻す"""
    nw=n+2; H=np.zeros((nw,nw))
    # データを w から作る行列（行：データ）。z¹_i=Z[i−1]・z²_i=Z[n+i−1]・τ¹_L=Z[2n]・τ¹_R=Z[2n+1]
    def u(i): e=np.zeros(nw); e[i]=1; return e
    def z1(i): return Z[i-1]
    def z2(i): return Z[n+i-1]
    for i in range(1,n):                      # 内部の区間 [i,i+1]
        if kind==1: dat=[u(i),u(i+1)]; po=[(i,0),(i+1,0)]
        elif kind==3: dat=[u(i),z1(i),u(i+1),z1(i+1)]; po=[(i,0),(i,1),(i+1,0),(i+1,1)]
        else: dat=[u(i),z1(i),z2(i),u(i+1),z1(i+1),z2(i+1)]; po=[(i,0),(i,1),(i,2),(i+1,0),(i+1,1),(i+1,2)]
        Bm=np.array(dat); G=gram(po,i,i+1); H+=np.dot(Bm.T,np.dot(G,Bm))
    # 右の端の区間 [n, n+θ]
    X=n+th
    if kind==1: dat=[u(n),u(n+1)]; po=[(n,0),(X,0)]
    elif kind==3: dat=[u(n),z1(n),u(n+1),Z[2*n+1]]; po=[(n,0),(n,1),(X,0),(X,1)]
    else: dat=[u(n),z1(n),z2(n),u(n+1),Z[2*n+1]]; po=[(n,0),(n,1),(n,2),(X,0),(X,1)]
    Bm=np.array(dat); H+=np.dot(Bm.T,np.dot(gram(po,n,X),Bm))
    # 左の端の区間 [1−θ, 1]
    Xl=1-th
    if kind==1: dat=[u(0),u(1)]; po=[(Xl,0),(1,0)]
    elif kind==3: dat=[u(0),Z[2*n],u(1),z1(1)]; po=[(Xl,0),(Xl,1),(1,0),(1,1)]
    else: dat=[u(0),Z[2*n],u(1),z1(1),z2(1)]; po=[(Xl,0),(Xl,1),(1,0),(1,1),(1,2)]
    Bm=np.array(dat); H+=np.dot(Bm.T,np.dot(gram(po,Xl,1),Bm))
    return H
def residual(params,maps,th,kind):
    rows=rows_from(params,maps)
    try: Z=system(rows)
    except np.linalg.LinAlgError: return np.full((n+2)**2,1e3)
    if not np.isfinite(Z).all() or np.abs(Z).max()>1e6: return np.full((n+2)**2,1e3)
    Dm=np.zeros((n+2,n+2)); Dm[0]=Z[2*n]; Dm[n+1]=Z[2*n+1]
    for i in range(1,n+1): Dm[i]=Z[i-1]
    H=metric(Z,th,kind); T=np.zeros((n+2,n+2)); T[n+1,n+1]=1; T[0,0]=-1
    return (np.dot(H,Dm)+np.dot(Dm.T,H)-T).ravel()
def search(th,kind,starts=60,seed=0):
    maps=setup(th); nfree=sum(m[1].shape[1] for m in maps); rng=np.random.default_rng(seed); res=[]
    for s in range(starts):
        x0=rng.normal(0,1.0,nfree)
        sol=least_squares(residual,x0,args=(maps,th,kind),xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=200)
        res.append(np.abs(sol.fun).max())
    res=np.sort(res); return nfree,res
if __name__=='__main__' and sys.argv[1]!='tool':
    kind=int(sys.argv[1]); th=float(sys.argv[2]); st=int(sys.argv[3]) if len(sys.argv)>3 else 60
    nf,res=search(th,kind,st)
    print("M%d θ=%.2f：自由 %d｜残りの最大の最小 %.2e（上位 5：%s）｜1e-8 以下の出発点 %d/%d"%(kind,th,nf,res[0],' '.join('%.1e'%r for r in res[:5]),int((res<1e-8).sum()),len(res)),flush=True)

# 道具の行 (i)：kind=0（内部が単位・端の 2×2 の塊 H_B が自由：S-α2b）で、既知の答え（在る：残り ~1e-14）が見つかる事
def residual0(params,maps,th):
    rows=rows_from(params[:9],maps); a,b,d=params[9:12]
    try: Z=system(rows)
    except np.linalg.LinAlgError: return np.full((n+2)**2,1e3)
    if not np.isfinite(Z).all() or np.abs(Z).max()>1e6: return np.full((n+2)**2,1e3)
    Dm=np.zeros((n+2,n+2)); Dm[0]=Z[2*n]; Dm[n+1]=Z[2*n+1]
    for i in range(1,n+1): Dm[i]=Z[i-1]
    H=np.eye(n+2); Hb=np.array([[a,b],[b,d]]); H[np.ix_([n,n+1],[n,n+1])]=Hb; H[np.ix_([0,1],[0,1])]=Hb[::-1,::-1]
    T=np.zeros((n+2,n+2)); T[n+1,n+1]=1; T[0,0]=-1
    return (np.dot(H,Dm)+np.dot(Dm.T,H)-T).ravel()
def search0(th,starts=60,seed=0):
    maps=setup(th); rng=np.random.default_rng(seed); res=[]
    for s in range(starts):
        x0=np.concatenate([rng.normal(0,1.0,9),np.array([1.0,0.0,0.2])+0.3*rng.normal(size=3)])
        sol=least_squares(residual0,x0,args=(maps,th),xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=300); res.append(np.abs(sol.fun).max())
    return np.sort(res)
if __name__=='__main__' and len(sys.argv)>1 and sys.argv[1]=='tool':
    r=search0(float(sys.argv[2]),int(sys.argv[3])); print("道具の行 (i)（内部が単位・端の塊が自由：S-α2b）θ=%.2f：残りの最小 %.2e｜1e-8 以下 %d/%d"%(float(sys.argv[2]),r[0],int((r<1e-8).sum()),len(r)))
