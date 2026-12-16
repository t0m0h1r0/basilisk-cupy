# R2 (c)(e)：挿入した点（界面の点）の近くの CCD の行（3 点・(u,z¹,z²)・多項式 ≤5 次に厳密）の族と、A(θ) の特異性（θ→0）
import numpy as np
rng=np.random.default_rng(1)
def row_family(xm,x0,xp,which,h=1.0):
    """点 x0 の行：Σ_p a_p u + b_p h u′ + c_p h² u″ が、1,x,…,x⁵ に厳密。which=1：z¹_0 の係数=1・2：z²_0 の係数=1。
    返す：(特解 c0, 零空間 N)（係数の並び：[a−,a0,a+, b−,b0,b+, c−,c0,c+]）"""
    xs=np.array([xm,x0,xp])
    Mx=[]
    for k in range(6):
        row=[]
        for p in range(3): row.append((xs[p]-x0)**k)                      # u
        for p in range(3): row.append(h*(k*(xs[p]-x0)**(k-1) if k>=1 else 0.0))   # h u′
        for p in range(3): row.append(h*h*(k*(k-1)*(xs[p]-x0)**(k-2) if k>=2 else 0.0))   # h² u″
        Mx.append(row)
    Mx=np.array(Mx)
    # 正規化：z¹_0（列 4）または z²_0（列 7）の係数＝1
    norm=np.zeros(9); norm[4 if which==1 else 7]=1
    Aeq=np.vstack([Mx,norm]); beq=np.zeros(7); beq[-1]=1
    c0=np.linalg.lstsq(Aeq,beq,rcond=None)[0]       # 最小ノルムの特解（族の 1 つの元）
    # 零空間
    u_,s_,vt=np.linalg.svd(Aeq); null=vt[np.sum(s_>1e-12):].T
    return c0,null
def build_A(N,theta,pick):
    """周期の輪：一様 N 点（h=1/N）＋ 1 点を位置 θh に挿入。z=(z¹,z²) の係数行列 A（2M×2M）と、u の係数 B（2M×M）。"""
    h=1.0/N
    xs=list(np.arange(N)*h); k=N//4; xs.insert(k+1,k*h+theta*h); xs=np.array(xs); M=len(xs)
    A=np.zeros((2*M,2*M)); B=np.zeros((2*M,M))
    for j in range(M):
        xm,x0,xp=xs[(j-1)%M],xs[j],xs[(j+1)%M]
        # 周期の引き戻し
        if j==0: xm-=1.0
        if j==M-1: xp+=1.0
        for which in (1,2):
            c0,null=row_family(xm,x0,xp,which,h)
            c=c0+np.dot(null,pick(null.shape[1],j,which))
            r=2*j+(which-1)
            for p,jj in enumerate(((j-1)%M,j,(j+1)%M)):
                B[r,jj]+= c[p]; A[r,2*jj]+=c[3+p]; A[r,2*jj+1]+=c[6+p]
    return A,B,xs
def pick_min(n,j,w): return np.zeros(n)
def pick_rand(sig):
    def f(n,j,w): return sig*rng.standard_normal(n)
    return f
print("最小ノルムの族の元：θ→0 での σ_min(A)（N=16）：")
for th in (0.5,0.1,1e-2,1e-3,1e-4,1e-6):
    A,B,xs=build_A(16,th,pick_min); s=np.linalg.svd(A,compute_uv=False)
    print("  θ=%g：σ_min=%.3e σ_max=%.3e cond=%.2e"%(th,s[-1],s[0],s[0]/s[-1]))
print("族の無作為の元（零空間の係数 ~N(0,1)）での θ=1e-4 の cond の最小・中央値（200 通り）：")
cs=[]
for t in range(200):
    A,B,xs=build_A(16,1e-4,pick_rand(1.0)); s=np.linalg.svd(A,compute_uv=False); cs.append(s[0]/s[-1])
print("  最小=%.2e 中央値=%.2e"%(min(cs),np.median(cs)))

print("族の中の最良（無作為 600 通りの cond の最小）の θ 依存（N=16）：")
for th in (1e-1,1e-2,1e-3,1e-4):
    best=1e99
    for t in range(600):
        sig=10**rng.uniform(-1,1.5)
        A,B,xs=build_A(16,th,pick_rand(sig)); s=np.linalg.svd(A,compute_uv=False); best=min(best,s[0]/s[-1])
    print("  θ=%g：最良 cond≈%.2e（θ·cond=%.2e・θ²·cond=%.2e）"%(th,best,th*best,th*th*best))

print("(f) 無次元化：z¹=h_loc u′・z²=h_loc² u″（h_loc＝点の両隣の間隔の最小）への列の尺度替え（最小ノルムの族の元）：")
def build_scaled(N,theta,pick):
    A,B,xs=build_A(N,theta,pick); M=len(xs); h=1.0/N
    d=np.ones(2*M)
    for j in range(M):
        hl=min((xs[j]-xs[j-1])%1.0 or 1.0,(xs[(j+1)%M]-xs[j])%1.0 or 1.0)
        f=h/hl
        d[2*j]=f; d[2*j+1]=f*f      # z¹_大域 = (h/h_loc) z¹_局所：A の列に h/h_loc を掛ける
    return np.dot(A,np.diag(d)),d
for th in (1e-1,1e-2,1e-3,1e-4):
    A,B,xs=build_A(16,th,pick_min); A2,d=build_scaled(16,th,pick_min)
    s=np.linalg.svd(A,compute_uv=False); s2=np.linalg.svd(A2,compute_uv=False)
    print("  θ=%g：大域の h の尺度 cond=%.2e／局所の尺度 cond=%.2e（σ_min %.2e → %.2e）"%(th,s[0]/s[-1],s2[0]/s2[-1],s[-1],s2[-1]))

print("(c)(d) Z(θ)=A⁻¹B の大きさと、通過の前後の飛び（最小ノルムの族・N=16・枠＝位置の順）：")
def Zmat(N,theta,kcell):
    # 挿入点を k セルの θ の所に（kcell で位置を替える）
    h=1.0/N
    xs=list(np.arange(N)*h); k=kcell; xs.insert(k+1,k*h+theta*h); xs=np.array(xs); M=len(xs)
    A=np.zeros((2*M,2*M)); B=np.zeros((2*M,M))
    for j in range(M):
        xm,x0,xp=xs[(j-1)%M],xs[j],xs[(j+1)%M]
        if j==0: xm-=1.0
        if j==M-1: xp+=1.0
        for which in (1,2):
            c0,null=row_family(xm,x0,xp,which,h); c=c0
            r=2*j+(which-1)
            for p,jj in enumerate(((j-1)%M,j,(j+1)%M)):
                B[r,jj]+=c[p]; A[r,2*jj]+=c[3+p]; A[r,2*jj+1]+=c[6+p]
    return -np.linalg.solve(A,B)       # 行は Σ(c_u u + c_z z)=0 なので z=−A⁻¹B u
N=16; k=N//4
for eps in (1e-1,1e-2,1e-3,1e-4):
    # 前：挿入点が k セルの 1−ε（節点 k+1 の直前）・後：挿入点が k+1 セルの ε（節点 k+1 の直後）：枠（位置の順）で比べる
    Zb=Zmat(N,1-eps,k); Za=Zmat(N,eps,k+1)
    norm=lambda Z:np.abs(Z).max()
    # 枠の対応：位置の順の番号は同じ（k+1 番目が 挿入点→節点、k+2 番目が 節点→挿入点）
    d=Zb-Za
    print("  ε=%g：‖Z_前‖=%.3e ‖Z_後‖=%.3e ‖Z_前−Z_後（枠ごと）‖=%.3e"%(eps,norm(Zb),norm(Za),norm(d)))

print("(d') 滑らかな場 u=sin2πx・cos4πx+0.3 に当てた時の、通過の前後の z の飛び（枠ごと・z¹=h u′ の大きさに対する相対）：")
def pts_of(N,theta,kcell):
    h=1.0/N; xs=list(np.arange(N)*h); xs.insert(kcell+1,kcell*h+theta*h); return np.array(xs)
for N in (16,32,64):
    k=N//4
    for eps in (1e-2,1e-3):
        xb=pts_of(N,1-eps,k); xa=pts_of(N,eps,k+1)
        f=lambda x:np.sin(2*np.pi*x)+0.5*np.cos(4*np.pi*x+0.3)
        df=lambda x:2*np.pi*np.cos(2*np.pi*x)-2*np.pi*np.sin(4*np.pi*x+0.3)
        zb=np.dot(Zmat(N,1-eps,k),f(xb)); za=np.dot(Zmat(N,eps,k+1),f(xa))
        h=1.0/N
        ex_b=np.empty(2*len(xb)); ex_b[0::2]=h*df(xb)
        ex_a=np.empty(2*len(xa)); ex_a[0::2]=h*df(xa)
        e1=np.abs(zb[0::2]-ex_b[0::2]).max(); e2=np.abs(za[0::2]-ex_a[0::2]).max()
        print("  N=%d ε=%g：z¹ の誤差（前）%.2e・（後）%.2e｜z¹ の枠ごとの飛びの最大 %.2e（h·u′ の最大 %.2e）"%(N,eps,e1,e2,np.abs(zb[0::2]-za[0::2]).max(),h*np.abs(df(xb)).max()))

print("(e') 点の値の発展 u̇=−(U/h)z¹（z¹=Z_1 u）の固有値：θ→0 での ρ·h/U と最大の実部（最小ノルムの族・N=16）：")
for th in (0.5,0.1,1e-2,1e-3,1e-4):
    Z=Zmat(16,th,16//4); D=Z[0::2]           # z¹ = D u
    ev=np.linalg.eigvals(-D)
    print("  θ=%g：ρ(D)=%.3e（1/θ との比 %.2f）・max Re λ=%+.3e（|λ|max に対する %.1e）"%(th,np.abs(ev).max(),np.abs(ev).max()*th,ev.real.max(),ev.real.max()/np.abs(ev).max()))
