# C-1：D の仕様（段階 2：design/640_s2_numerical_model_spec.md の 2〜4 節）の記号・数値の確かめ。仕様の要素の式をそのまま実装し、(a) 自前の Galerkin（s116 と同じ定義：∫ρφ_k(−(U−v(x))u_h′)）と一致するか (b) 恒等式 (c) 一様な輪の κ(θ) と 1/180 (d) スペクトル半径の予測 1.5√r (e) σ̂ が上からの見積もりか
import numpy as np, itertools
U=1.0
def assemble(N,X1,W,rB,phase_shift=0.0):
    h=1.0/N
    nodes=[(i*h,0.0,'n') for i in range(N)]
    X2=X1+W
    pts=nodes+[(X1%1.0,U,'i1'),(X2%1.0,U,'i2')]
    pts.sort(key=lambda p:p[0])
    n=len(pts)
    # 要素：点 k と k+1（周期）。密度：X1 の点から X2 の点までが rB
    pos=[p[0] for p in pts]; vel=[p[1] for p in pts]; kind=[p[2] for p in pts]
    i1=kind.index('i1'); i2=kind.index('i2')
    def inband(k):  # 要素 k（点 k→k+1）が帯の中か
        # i1 から i2 まで（周期で）
        a=(k-i1)%n; b=(i2-i1)%n
        return a<b
    K=np.zeros((n,n));R=np.zeros((n,n));Kd=np.zeros((n,n))
    for k in range(n):
        a=k;b=(k+1)%n
        L=(pos[b]-pos[a])%1.0
        if k==n-1 and L==0: L=0
        rho=rB if inband(k) else 1.0
        ca=U-vel[a];cb=U-vel[b]
        Me=np.array([[1/3,1/6],[1/6,1/3]])
        K[np.ix_([a,b],[a,b])]+=rho*L*Me
        Re=np.zeros((2,2))
        Re[0,0]=ca/3+cb/6;Re[0,1]=-(ca/3+cb/6)
        Re[1,0]=ca/6+cb/3;Re[1,1]=-(ca/6+cb/3)
        R[np.ix_([a,b],[a,b])]+=rho*Re
        Kd[np.ix_([a,b],[a,b])]+=rho*(vel[b]-vel[a])*Me
    return K,R,Kd,pos,kind
for (N,X1,W,rB) in ((32,0.25+0.13/32,0.35,1.0),(64,0.25+0.37/64,0.35+0.0123,10.0),(64,0.25+0.71/64,0.351,1000.0)):
    K,R,Kd,pos,kind=assemble(N,X1,W,rB)
    one=np.ones(K.shape[0])
    print("N=%d r=%g：|1ᵀ(K̇+R)|=%.1e |R+Rᵀ+K̇|=%.1e |R1|=%.1e"%(N,rB,np.abs(one@(Kd+R)).max(),np.abs(R+R.T+Kd).max(),np.abs(R@one).max()))
# (c) 一様な輪の κ(θ)
N=64;K,R,Kd,pos,kind=assemble(N,10.0,0.0,1.0)  # 界面なし相当（点は有るが長さ 0 の帯・密度 1：rB=1）
K1,R1,_,_,_=assemble(N,0.3,0.3,1.0)
# 純粋な一様な輪（界面の点を除く）
n=N;h=1.0/n
Ku=np.zeros((n,n));Ru=np.zeros((n,n))
for k in range(n):
    a=k;b=(k+1)%n
    Ku[np.ix_([a,b],[a,b])]+=h*np.array([[1/3,1/6],[1/6,1/3]])
    c=U
    Ru[np.ix_([a,b],[a,b])]+=np.array([[c/3+c/6,-(c/3+c/6)],[c/6+c/3,-(c/6+c/3)]])
ev=np.linalg.eigvals(np.linalg.solve(Ku,Ru)); print("一様な輪：max|λ| h/U =",np.abs(ev).max()*h,"（予測 √3 =",3**.5,"）")
th=np.pi/4; print("κ(θ)=3 sinθ/(2+cosθ) と θ−θ⁵/180：",3*np.sin(th)/(2+np.cos(th)),th-th**5/180,"（差 ∼θ⁷ の大きさ）")
# 4 次の確認：θ 小で (κ−θ)/θ⁵ → −1/180
for t in (0.2,0.1,0.05):
    print("θ=%g (κ−θ)/θ⁵ = %.5f（−1/180=%.5f）"%(t,(3*np.sin(t)/(2+np.cos(t))-t)/t**5,-1/180))
# (d)(e) 界面つきのスペクトル半径と σ̂（切られた幅 θ を走査：帯の端 X1 を最も近い節点からの距離 θh に）
def scan(rB,N=64):
    out=[]
    h=1.0/N
    for th in (1e-4,1e-3,3e-3,1e-2,0.03,0.1,0.3,0.5,0.9):
        X1=0.25+th*h; W=0.35
        K,R,Kd,pos,kind=assemble(N,X1,W,rB)
        lam=np.abs(np.linalg.eigvals(np.linalg.solve(K,R))).max()*h
        lam2=np.abs(np.linalg.eigvals((Kd+R)@np.linalg.inv(K))).max()*h
        Kl=np.diag(K.sum(1)); A=Kd+R
        sig=3*(np.abs(A).sum(1)/np.diag(Kl)).max()*h
        out.append((th,lam,lam2,sig))
    return out
for rB in (1.0,10.0,1000.0):
    print("r=%g 予測 1.5√r=%.2f"%(rB,1.5*rB**.5)); 
    for th,l,l2,s in scan(rB): print("  θ=%.0e ρ(K⁻¹R)h=%.3f ρ((K̇+R)K⁻¹)h=%.3f σ̂h=%.3f σ̂≥ρ? %s"%(th,l,l2,s,s>=max(l,l2)-1e-9))
