# 導出の数値の確かめ：T1 の「挿入点とその両隣を P4 に厳密にする」挿入の形の CCD（u̇=−(U−v)z¹/h：配置の形）で、1 回の通過の注入 b（T4 と同じ定義：初期の誤差 0 の滑らかな場が、界面の点が 1 つの節点を越える間に受ける誤差）の次数
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    import s157_t1_lower_order as T
U=1.0
f=lambda x:np.sin(2*np.pi*x)+0.5*np.cos(4*np.pi*x+0.3)
def Zof(xs,ins,h,q):
    M=len(xs); A=np.zeros((2*M,2*M)); B=np.zeros((2*M,M)); near={ins,(ins-1)%M,(ins+1)%M}
    for j in range(M):
        jm,jp=(j-1)%M,(j+1)%M
        if j in near:
            xm,x0,xp=xs[jm],xs[j],xs[jp]
            if j==0: xm-=1.0
            if j==M-1: xp+=1.0
            for which in (1,2):
                c=T.row_family_q(xm,x0,xp,which,h,q); r=2*j+(which-1)
                for p,jj in enumerate((jm,j,jp)):
                    B[r,jj]+=c[p]; A[r,2*jj]+=c[3+p]; A[r,2*jj+1]+=c[6+p]
        else:
            r1=2*j; r2=2*j+1
            A[r1,2*j]+=1; A[r1,2*jm]+=7/16; A[r1,2*jp]+=7/16; A[r1,2*jm+1]+=1/16; A[r1,2*jp+1]-=1/16; B[r1,jp]-=15/16; B[r1,jm]+=15/16
            A[r2,2*j+1]+=1; A[r2,2*jm+1]+=-1/8; A[r2,2*jp+1]+=-1/8; A[r2,2*jm]+=-9/8; A[r2,2*jp]-=-9/8; B[r2,jm]-=3; B[r2,jp]-=3; B[r2,j]+=6
    return -np.linalg.solve(A,B)
DTF=1.0
def one_crossing(N,q,theta0=0.5):
    h=1.0/N; k=N//4
    # 点：節点 0..N−1 と挿入点（位置 X(t)=k h+θ0 h+U t）
    X0=k*h+theta0*h; tc=(h*(k+1)-X0)/U         # 次の節点 x_{k+1} に着く時刻
    T_end=tc+ (1-theta0)*h                       # 通過の後、θ0 の位置まで（対称）
    def geometry(t):
        X=X0+U*t
        pts=[(j*h,0.0,('n',j)) for j in range(N)]+[(X,U,('i',0))]
        pts.sort(key=lambda p:p[0]); xs=np.array([p[0] for p in pts]); v=np.array([p[1] for p in pts]); ids=[p[2] for p in pts]
        ins=[i for i,p in enumerate(ids) if p[0]=='i'][0]
        return xs,v,ids,ins
    # 状態：位置の順の枠（通過で枠の値は変えない＝名前の付け替え）
    xs,v,ids,ins=geometry(0.0); u=f(xs)
    t=0.0; dt=DTF*min(0.05*h,0.1*min(theta0,1-theta0)*h/U)
    side=[-1]
    def rhs(tt,uu):
        if abs(tt-tc)<1e-12: tt=tc+side[0]*1e-7*h/U      # 通過の時刻ちょうどでは 2 点が重なる：前の段は直前・後の段は直後で評価
        xs_,v_,ids_,ins_=geometry(tt)
        # 枠の順と位置の順が一致する区間でだけ有効：通過の時刻 tc の前後で、枠の位置の対応を保つ
        Z=Zof(xs_,ins_,h,q); return -(U-v_)*np.dot(Z[0::2],uu)/h
    # 通過の前（t<tc）と後（t>tc）を分け、通過の時刻に枠はそのまま（位置の順が入れ替わる点だけ名前が替わる）
    while t<tc-1e-15:
        d=min(dt,tc-t); k1=rhs(t,u);k2=rhs(t+d/2,u+d/2*k1);k3=rhs(t+d/2,u+d/2*k2);k4=rhs(t+d,u+d*k3); u=u+d/6*(k1+2*k2+2*k3+k4); t+=d
    # 通過：位置の順で挿入点の枠と次の節点の枠が入れ替わる：値は枠のまま（u は変えない）
    side[0]=+1
    while t<T_end-1e-15:
        d=min(dt,T_end-t); k1=rhs(t,u);k2=rhs(t+d/2,u+d/2*k1);k3=rhs(t+d/2,u+d/2*k2);k4=rhs(t+d,u+d*k3); u=u+d/6*(k1+2*k2+2*k3+k4); t+=d
    xs,v,ids,ins=geometry(T_end)
    # 厳密解：u(x−Ut) を、各点（節点は固定・挿入点は動く）で。節点の値：f(x_j−U t)・挿入点：f(X0)（動く点は同じ値を運ぶ）
    ex=np.array([f(x-U*T_end) if ids[i][0]=='n' else f(X0) for i,x in enumerate(xs)])
    return np.abs(u-ex).max()
print("1 通過の注入 b（初期の誤差 0・点の値の最大誤差）：θ₀=0.5 から次の節点を越えて 0.5 まで（N=16・32・64）")
for q in (4,5):
    errs=[one_crossing(N,q) for N in (16,32,64)]
    print("  q=%d：b=%s｜次数 %.2f・%.2f"%(q," ".join("%.2e"%e for e in errs),np.log2(errs[0]/errs[1]),np.log2(errs[1]/errs[2])),flush=True)

DTF=0.5
print("Δt を半分にした確認（q=4）：",[("%.2e"%one_crossing(N,4)) for N in (16,32)])
DTF=1.0
print("θ₀ の依存（q=4・N=32）：",[("θ₀=%g:%.2e"%(t0,one_crossing(32,4,t0))) for t0 in (0.2,0.5,0.8)])

print("q=4（局所）の配置の形 u̇=−(U/h)z¹ の固有値（N=16・静止の瞬間）：スペクトル半径と最大の実部")
N=16; h=1.0/N; k=N//4
for th in (0.5,1e-2,1e-4,1e-6):
    xs=np.array(sorted([j*h for j in range(N)]+[k*h+th*h])); ins=int(np.argmin(abs(xs-(k*h+th*h))))
    Z=Zof(xs,ins,h,4); ev=np.linalg.eigvals(-Z[0::2])
    print("  θ=%g：ρ(D)=%.3f・max Re λ=%+.2e"%(th,np.abs(ev).max(),ev.real.max()))
