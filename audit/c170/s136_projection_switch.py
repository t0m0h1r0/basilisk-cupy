# B 7745603026 (ii)：切り替えの写像 T を、質量の内積での直交の射影（拘束 m=m*(w_a,w_b) の部分空間へ・自由な助変数なし）に取った時の、質量・運動量・エネルギー・精度（時間は進めない：滑らかな場の自由度に当てるだけ）
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, U
def u0(x): return np.sin(2*np.pi*x)+0.5*np.cos(4*np.pi*x+0.3)
def trial(N,rr,delta,f=0.37):
    h=1.0/N; jc=N//4; X1=(jc-1+f)*h   # 先の要素 [X1, 節点 jc] の長さを δh にしてから射影
    X1=jc*h-delta*h; X2=0.5+0.3*h
    pts=np.sort(np.concatenate([np.arange(N)*h,[X1,X2]]))
    vel=np.array([U if (abs(p-X1)<1e-13 or abs(p-X2)<1e-13) else 0.0 for p in pts]); M=len(pts)
    rho=np.ones(M); i1=int(np.argmin(abs(pts-X1))); i2=int(np.argmin(abs(pts-X2))); rho[i1:i2]=rr
    K,R,Kd=assemble(pts,vel,rho)
    n=2*M; xs=np.zeros(n)
    for e in range(M):
        a,b=e,(e+1)%M; L=(pts[b]-pts[a])%1.0; xs[2*a]=pts[a]; xs[2*e+1]=pts[a]+L/2
    w=u0(xs)
    a,b=i1,(i1+1)%M; ia,im,ib=2*a,2*i1+1,2*b
    c=np.zeros(n); c[im]=1; c[ia]=0.75; c[ib]=-1.75     # c·w = m − m*  ( m*=−3/4 w_a + 7/4 w_b：界面が左・節点が右)
    x=np.linalg.solve(K,c); den=c@x; cu=c@w
    dw=-x*cu/den; w2=w+dw
    one=np.ones(n)
    dP=one@K@dw; dE=0.5*w2@K@w2-0.5*w@K@w
    L=delta*h
    return dict(cu=cu,dP=dP,dE=dE,dm=dw[im],dwa=dw[ia],dwb=dw[ib],dmax_other=np.abs(np.delete(dw,[ia,im,ib])).max(),L2=np.sqrt(dw@K@dw),pred_dE=-(4/15)*rr*L*cu**2,P0=one@K@w,E0=0.5*w@K@w,L=L,h=h,dw=dw,K=K,xs=xs)
for rr in (1,10,1000):
    print("r=%d δ=0.01（同じ物理の位置 x=1/4）"%rr)
    prev=None
    for N in (32,64,128,256,512):
        o=trial(N,rr,0.01)
        s="  N=%3d c(u)=m−m*=%+.2e ΔP=%+.1e ΔE=%+.2e(予測 −(4/15)ρL c²=%+.2e) δm=%+.2e δw_a=%+.2e δw_b=%+.2e 他の自由度の最大の変化=%.1e 関数の変化の質量ノルム=%.2e"%(N,o['cu'],o['dP']/abs(o['P0']),o['dE'],o['pred_dE'],o['dm'],o['dwa'],o['dwb'],o['dmax_other'],o['L2'])
        print(s)
    # δ 依存（N=256）
    print("   N=256 の δ 依存：",{d:("δw_a=%+.2e ΔE=%+.2e"%(trial(256,rr,d)['dwa'],trial(256,rr,d)['dE'])) for d in (0.1,0.03,0.01,0.003)})

print("\n--- δ=h（格子に結んだ関係）と δ=0.01 の比較：末端の値への押し込み δw_a・δw_b と h³ の比（r=1・10・1000：同じ位置）")
for rr in (1,10,1000):
    row=[]
    for N in (64,128,256,512,1024):
        o=trial(N,rr,1.0/N); h=1.0/N
        row.append("N=%d:δw_a/h³=%+.2f δw_b/h³=%+.2f ΔE=%+.1e"%(N,o['dwa']/h**3,o['dwb']/h**3,o['dE']))
    print(" r=%d δ=h："%rr," | ".join(row))
# 局所性：x=K⁻¹c の減衰（c の周りの自由度の |x|/|x_m|）
o=trial(256,10,0.01); K=o['K']; xs=o['xs']; n=len(xs)
M=n//2; h=1.0/256
import numpy as np
i1=int(np.argmin(abs(xs-(256//4)*h+0.01*h)))  # 中点の近く
c=np.zeros(n)
# 再構成：c は trial 内部。ここでは中点の添字を探す
im=int(np.argmin([abs(xs[d]-((256//4)*h-0.005*h)) for d in range(n)]))
c[im]=1
x=np.linalg.solve(K,c)
print("局所性：|K⁻¹e_m| の最大に対する比（距離 k セル）：",[ "%d:%.1e"%(k,np.abs(x[np.abs(xs-xs[im])<(k+0.5)*h]).max()/np.abs(x).max()) for k in (0,1,2,3,4,6)] if False else "（下の別計算）")
d=np.abs((xs-xs[im]+0.5)%1-0.5)/h
print("  K⁻¹e_m の距離 k セルの外の最大/全体の最大：",{k:"%.1e"%(np.abs(x[d>k]).max()/np.abs(x).max()) for k in (1,2,3,5,8)})

print("\n--- δ=h²：末端の値への押し込み δw/h³（c は準定常の枝からのずれ。ここでは滑らかな場の初期値を直接射影：L^{−1/2} の成長は別）")
for rr in (1,10,1000):
    row=[]
    for N in (32,64,128,256):
        o=trial(N,rr,1.0/N**2); h=1.0/N
        row.append("N=%d:δw_a/h³=%+.2f δw_b/h³=%+.2f ΔE=%+.1e ΔP/P=%+.0e"%(N,o['dwa']/h**3,o['dwb']/h**3,o['dE'],o['dP']/abs(o['P0'])))
    print(" r=%d δ=h²："%rr," | ".join(row))
