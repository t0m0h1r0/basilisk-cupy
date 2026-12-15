# 2b-1：局所の打ち切り（整合性）の次数：厳密解（滑らかな u0）を自由度に入れた時の残り r = K ẇ_ex − R w_ex を、質量で割って、界面の近くと離れた所で比べる（時間は進めない）。
import numpy as np, sys
sys.path.insert(0,'.')
from s127_p2_numeric import assemble, condense, U
def u(x,t=0.0): return np.sin(2*np.pi*(x-U*t))+0.5*np.cos(4*np.pi*(x-U*t)+0.3)
def du(x,t=0.0): return 2*np.pi*np.cos(2*np.pi*(x-U*t))-2*np.pi*np.sin(4*np.pi*(x-U*t)+0.3)
def resid_p2(N,th,rr,cond):
    h=1.0/N
    X1=(5+1-th)*h; X2=0.77*h+14*h
    pts=np.sort(np.concatenate([np.arange(N)*h,[X1,X2]]))
    vel=np.array([U if (abs(p-X1)<1e-12 or abs(p-X2)<1e-12) else 0.0 for p in pts]); M=len(pts)
    rho=np.ones(M); i1=int(np.argmin(abs(pts-X1))); i2=int(np.argmin(abs(pts-X2))); rho[i1:i2]=rr
    K,R,Kd=assemble(pts,vel,rho)
    # 自由度の位置と速さ：点（vel）・中点（両端の平均）
    n=2*M; xs=np.zeros(n); vs=np.zeros(n)
    for e in range(M):
        a,b=e,(e+1)%M; L=(pts[b]-pts[a])%1.0
        xs[2*a]=pts[a]; vs[2*a]=vel[a]; xs[2*e+1]=pts[a]+L/2; vs[2*e+1]=(vel[a]+vel[b])/2
    w=u(xs); wd=-(U-vs)*du(xs)
    if cond:
        tiny=[i1]; Kc,Rc,Kdc,T=condense(K,R,Kd,pts,vel,tiny)
        keep=[i for i in range(n) if i!=2*i1+1]; wk=w[keep]; wdk=wd[keep]
        # 厳密解は拘束の部分空間に無いので、残りは T の上で
        r=Rc@wk*(-1)+Kc@wdk if False else (T.T@(K@(T@wdk)) - Rc@wk)
        m=np.diag(Kc)  # 質量の目安
        near=[k for k,d in enumerate(keep) if abs(xs[d]-X1)<4*h or abs(xs[d]-X2)<4*h]
        return np.abs(r[near]/m[near]).max()
    r=K@wd-R@w; m=np.abs(K).sum(1)
    near=[d for d in range(n) if abs(xs[d]-X1)<4*h or abs(xs[d]-X2)<4*h]
    far=[d for d in range(n) if abs(xs[d]-X1)>0.1 and abs(xs[d]-X2)>0.1 and abs(xs[d]-0.5)<0.2]
    return np.abs(r[near]/m[near]).max(), np.abs(r[far]/m[far]).max() if far else None
for th in (0.37,):
    print("θ=%g（切られた要素の長さ／h）rr=1：界面の近く・離れた所の max|残り/質量|"%th)
    prev=None
    for N in (32,64,128,256):
        a,b=resid_p2(N,th,1,False)
        print("  N=%d P2：near=%.3e far=%.3e"%(N,a,b), "" if prev is None else "傾き near %.2f far %.2f"%(np.log(prev[0]/a)/np.log(2),np.log(prev[1]/b)/np.log(2)))
        prev=(a,b)
