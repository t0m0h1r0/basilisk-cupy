# E 7737783508 への答え：拘束なしで縮む要素の中点の自由度の成長と、L=δh での拘束への切り替えの ΔE（C の独立の再計算）
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, U
def u0(x): return np.sin(2*np.pi*x)+0.5*np.cos(4*np.pi*x+0.3)
def du0(x): return 2*np.pi*np.cos(2*np.pi*x)-2*np.pi*np.sin(4*np.pi*x+0.3)
def trial(N,f,rr,deltas):
    h=1.0/N; jc=N//4; X1_0=(jc-1+f)*h; X2_0=0.5+0.3*h       # X2 は離す（先に別の通過が無い）
    def state(t):
        X1=X1_0+U*t; X2=X2_0+U*t
        pts=np.sort(np.concatenate([np.arange(N)*h,[X1,X2]]))
        vel=np.array([U if (abs(p-X1)<1e-13 or abs(p-X2)<1e-13) else 0.0 for p in pts]); M=len(pts)
        rho=np.ones(M); i1=int(np.argmin(abs(pts-X1))); i2=int(np.argmin(abs(pts-X2))); rho[i1:i2]=rr
        return pts,vel,rho,i1,X1
    # 通過の時刻：X1 が節点 6h に届く
    tc=(jc*h-X1_0)/U
    pts,vel,rho,i1,X1=state(0.0); M=len(pts)
    xs=np.zeros(2*M)
    for e in range(M):
        a,b=e,(e+1)%M; L=(pts[b]-pts[a])%1.0; xs[2*a]=pts[a]; xs[2*e+1]=pts[a]+L/2
    w=u0(xs); K,R,Kd=assemble(pts,vel,rho); q=K@w
    out={}; t=0.0
    ds=sorted(deltas,reverse=True)
    def rhs(tt,qq):
        p,v,r_,_,_=state(tt); K,R,Kd=assemble(p,v,r_); return (Kd+R)@np.linalg.solve(K,qq)
    for dl in ds:
        tsw=tc-dl*h/U
        while tsw-t>1e-15:
            Lcur=jc*h-(X1_0+U*t)
            dt=min(0.02*h/U,0.2*Lcur/U,tsw-t)
            k1=rhs(t,q);k2=rhs(t+dt/2,q+dt/2*k1);k3=rhs(t+dt/2,q+dt/2*k2);k4=rhs(t+dt,q+dt*k3); q=q+dt/6*(k1+2*k2+2*k3+k4); t+=dt
        p,v,r_,i1,X1=state(t); K,R,Kd=assemble(p,v,r_); w=np.linalg.solve(K,q)
        # 要素 i1 = [X1, 次の節点]（界面が左・節点が右）：m* = −3/4 w_a + 7/4 w_b
        a,b=i1,(i1+1)%len(p); m=w[2*i1+1]; ms=-0.75*w[2*a]+1.75*w[2*b]
        w2=w.copy(); w2[2*i1+1]=ms
        E0=0.5*w@K@w; E1=0.5*w2@K@w2
        u_loc=u0(p[a]); up=du0(p[a])
        out[dl]=(E1-E0, abs(m-ms), E0)
    return out
for rr in (1,10,1000):
  for N in (16,32,64,128,256,512,1024):
    o=trial(N,0.37,rr,(0.1,0.03,0.01)); h=1.0/N
    print("r=%d N=%3d "%(rr,N)+" | ".join("δ=%g ΔE=%+.2e |m−m*|=%.2e ΔE/(ρδ^½h²)=%+.3f"%(d,o[d][0],o[d][1],o[d][0]/(rr*d**0.5*h*h)) for d in (0.1,0.03,0.01)))
