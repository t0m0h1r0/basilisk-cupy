# A 7751886948 の見立て（細い要素で育った中点の c が O(h)）の確認：拘束なしで先の要素を L=δh=h² h まで発展させ、その時刻に射影する（初期値は C の規則 m=u+L²u″/48）
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, U
def u0(x): return np.sin(2*np.pi*x)+0.5*np.cos(4*np.pi*x+0.3)
def d2u0(x): return -(2*np.pi)**2*np.sin(2*np.pi*x)-0.5*(4*np.pi)**2*np.cos(4*np.pi*x+0.3)
def trial(N,rr,f=0.37,delta=None):
    h=1.0/N; delta=1.0/N**2 if delta is None else delta
    jc=N//4; X1_0=(jc-1+f)*h; X2_0=0.5+0.3*h
    def state(t):
        X1=X1_0+U*t; X2=X2_0+U*t
        pts=np.sort(np.concatenate([np.arange(N)*h,[X1,X2]]))
        vel=np.array([U if (abs(p-X1)<1e-14 or abs(p-X2)<1e-14) else 0.0 for p in pts]); M=len(pts)
        rho=np.ones(M); i1=int(np.argmin(abs(pts-X1))); i2=int(np.argmin(abs(pts-X2))); rho[i1:i2]=rr
        return pts,vel,rho,i1
    pts,vel,rho,i1=state(0.0); M=len(pts); xs=np.zeros(2*M); Ls=np.zeros(2*M)
    for e in range(M):
        a,b=e,(e+1)%M; L=(pts[b]-pts[a])%1.0; xs[2*a]=pts[a]; xs[2*e+1]=pts[a]+L/2; Ls[2*e+1]=L
    w=u0(xs); mid=np.arange(1,2*M,2); w[mid]+=Ls[mid]**2/48*d2u0(xs[mid])      # C の規則
    K,R,Kd=assemble(pts,vel,rho); q=K@w
    tc=(jc*h-X1_0)/U; tsw=tc-delta*h/U; t=0.0
    def rhs(tt,qq):
        p,v,r_,_=state(tt); K,R,Kd=assemble(p,v,r_); return (Kd+R)@np.linalg.solve(K,qq)
    while tsw-t>1e-16:
        Lcur=jc*h-(X1_0+U*t)
        dt=min(0.02*h/U,0.2*Lcur/U,tsw-t)
        k1=rhs(t,q);k2=rhs(t+dt/2,q+dt/2*k1);k3=rhs(t+dt/2,q+dt/2*k2);k4=rhs(t+dt,q+dt*k3); q=q+dt/6*(k1+2*k2+2*k3+k4); t+=dt
    p,v,r_,i1=state(t); K,R,Kd=assemble(p,v,r_); w=np.linalg.solve(K,q); M=len(p)
    a,b=i1,(i1+1)%M; ia,im,ib=2*a,2*i1+1,2*b
    c=np.zeros(2*M); c[im]=1; c[ia]=0.75; c[ib]=-1.75
    x=np.linalg.solve(K,c); cu=c@w; dw=-x*cu/(c@x)
    return dict(h=h,cu=cu,dwa=dw[ia],dwb=dw[ib],dm=dw[im],dE=0.5*(w+dw)@K@(w+dw)-0.5*w@K@w,Lh=delta)
for rr in (1,1000):
    prev=None
    for N in (16,32,64,128):
        o=trial(N,rr); h=o['h']
        print("r=%d N=%3d δ=h²：切り替えの直前の c=m−m*=%+.2e（c/h=%+.3f）  δw_a/h³=%+.1f δw_b/h³=%+.1f ΔE=%+.1e"%(rr,N,o['cu'],o['cu']/h,o['dwa']/h**3,o['dwb']/h**3,o['dE']),flush=True)
print("--- δ の依存（r=1000）：δ=h・h²・h³ での δw_a/h³（予測 ∝ δ^{1/2}）")
for N in (32,64,128):
    h=1.0/N
    row=[]
    for name,d in (("h",h),("h²",h*h),("h³",h**3)):
        o=trial(N,1000,delta=d); row.append("δ=%s:c/h=%+.3f δw_a/h³=%+.1f"%(name,o['cu']/h,o['dwa']/h**3))
    print(" N=%d："%N," | ".join(row),flush=True)
