import numpy as np, sys
sys.path.insert(0,'.')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble as asm2, U
from s128_consistency import u, du
def asm1(pts,vel,rho):
    M=len(pts); K=np.zeros((M,M));R=np.zeros((M,M))
    for e in range(M):
        a,b=e,(e+1)%M; L=(pts[b]-pts[a])%1.0; ca,cb=U-vel[a],U-vel[b]
        K[np.ix_([a,b],[a,b])]+=rho[e]*L*np.array([[1/3,1/6],[1/6,1/3]])
        R[np.ix_([a,b],[a,b])]+=rho[e]*np.array([[ca/3+cb/6,-(ca/3+cb/6)],[ca/6+cb/3,-(ca/6+cb/3)]])
    return K,R
def run(N,th,rr,deg):
    h=1.0/N; X1=(5+1-th)*h; X2=0.77*h+14*h
    pts=np.sort(np.concatenate([np.arange(N)*h,[X1,X2]]))
    vel=np.array([U if (abs(p-X1)<1e-12 or abs(p-X2)<1e-12) else 0.0 for p in pts]); M=len(pts)
    rho=np.ones(M); i1=int(np.argmin(abs(pts-X1))); i2=int(np.argmin(abs(pts-X2))); rho[i1:i2]=rr
    if deg==1:
        K,R=asm1(pts,vel,rho); xs=pts.copy(); vs=vel.copy(); typ=np.zeros(M,int)
    else:
        K,R,Kd=asm2(pts,vel,rho); n=2*M; xs=np.zeros(n); vs=np.zeros(n); typ=np.zeros(n,int)
        for e in range(M):
            a,b=e,(e+1)%M; L=(pts[b]-pts[a])%1.0
            xs[2*a]=pts[a]; vs[2*a]=vel[a]; xs[2*e+1]=pts[a]+L/2; vs[2*e+1]=(vel[a]+vel[b])/2; typ[2*e+1]=1
    w=u(xs); wd=-(U-vs)*du(xs); r=K@wd-R@w; m=np.abs(K).sum(1)
    d=np.minimum(abs((xs-X1+.5)%1-.5),abs((xs-X2+.5)%1-.5))
    out={}
    for t in (0,1):
        if (typ==t).sum()==0: continue
        out[('near',t)]=np.abs(r/m)[(typ==t)&(d<4*h)].max(); out[('far',t)]=np.abs(r/m)[(typ==t)&(d>0.1)].max()
    return out
for deg in (1,2):
    print("P%d（切られた幅 θ=0.37）：max|残り/質量|"%deg)
    prev=None
    for N in (32,64,128,256):
        o=run(N,0.37,1,deg)
        s="  N=%d："%N+" ".join("%s%s=%.2e"%(k[0],"点" if k[1]==0 else "中",v) for k,v in o.items())
        if prev: s+="｜傾き "+" ".join("%s%s=%.2f"%(k[0],"点" if k[1]==0 else "中",np.log(prev[k]/o[k])/np.log(2)) for k in o)
        print(s); prev=o
