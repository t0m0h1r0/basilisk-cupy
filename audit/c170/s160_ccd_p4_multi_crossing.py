# 複数回の通過（N=32・q=4・配置の形）：誤差の n 依存（コヒーレントか √n か指数か）
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
src=open('s159_ccd_p4_crossing_injection.py').read().split('print("1 通過の注入')[0]
ns={}
with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'s159b','exec'),ns)
Zof=ns['Zof']; f=ns['f']
def run(N,q,nmax,theta0=0.5):
    h=1.0/N; k=N//4; U=1.0; X0=k*h+theta0*h
    tcs=[((k+1+m)*h-X0)/U for m in range(nmax)]
    def geometry(t):
        X=X0+U*t
        pts=[(j*h,0.0,('n',j)) for j in range(N)]+[(X,U,('i',0))]
        pts.sort(key=lambda p:p[0]); xs=np.array([p[0] for p in pts]); v=np.array([p[1] for p in pts]); ids=[p[2] for p in pts]
        return xs,v,ids,[i for i,p in enumerate(ids) if p[0]=='i'][0]
    xs,v,ids,ins=geometry(0.0); u=f(xs); t=0.0; dt=0.05*h
    side=[-1]; cur=[tcs[0]]
    def rhs(tt,uu):
        for tc in tcs:
            if abs(tt-tc)<1e-12: tt=tc+side[0]*1e-7*h/U
        xs_,v_,ids_,ins_=geometry(tt); Z=Zof(xs_,ins_,h,q); return -(U-v_)*np.dot(Z[0::2],uu)/h
    out=[]
    for m,tc in enumerate(tcs):
        side[0]=-1
        while t<tc-1e-15:
            d=min(dt,tc-t); k1=rhs(t,u);k2=rhs(t+d/2,u+d/2*k1);k3=rhs(t+d/2,u+d/2*k2);k4=rhs(t+d,u+d*k3); u=u+d/6*(k1+2*k2+2*k3+k4); t+=d
        side[0]=+1
        # 次の通過の直前まで進めずに、ここで誤差を測る（通過の直後の少し先：t=tc+0.5h/U）
        te=tc+0.5*h/U
        while t<te-1e-15:
            d=min(dt,te-t); k1=rhs(t,u);k2=rhs(t+d/2,u+d/2*k1);k3=rhs(t+d/2,u+d/2*k2);k4=rhs(t+d,u+d*k3); u=u+d/6*(k1+2*k2+2*k3+k4); t+=d
        xs,v,ids,ins=geometry(t)
        ex=np.array([f(x-U*t) if ids[i][0]=='n' else f(X0) for i,x in enumerate(xs)])
        e=np.abs(u-ex); out.append((m+1,e.max(),(u-ex)[ins],int(np.argmax(e))-ins))
        if m+1<nmax:   # 次の通過まで（通過の直前の手前まで）
            pass
    return out
for q in (4,):
    o=run(32,q,8)
    print("N=32 q=%d：通過の回数 n と、各通過の 0.5h 後の最大誤差・界面の点の誤差（符号つき）"%q)
    for n,e,ei,off in o: print("  n=%d：max|e|=%.3e e(X)=%+.3e（最大の点：界面から %+d 枠）"%(n,e,ei,off))
    a=np.array([(n,e) for n,e,_,_ in o]); p=np.polyfit(np.log(a[:,0]),np.log(a[:,1]),1)[0]
    print("  max|e| ∝ n^%.2f（1＝コヒーレント・0.5＝√n・>1＝加速）"%p)
