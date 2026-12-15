# 段階 2 の独立の再実装（C：D の仕様 3de720b の 2・3 節から。A の s2.py は読まずに書いた）。倍精度・密行列。
# 値は「周期の順の枠」に持ち、通過では枠の中の 2 つの点の名前を入れ替える（位置の順の値は変えない）。
import math, sys, json
import numpy as np
from scipy.linalg import solve
U=1.0
def u0(x): return 1+0.5*np.sin(2*np.pi*x)+0.25*np.cos(4*np.pi*x)
def run(N,r,phi,psi,times=(0.125,0.5,1.0),c1=0.05,c2=1.0,swap=True):
    h=1.0/N
    X1=0.25+phi*h; m=int(round(0.35*N-psi)); W=(m+psi)*h
    X0=[X1,X1+W]
    ids=[('n',j) for j in range(N)]
    # 初期の並び：位置の順
    def pos0(i): return (i[1]*h) if i[0]=='n' else (X0[i[1]]%1.0)
    ids=sorted([('n',j) for j in range(N)]+[('i',0),('i',1)],key=pos0)
    def xs(t,ids):
        return np.array([ (i[1]*h) if i[0]=='n' else ((X0[i[1]]+U*t)%1.0) for i in ids])
    def assemble(t,ids):
        M=len(ids); x=xs(t,ids)
        L=(np.roll(x,-1)-x)%1.0; L[L>1-1e-9]=0.0
        v=np.array([0.0 if i[0]=='n' else U for i in ids]); c=U-v
        p1=ids.index(('i',0)); p2=ids.index(('i',1))
        rho=np.ones(M); e=p1
        while e!=p2: rho[e]=r; e=(e+1)%M
        K=np.zeros((M,M));R=np.zeros((M,M));Kd=np.zeros((M,M))
        for a in range(M):
            b=(a+1)%M
            Me=np.array([[1/3,1/6],[1/6,1/3]])
            K[np.ix_([a,b],[a,b])]+=rho[a]*L[a]*Me
            ca,cb=c[a],c[b]
            Re=np.array([[ca/3+cb/6,-(ca/3+cb/6)],[ca/6+cb/3,-(ca/6+cb/3)]])
            R[np.ix_([a,b],[a,b])]+=rho[a]*Re
            Kd[np.ix_([a,b],[a,b])]+=rho[a]*(v[b]-v[a])*Me
        return K,R,Kd
    # 初期値
    x=xs(0.0,ids); w=u0(x); K,R,Kd=assemble(0.0,ids); q=K@w
    # 事象：通過の時刻（界面 k が節点 j h を越す）と測る時刻
    ev=[]
    for k in (0,1):
        mlo=math.floor(X0[k]/h)+1; mhi=math.floor((X0[k]+U*max(times))/h)
        for mm in range(mlo,mhi+1):
            tc=(mm*h-X0[k])/U
            if 0<tc<=max(times)+1e-15: ev.append((tc,'x',k,mm%N))
    for tm in times: ev.append((tm,'m',None,None))
    ev.sort(key=lambda e:(e[0], 0 if e[1]=='x' else 1))
    out={}
    t=0.0
    def f(tt,qq):
        K,R,Kd=assemble(tt,ids); return (Kd+R)@solve(K,qq)
    for (te,kind,k,j) in ev:
        while te-t>1e-14:
            K,R,Kd=assemble(t+0.0,ids); A=Kd+R; Kl=K.sum(1)
            sig=3*np.abs(A).sum(1).max()/ (Kl.min()) if False else 3*(np.abs(A).sum(1)/Kl).max()
            dt=min(c1*h/U,c2/sig); dt=min(dt,te-t)
            k1=f(t,q); k2=f(t+dt/2,q+dt/2*k1); k3=f(t+dt/2,q+dt/2*k2); k4=f(t+dt,q+dt*k3)
            q=q+dt/6*(k1+2*k2+2*k3+k4); t+=dt
        t=te
        if kind=='x':
            if swap:
                a=ids.index(('i',k)); b=ids.index(('n',j))
                assert (a-b)%len(ids) in (1,len(ids)-1), (a,b)
                ids[a],ids[b]=ids[b],ids[a]     # 枠の値は変えず、名前だけを入れ替える
        else:
            K,R,Kd=assemble(t,ids); w=solve(K,q); x=xs(t,ids)
            e=np.abs(w-u0((x-U*t)%1.0))
            typ=ids[int(np.argmax(e))][0]
            out[te]=(float(e.max()),typ,float(np.sqrt(np.mean(e**2))),x.copy(),e.copy(),[i[0] for i in ids])
    return out
if __name__=='__main__':
    import pickle
    N=int(sys.argv[1]); r=float(sys.argv[2]); ph=(0.13,0.41)
    o=run(N,r,*ph); pickle.dump(o,open('/tmp/s123_%d_%g.pkl'%(N,r),'wb')); print(N,r,{k:(v[0],v[1]) for k,v in o.items()})
