# B 7745871818：一様な輪の P2 の、時刻 t の点の誤差：標準（補間）の初期値と、構造に合った初期値（中点に h²u″/48 を足す：Bloch で偽の枝の κ² の項を消す ε=−1/48）
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
from scipy.linalg import expm
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, U
def u0(x): return 1+0.5*np.sin(2*np.pi*x)+0.25*np.cos(4*np.pi*x)
def d2u0(x): return -0.5*(2*np.pi)**2*np.sin(2*np.pi*x)-0.25*(4*np.pi)**2*np.cos(4*np.pi*x)
print("N,t：標準の点の最大誤差｜補正した初期値の点の最大誤差（傾き）")
rows={}
for t in (1/12,1/8,1/6,1/4,1/2,1.0):
    prev=None; out=[]
    for N in (16,32,64,128,256):
        h=1.0/N; pts=np.arange(N)*h; K,R,Kd=assemble(pts,np.zeros(N),np.ones(N))
        A=np.linalg.solve(K,R); E=expm(A*t/h*h) if False else expm(A*t)   # A は ẇ=Aw の 1/時間（U=1）
        xs=np.zeros(2*N)
        for e in range(N): xs[2*e]=e*h; xs[2*e+1]=e*h+h/2
        ex=u0(xs-t)
        w=u0(xs); wc=w.copy(); wc[1::2]+=h*h/48*d2u0(xs[1::2])
        e1=np.abs((E@w-ex)[0::2]).max(); e2=np.abs((E@wc-ex)[0::2]).max()
        out.append((N,e1,e2))
    s="t=%.4f："%t+" ".join("N=%d:%.2e|%.2e"%o for o in out)
    s+="｜傾き(128→256) 標準 %.2f 補正 %.2f"%(np.log(out[-2][1]/out[-1][1])/np.log(2),np.log(out[-2][2]/out[-1][2])/np.log(2))
    print(s)
