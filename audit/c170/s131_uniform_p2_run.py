# 2b-1：一様な周期の輪（界面なし・密度 1）の P2 の既知の答え行（設計の根拠）：1 周期（T=1）後の点・中点の値の誤差の次数。RK4・dt=0.02h。
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, U
def u0(x): return np.sin(2*np.pi*x)+0.5*np.cos(4*np.pi*x+0.3)
prev=None
for N in (8,16,32,64,128,256):
    h=1.0/N; pts=np.arange(N)*h; K,R,Kd=assemble(pts,np.zeros(N),np.ones(N))
    xs=np.zeros(2*N)
    for e in range(N): xs[2*e]=e*h; xs[2*e+1]=e*h+h/2
    A=np.linalg.solve(K,R); w=u0(xs); w0=w.copy()
    nst=int(round(1.0/(0.02*h))); dt=1.0/nst
    # 厳密な指数（RK4 の時間の誤差を除く）：固有分解で exp(A T) w0
    from scipy.linalg import expm; wT=expm(A)@w0
    e_pt=np.abs(wT-w0)[0::2].max(); e_md=np.abs(wT-w0)[1::2].max(); e2=np.sqrt(np.mean((wT-w0)**2))
    s="N=%d 点の最大誤差 %.3e 中点の最大誤差 %.3e 平均の 2 乗誤差の根 %.3e"%(N,e_pt,e_md,e2)
    if prev: s+="｜傾き 点 %.2f 中 %.2f rms %.2f"%tuple(np.log(a/b)/np.log(2) for a,b in zip(prev,(e_pt,e_md,e2)))
    print(s); prev=(e_pt,e_md,e2)
