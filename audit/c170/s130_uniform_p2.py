import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, U
# 界面の無い一様な周期の輪（密度 1）の P2：K⁻¹R の固有値の主枝と −i k U の差（位相誤差の次数）と、固有ベクトルの点の値の誤差
for N in (16,32,64,128):
    h=1.0/N; pts=np.arange(N)*h; vel=np.zeros(N); rho=np.ones(N)
    K,R,Kd=assemble(pts,vel,rho)
    A=np.linalg.solve(K,R); ev,V=np.linalg.eig(A)
    k=2*np.pi
    i=int(np.argmin(abs(ev-(-1j*k*U))));
    # 固有ベクトルの点の値の誤差：exp(i k x) への射影の残り
    v=V[:,i]; xs=np.zeros(2*N); 
    for e in range(N): xs[2*e]=e*h; xs[2*e+1]=e*h+h/2
    ex=np.exp(1j*k*xs); c=np.vdot(ex,v)/np.vdot(ex,ex); err=np.abs(v/c-ex)[0::2].max(); errm=np.abs(v/c-ex)[1::2].max()
    print("N=%d 位相誤差 |λ+ikU|=%.3e 固有ベクトルの点の値の誤差 %.3e 中点の値の誤差 %.3e  スペクトル半径 %.2f(h/U)"%(N,abs(ev[i]+1j*k*U),err,errm,np.abs(ev).max()*h))
