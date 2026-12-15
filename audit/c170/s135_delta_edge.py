import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, condense, U
N=24; h=1.0/N
def rad(th,rr,delta=0.01):
    X1=(5+1-th)*h; X2=0.77*h+14*h
    pts=np.sort(np.concatenate([np.arange(N)*h,[X1,X2]]))
    vel=np.array([U if (abs(p-X1)<1e-12 or abs(p-X2)<1e-12) else 0.0 for p in pts]); M=len(pts)
    rho=np.ones(M); i1=int(np.argmin(abs(pts-X1))); i2=int(np.argmin(abs(pts-X2))); rho[i1:i2]=rr
    K,R,Kd=assemble(pts,vel,rho)
    if th<delta:
        Kc,Rc,Kdc,T=condense(K,R,Kd,pts,vel,[i1]); return np.abs(np.linalg.eigvals(np.linalg.solve(Kc,Rc))).max()*h
    return np.abs(np.linalg.eigvals(np.linalg.solve(K,R))).max()*h
for rr in (1,10,1000):
    print("r=%d δ=0.01：θ=0.0099（拘束あり）%.1f｜θ=0.0101（拘束なし）%.1f｜θ=0.0125 %.1f｜θ=0.015 %.1f"%(rr,rad(0.0099,rr),rad(0.0101,rr),rad(0.0125,rr),rad(0.015,rr)))
