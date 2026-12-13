import numpy as np, math, sys
import s24_ppi as P, s16_graded as G, s14_own_band_model as MM
_cm=MM.cellmass
def cm(rho,sh,which):
    if which=='v': return _cm(rho,sh,'v')
    v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
MM.cellmass=cm
rho=1e3; ic=sys.argv[1]; f=float(sys.argv[2]); n0=np.linalg.norm(G.init_g(ic,rho)[0])
def refs(a,n):
    g=G.init_g(ic,rho)[0]
    for j in range(n): g=G.step(g,rho,a+j/n,a+(j+1)/n,1.0)
    return g
for C in (1/8,1/16,1/32):
    a=(f*C)%1.0
    r1=refs(a,2048); r2=refs(a,4096); r3=refs(a,8192)
    ev=lambda t0,t1:[t0]+[x for x in ([math.floor(t0)+1.0] if t0<math.floor(t0)+1.0<t1-1e-12 and math.floor(t0)+1.0>t0+1e-12 else [])]+[t1]
    g1=G.init_g(ic,rho)[0]; K=int(round(1/C))
    for k in range(K):
        bp=ev(a+k*C,a+(k+1)*C)
        for x,y in zip(bp[:-1],bp[1:]): g1=G.step(g1,rho,x,y,1.0)
    gp,_=P.run_pi(rho,ic,C,ev,a)
    print("C=1/%d a=%.4f 参照の収束 %.1e %.1e | A1m(θ=1,事象を端に) 誤差 %.2e | Pπ(同じ分割) 誤差 %.2e | 2 つの差 %.2e"%(round(1/C),a,np.linalg.norm(r2-r1)/n0,np.linalg.norm(r3-r2)/n0,np.linalg.norm(g1-r3)/n0,np.linalg.norm(gp-r3)/n0,np.linalg.norm(gp-g1)/n0),flush=True)
