import numpy as np, sys, math
import s14_own_band_model as MM
_cm=MM.cellmass
def cm(rho,sh,which):
    if which=='v': return _cm(rho,sh,'v')
    v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
MM.cellmass=cm
import s27_skew_pi as S, s24_ppi as P, s16_graded as G
rho=1e3; ic=sys.argv[1]; n0=np.linalg.norm(G.init_g(ic,rho)[0])
def ref(a,th,n=4096):
    g=P.init_a(ic,rho,a)
    for j in range(n): g=G.step(g,rho,a+j/n,a+(j+1)/n,th)
    return g
r1=ref(0.0,0.0,2048); r2=ref(0.0,0.0,4096)
print("参照 A1m θ=0 の収束（2048 対 4096）%.1e"%(np.linalg.norm(r2-r1)/n0))
for C in (1/16,1/64,1/128):
    g,_=S.run_skew(rho,ic,C,lambda x,y:[x,y]); print("skew-Pπ q=1 C=1/%d：A1m θ=0 との差 %.2e"%(round(1/C),np.linalg.norm(g-r2)/n0),flush=True)
