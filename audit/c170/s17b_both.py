import numpy as np, sys
import s16_graded as G
import s17_massrule as R
rho=float(sys.argv[1]); ic=sys.argv[2]; theta=float(sys.argv[3])
n0=np.linalg.norm(G.init_g(ic,rho)[0])
gref,_=G.run(rho,ic,1/16,12,True,theta=theta,where='both')
def run_both(macro,delta):
    g,_=G.init_g(ic,rho); n=0
    for k in range(int(round(1/macro))):
        t0=k*macro; b1=R.mass_breaks(rho,macro,delta,t0)
        mir=[t0+macro-(x-t0) for x in b1]            # 始めの側の切り方を、終わりの側へ鏡映
        bps=sorted(set([round(x,15) for x in b1+mir]))
        for a,b in zip(bps[:-1],bps[1:]):
            g=G.step(g,rho,a,b,theta); n+=1
    return g,n
print("rho %.0e ic %s theta %d：質量の割合の規則を、始めと終わり（鏡映）の両側に当てた版"%(rho,ic,theta),flush=True)
for delta in (1.0,0.5):
    row=[]
    for macro in (0.25,0.125,1/16):
        g,n=run_both(macro,delta); row.append((macro,n,np.linalg.norm(g-gref)/n0))
    print(" δ=%.2f ："%delta," | ".join("C=1/%d n%d err %.1e"%(round(1/m),n,e) for m,n,e in row),flush=True)
