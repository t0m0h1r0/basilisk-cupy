import numpy as np, math, sys
import s24_ppi as P, s16_graded as G
rho=1e3; ic='S'; n0=np.linalg.norm(G.init_g(ic,rho)[0])
for a in (3/7,):
    for n in (1024,2048,4096,8192):
        g=G.init_g(ic,rho)[0]
        for k in range(n): g=G.step(g,rho,a+k/n,a+(k+1)/n,1.0)
        if n==1024: prev=g; print("n",n); continue
        print("A1m θ=1 n=%d：n/2 との差 %.2e"%(n,np.linalg.norm(g-prev)/n0),flush=True); prev=g
    ref=prev
    for C in (1/16,1/64,1/128,1/256):
        g,_=P.run_pi(rho,ic,C,lambda x,y:[x,y],a)
        print("Pπ q=1 C=1/%d：参照(A1m n=8192)との差 %.2e"%(round(1/C),np.linalg.norm(g-ref)/n0),flush=True)
