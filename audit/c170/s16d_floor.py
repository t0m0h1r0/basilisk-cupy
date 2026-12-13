import numpy as np, sys
import s16_graded as G
rho=1000.0
for ic in ("S","L"):
    n0=np.linalg.norm(G.init_g(ic,rho)[0])
    # 参照：macro 1/32・q=14・両端
    gr,nr=G.run(rho,ic,1/32,14,True,where='both')
    gr2,_=G.run(rho,ic,1/16,16,True,where='both')
    print("ic %s 参照の自己整合 %.1e (解き %d)"%(ic,np.linalg.norm(gr-gr2)/n0,nr),flush=True)
    for macro in (0.25,0.125,1/16):
        row=[]
        for q in (6,8,10,12):
            gg,sol=G.run(rho,ic,macro,q,True,where='both'); row.append((q,sol,np.linalg.norm(gg-gr)/n0))
        print(" ic %s macro C=1/%d 両端へ寄せる：q・解き・誤差： "%(ic,round(1/macro))+" | ".join("q%d n%d %.1e"%r for r in row),flush=True)
