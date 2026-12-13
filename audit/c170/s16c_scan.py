import numpy as np, sys
import s16_graded as G
rho=float(sys.argv[1]); ic=sys.argv[2]
n0=np.linalg.norm(G.init_g(ic,rho)[0])
# 参照：両端へ寄せた小区間を十分に細かく（macro C=1/16, q=12）。別の組（macro 1/8, q=14）との差で、参照の自己整合を見る
ga,na=G.run(rho,ic,1/16,12,True,where='both'); gb,nb=G.run(rho,ic,1/8,14,True,where='both')
print("rho %.0e ic %s  参照の自己整合：|g(1/16,q12)-g(1/8,q14)|/|g0| = %.2e  (解き %d・%d)"%(rho,ic,np.linalg.norm(ga-gb)/n0,na,nb),flush=True)
for macro in (0.25,):
    row=[]
    for q in (2,4,6,8,10,12):
        gg,sol=G.run(rho,ic,macro,q,True,where='both'); row.append((q,sol,np.linalg.norm(gg-ga)/n0))
    print(" macro C=1/%d 両端へ寄せる：q・解き・誤差："%round(1/macro)," | ".join("q%d n%d %.1e"%r for r in row),flush=True)
    uni=[]
    for n in (16,32,64,128):
        gu,_=G.run(rho,ic,macro/ (n/(1/macro)),1,False) if False else G.run(rho,ic,1.0/n,1,False); uni.append((n,np.linalg.norm(gu-ga)/n0))
    print(" 同じ解きの数の一様（C=1/n）：","  ".join("n%d %.1e"%x for x in uni),flush=True)
