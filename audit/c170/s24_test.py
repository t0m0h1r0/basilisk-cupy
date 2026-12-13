import numpy as np, sys, math
import s24_ppi as P, s16_graded as G
rho=float(sys.argv[1]); ic=sys.argv[2]
n0=np.linalg.norm(G.init_g(ic,rho)[0])
# 既知の答え：Pπ の小さい刻み（q=1）が、A1m の一様な小刻み（θ=1）と同じ連続の極限へ行くか
ref=G.run(rho,ic,1/2048,1,False,theta=1.0)[0]
for C in (1/16,1/32,1/64,1/128):
    g,n=P.run_pi(rho,ic,C,lambda a,b:[a,b])
    print("Pπ q=1 C=1/%d：A1m(θ=1, n=2048) との差 %.2e  | 規範比 %.6f"%(round(1/C),np.linalg.norm(g-ref)/n0,np.linalg.norm(g)/n0),flush=True)
