import numpy as np, sys
import s16_graded as G
rho=float(sys.argv[1]); ic=sys.argv[2]; th=float(sys.argv[3])
n0=np.linalg.norm(G.init_g(ic,rho)[0])
U={}
for n in (1024,2048,4096,8192):
    U[n]=G.run(rho,ic,1.0/n,1,False,theta=th)[0]
print("一様の列（連続の極限へ）：隣との差/n0",{n:"%.2e"%(np.linalg.norm(U[n]-U[n//2])/n0) for n in (2048,4096,8192)},flush=True)
ref=U[8192]
for q in (8,12,16):
    g=G.run(rho,ic,1/16,q,True,theta=th,where='both')[0]
    print("両端 1/16 q%d vs 一様 8192：%.2e"%(q,np.linalg.norm(g-ref)/n0),flush=True)
g12=G.run(rho,ic,1/16,12,True,theta=th,where='both')[0]
import s17_massrule as R
for d in (1.0,0.5,0.25):
    for m in (0.25,1/16):
        g,n=R.run_mass(rho,ic,m,d,th); print("案 A 型 δ=%.2f C=1/%d n%d vs 一様8192：%.2e"%(d,round(1/m),n,np.linalg.norm(g-ref)/n0),flush=True)
