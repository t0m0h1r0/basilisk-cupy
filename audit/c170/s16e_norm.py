import numpy as np
import s16_graded as G
rho=1000.0
for ic in ("S","L"):
    g0,_=G.init_g(ic,rho); n0=np.linalg.norm(g0)
    for macro,q in ((0.25,8),(0.125,8),(0.0625,8)):
        g,n=G.run(rho,ic,macro,q,True,where='both'); print("ic %s macro 1/%d q%d n%d ‖g_end‖/‖g0‖ = %.6f"%(ic,round(1/macro),q,n,np.linalg.norm(g)/n0),flush=True)
    g,n=G.run(rho,ic,1/32,14,True,where='both'); print("ic %s 参照(1/32,q14,n%d) ‖g_end‖/‖g0‖ = %.6f"%(ic,n,np.linalg.norm(g)/n0),flush=True)
