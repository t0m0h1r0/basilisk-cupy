import numpy as np, s15_pressure_in_step as P
for rho,C in ((1e3,0.25),(1e3,1/64),(1e2,1/64)):
    u0=P.init_u('S')
    # 時刻を対数的に並べて p を取る（グレーデッドの RK4 で連続に積分）
    fr=np.concatenate([[0],np.logspace(-7,0,57)]); taus=fr*C
    u=u0; ps=[]
    for k in range(len(taus)):
        _,p=P.rhs_and_p(rho,taus[k],u); ps.append(p)
        if k==len(taus)-1: break
        t0,t1=taus[k],taus[k+1]; nsub=max(2,int(4))
        dt=(t1-t0)/nsub
        for j in range(nsub):
            t=t0+j*dt
            k1,_=P.rhs_and_p(rho,t,u); k2,_=P.rhs_and_p(rho,t+dt/2,u+dt/2*k1); k3,_=P.rhs_and_p(rho,t+dt/2,u+dt/2*k2); k4,_=P.rhs_and_p(rho,t+dt,u+dt*k3)
            u=u+dt/6*(k1+2*k2+2*k3+k4)
    ps=np.array(ps); j=int(np.argmax(np.abs(ps).max(axis=0)))
    print("rho %.0e C 1/%d  dominant comp %d; p(t)/p(0) at t/C = "%(rho,round(1/C),j)," ".join("%.0e:%.3f"%(fr[i],ps[i,j]/ps[0,j]) for i in (0,10,20,26,30,34,38,42,46,50,57)),flush=True)
