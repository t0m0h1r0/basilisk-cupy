import numpy as np
sg=lambda z:0.5*(1+np.tanh(z/2))
def prof(r,eps,kind):
    if kind=='sharp': rn=lambda y:np.where(y<0,1.0,r); bt=lambda y:np.where(y<0,1.0,1/r)
    else:
        rs=lambda y:1+(r-1)*sg(y/eps); hs=lambda y:1/(1+(1/r-1)*sg(y/eps))  # arith rho ; harm rho
        if kind=='arith': rn=rs; bt=lambda y:1/rs(y)
        if kind=='harm':  rn=hs; bt=lambda y:1/hs(y)
        if kind=='tensor': rn=rs; bt=lambda y:1/hs(y)   # normal: arith rho ; tangential: harm (1/rho linear)
    return rn,bt
def P1(r,k,eps,kind,n=120000):
    rn,bt=prof(r,eps,kind); y=np.linspace(-1,1,n+1); h=y[1]-y[0]
    f=lambda yy,P,Q:(rn(yy)*Q,k*k*bt(yy)*P)
    P=0.0;Q=1.0
    for i in range(n):
        a=y[i]
        k1=f(a,P,Q);k2=f(a+h/2,P+h/2*k1[0],Q+h/2*k1[1]);k3=f(a+h/2,P+h/2*k2[0],Q+h/2*k2[1]);k4=f(a+h,P+h*k3[0],Q+h*k3[1])
        P+=h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]);Q+=h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
    return P  # q ~ 1/P(1)
def kap(r,kind):
    xi=np.linspace(-80,80,1600001);d=xi[1]-xi[0];xm=0.5*(xi[1:]+xi[:-1]);H=(xm>0)*1.0
    rs=1+(r-1)*sg(xm);hs=1/(1+(1/r-1)*sg(xm))
    rn,bt={'arith':(rs,1/rs),'harm':(hs,1/hs)}[kind]
    return np.sum(rn-(1+(r-1)*H))*d, np.sum(bt-(1+(1/r-1)*H))*d
def effjump(r,k,eps,kr,kb):
    # sharp lower beta=1, upper beta=1/r with eff jumps ; solve P(1)=1 ->q ; return P(1) for unit A
    A=1.0;Pm=A*np.sinh(k);Fm=A*k*np.cosh(k)
    B=Pm+eps*kr*Fm; C=(Fm+eps*kb*k*k*Pm)*r/k
    return B*np.cosh(k)+C*np.sinh(k)
r=1e3;k=np.pi
Ps=P1(r,k,0,'sharp');print("sharp P(1) for Q(-1)=1:",Ps,"effjump(eps=0)",effjump(r,k,0,0,0))
for kind in ['arith','harm']:
    kr,kb=kap(r,kind);print(kind,"kappa_rho,kappa_beta",kr,kb)
    for eps in [4e-3,2e-3,1e-3]:
        Pe=P1(r,k,eps,kind);ode=Ps/Pe-1;pred=effjump(r,k,0,0,0)/effjump(r,k,eps,kr,kb)-1
        print(" eps",eps,"ODE q-ratio-1 %.5e"%ode,"effjump %.5e"%pred,"ratio %.4f"%(ode/pred))
Ps_=Ps
print("tensor (normal arith rho, tangential harm 1/rho): ")
prev=None
for eps in [8e-3,4e-3,2e-3,1e-3]:
    Pe=P1(r,k,eps,'tensor');e=Ps/Pe-1
    print(" eps",eps,"err %.5e"%e,"err/(eps^2 k^2 (r-1)) %.4f"%(e/(eps**2*k*k*(r-1))),"D formula -(pi^2/6)(r-1)/r=%.4f"%(-(np.pi**2/6)*(r-1)/r),"slope",None if prev is None else np.log2(prev/abs(e)))
    prev=abs(e)
