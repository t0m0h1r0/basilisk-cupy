import numpy as np
def ref_q(r,k,yI):
    # exact: lower beta=1 on [-1,yI], upper beta=1/r on [yI,1]; unit-amplitude P(-1)=0,F(-1)=k*A  -> compute P(1)
    A=1.0; Pm=np.sinh(k*(yI+1)); Fm=k*np.cosh(k*(yI+1))   # F=beta p' , beta=1
    # upper: p=B cosh(k(y-yI))+C sinh(k(y-yI)), F=(k/r)(B sinh + C cosh); continuity of p and F at yI
    B=Pm; C=Fm*r/k; L=1-yI
    P1=B*np.cosh(k*L)+C*np.sinh(k*L)
    return 1.0/P1*k      # flux at left end for P(1)=1: q = k*A with A=1/P1
def solve(N,r,k,yI,mode):
    h=2.0/N; yf=-1+h*np.arange(N+1); yc=0.5*(yf[1:]+yf[:-1])
    def irho(a,b): # int rho dy
        pts=sorted(set([a,b]+([yI] if a<yI<b else []))); s=0
        for lo,hi in zip(pts[:-1],pts[1:]): s+=(hi-lo)*(1.0 if 0.5*(lo+hi)<yI else r)
        return s
    A=np.zeros((N,N)); b=np.zeros(N)
    cond=np.zeros(N+1)
    for f in range(N+1):
        a=yc[f-1] if f>0 else yf[0]; bb=yc[f] if f<N else yf[N]
        cond[f]=1.0/irho(a,bb)
    for c in range(N):
        Ib=irho(yf[c],yf[c+1]); 
        if mode=='exact': coef=h/ (1.0) * 0+ ( (min(max(yI,yf[c]),yf[c+1])-yf[c]) + (yf[c+1]-min(max(yI,yf[c]),yf[c+1]))/r )   # int beta
        elif mode=='arith': coef=h*h/Ib       # (h^2/m) with m=int rho  (single dof, sigma=1, momentum-reading)
        elif mode=='harm': coef=(min(max(yI,yf[c]),yf[c+1])-yf[c]) + (yf[c+1]-min(max(yI,yf[c]),yf[c+1]))/r
        A[c,c]-= (cond[c]+cond[c+1]) + k*k*coef
        if c>0: A[c,c-1]+=cond[c]
        else: pass
        if c<N-1: A[c,c+1]+=cond[c+1]
        else: b[c]-=cond[c+1]*1.0       # p(1)=1
    p=np.linalg.solve(A,b)
    return cond[0]*(p[0]-0.0)            # flux at left end
r,k=10.0,1.5
for th in [0.15,0.5,0.85]:
    print("theta",th)
    for mode in ['exact','arith']:
        errs=[]
        for N in (40,80,160,320,640,1280):
            h=2.0/N; yI0=-1+h*(N//2+th)
            qe=ref_q(r,k,yI0); errs.append(abs(solve(N,r,k,yI0,mode)-qe)/qe)
        print(" ",mode,["%.2e"%e for e in errs],"slopes",["%.2f"%np.log2(errs[i]/errs[i+1]) for i in range(5)])
