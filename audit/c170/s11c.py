import numpy as np, s11_layer_galerkin as S
N=32;h=1/N
for th in [0.5,1e-2,1e-3,1e-6,1-1e-6]:
    x1=(10+th)/N; x2=0.7071
    e,ei,A,parts=S.run(N,1e3,6,x1,x2,ret_cov=True)
    pos,M=S.build(N,x1,x2,6,True)
    T=np.eye(M)      # U = T c
    for xi in (x1,x2):
        j=int(np.argmin(np.abs(pos-xi)))
        # nearest other node
        d=np.abs(pos-xi); d[j]=9; i=int(np.argmin(d)); delta=pos[j]-pos[i]
        # c_i = U_i ; c_j = (U_j-U_i)*h/delta  =>  U_j = c_i + delta/h*c_j
        T[j,i]=1.0; T[j,j]=delta/h
    A2=T.T@A@T if False else np.matmul(np.matmul(T.T,A),T)
    d1=1/np.sqrt(np.diag(A)); d2=1/np.sqrt(np.diag(A2))
    print("theta %.0e  cond diag-scaled: raw %.2e   after (value, difference/gap*h) unknowns %.2e"%(th,np.linalg.cond(A*d1[:,None]*d1[None,:]),np.linalg.cond(A2*d2[:,None]*d2[None,:])))
