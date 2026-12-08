import numpy as np
def W(a,b):
    if abs(b)<1e-300: return np.log1p(a)/a
    return -np.expm1(-a)/a if abs(a-b)<1e-13 else (1-(1+a-b)**(-b/(a-b)))/b
def G(a,b): return a/(1-W(a,b))
def exact(m0,Fin,Fout,z,c,y0):
    M=np.sum(z*z*m0); ae=np.sum(z*z*Fin)/M; be=np.sum(z*z*Fout)/M
    cbar=np.sum(z*Fin*c)/np.sum(z*z*Fin)
    return y0+(cbar-y0)*(1-W(ae,be))
def formP_avg(m,Fin,Fout,z,c,y):   # 1 小区間（長さ 1 に規格化した率 Fin,Fout）での形 P の渡す値
    a=Fin/m; b=Fout/m
    Gs=np.array([G(x,w) for x,w in zip(a,b)])
    num=np.sum(z*Fin*(c-z*y)); den=np.sum(z*z*m*Gs)
    return y+num/den
def dq(A,mu,q):
    z=np.array([1.,1.]); m0=np.array([1.,mu]); Fin=np.array([A,mu/4]); Fout=np.array([0,mu/4]); c=np.array([1.,1.]); y=0.0
    ex=exact(m0,Fin,Fout,z,c,0.0)
    m=m0.copy(); acc=0.0
    for k in range(q):
        fi,fo=Fin/q,Fout/q
        yp=formP_avg(m,fi,fo,z,c,y)
        mend=m+fi-fo
        y=(np.sum(z*z*m)*y+np.sum(z*fi*c)-np.sum(z*z*fo)*yp)/np.sum(z*z*mend)
        m=mend; acc+=yp/q
    return acc-ex
for A,mu in ((250,1),(2500,1),(250,1000)):
    print(A,mu,["%.3e"%abs(dq(A,mu,2**k)) for k in range(0,9)])
