import numpy as np, s8_normal_1d as S
from numpy.polynomial.legendre import leggauss
def pint(a,b,r,c): # exact pressure p(x)=int_0^x rho U
    return S.int_rho_U(0,a,r,c) if b is None else None
def run(N,r):
    S.X1,S.X2=0.3137,0.7071
    # replicate run() internals to get ph : copy small
    import inspect
    src=inspect.getsource(S.run).replace("return np.abs(u-ue).max(),np.abs(Uh-Ue).max(),np.abs(pc-pe).max()","return ph,c,M,u")
    ns=dict(S.__dict__); exec(src,ns); ph,c,M,u=ns['run'](N,r)
    h=1/N; g,gw=leggauss(8)
    pavg=np.zeros(N)
    for cc in range(N):
        a,b=cc*h,(cc+1)*h; pts=sorted(set([a,b]+[q for q in (S.X1,S.X2) if a<q<b])); s=0
        for lo,hi in zip(pts[:-1],pts[1:]):
            xs=0.5*(hi-lo)*g+0.5*(hi+lo); s+=np.sum(0.5*(hi-lo)*gw*np.array([S.int_rho_U(0,x,r,c) for x in xs]))
        pavg[cc]=s/h
    ctr=np.array([S.int_rho_U(0,(cc+0.5)*h,r,c) for cc in range(N)])
    far=np.array([min(abs((cc+0.5)*h-q) for q in (S.X1,S.X2)) for cc in range(N)])>3.5*h
    # multiplier sign/const: fit ph = alpha*(pavg) + beta using far cells
    A=np.vstack([pavg[far],np.ones(far.sum())]).T; co=np.linalg.lstsq(A,ph[far],rcond=None)[0]
    d=ph-(co[0]*pavg+co[1]); dp=ph-(co[0]*ctr+co[1])
    near=~far
    return co[0],np.abs(d[near]).max(),np.abs(d[far]).max(),np.abs(dp[near]).max()
for N in (32,64,128,256):
    print(N,["%.3e"%v for v in run(N,1e3)])
