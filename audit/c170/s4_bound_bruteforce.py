import numpy as np
# g_max
for r in [10,1e3,1e6]:
    ph=np.linspace(1e-9,1-1e-9,2000001); g=(r-1)*ph*(1-ph)/(1+(r-1)*ph)
    print("r",r,"gmax num %.9f"%g.max(),"formula %.9f"%((np.sqrt(r)-1)/(np.sqrt(r)+1)),"at phi %.6g vs %.6g"%(ph[g.argmax()],1/(np.sqrt(r)+1)))
# 1-D brute force of a,b,m1/m0, h=1, CV=[0,1]; ρ_L=1
sg=lambda z:0.5*(1+np.tanh(z/2))
def mass(r,eps,x0,x1,c): # integral of rho over [x0,x1] ; interface at c ; heavy on right
    x=np.linspace(x0,x1,4001);v=1+(r-1)*sg((x-c)/eps);return np.trapezoid(v,x) if hasattr(np,'trapezoid') else np.trapz(v,x)
C=0.25
for k in [0.5,1,2,0.1]:
  for r in [10,1e3,1e6]:
    amax=bmax=lmax=0
    for c0 in np.linspace(-4*k-3,4*k+4,1200):
        for sign in (+1,-1):         # flow direction; interface (old) at c0, new at c0+sign*C (distribution moves w/ flow)
            m0=mass(r,k,0,1,c0); m1=mass(r,k,0,1,c0+sign*C)
            if sign>0: a=mass(r,k,-C,0,c0)/m0; b=mass(r,k,1-C,1,c0)/m0     # flow +x: inflow through x=0 face, outflow x=1
            else:      a=mass(r,k,1,1+C,c0)/m0; b=mass(r,k,0,C,c0)/m0
            amax=max(amax,a);bmax=max(bmax,b);lmax=max(lmax,abs(np.log(m1/m0)))
    gm=(np.sqrt(r)-1)/(np.sqrt(r)+1)
    print("k %.1f r %.0e  a_max %.4f bound C e^{(1+C)g/k} %.4g | b_max %.4f min(1,C e^{g/k}) %.4g | |ln m1/m0|max %.4f bound gC/k %.4f | sharp C*r %.3g"%(k,r,amax,C*np.exp((1+C)*gm/k),bmax,min(1,C*np.exp(gm/k)),lmax,gm*C/k,C*r))
