import numpy as np
sg=lambda z:0.5*(1+np.tanh(z/2))
def mass(r,eps,x0,x1,c):
    x=np.linspace(x0,x1,20001);return np.trapezoid(1+(r-1)*sg((x-c)/eps),x)
C=.25
for r in [1e3,1e6]:
  for k in [0.2,0.1,0.05,0.02,0.01]:
    am=0
    for c in np.linspace(-1,2,6001):
        am=max(am,mass(r,k,1,1+C,c)/mass(r,k,0,1,c))
    print("r %.0e k %.2f  a_max %.4g   C r %.4g   a_max/(C r) %.3g   bound %.3g"%(r,k,am,C*r,am/(C*r),C*np.exp(1.25*((np.sqrt(r)-1)/(np.sqrt(r)+1))/k)))
