import numpy as np, s15_pressure_in_step as P
for rho,C in ((1e3,0.25),(10.0,0.25)):
    u0=P.init_u('L'); taus,ps,_=P.sample_p(rho,0.0,C,u0,200)
    k=np.argmax(np.abs(ps).max(axis=0)); j=int(np.argmax(np.abs(ps[0]-ps[-1])))
    print("rho",rho,"C",C,"component of largest range:",j,"p at tau/C=0,0.001,0.01,0.1,0.5,1:",["%.4e"%ps[int(f*200),j] for f in (0,0.005,0.05,0.5,1.0)] )
    print("  all comps: |p(0)|max %.3e |p(end)|max %.3e |p(mid)|max %.3e"%(np.abs(ps[0]).max(),np.abs(ps[-1]).max(),np.abs(ps[100]).max()))
    d=np.abs(np.diff(ps,axis=0)).max(axis=1); print("  max step change of p between samples (first 5, last 3):",["%.2e"%x for x in d[:5]],["%.2e"%x for x in d[-3:]])
