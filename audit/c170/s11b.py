import numpy as np, s11_layer_galerkin as S
x1,x2=0.3137,0.7071
# (1) r scan of per-phase max errors (N=32,s=6)
print("per-phase max errors vs r (N=32,s=6), far (>1/8 from interface):  U_light U_heavy V_light V_heavy")
for r in [1e-4,1e-2,1,1e2,1e4]:
    e,ei=S.run(32,r,6,x1,x2)
    print("r %.0e energy %.2e"%(r,e),["%.3e"%ei[(ph,'far',c)] for c in 'UV' for ph in (0,1)])
# (2) theta scan: interface nodes moved: x1=(m+th)/N ; keep x2 fixed
N=32;vals={}
for th in [1e-6,1e-3,0.05,0.2,0.5,0.8,0.95,1-1e-3,1-1e-6]:
    vals[th]=S.run(N,1e3,6,(10+th)/N,0.7071)[0]
ref=vals[0.5]; print("theta scan (r=1e3,N=32,s=6): max/ref %.3f min/ref %.3f"%(max(vals.values())/ref,min(vals.values())/ref))
vals={}
for th in [1e-6,1e-3,0.05,0.2,0.5,0.8,0.95,1-1e-3,1-1e-6]:
    vals[th]=S.run(N,1e-3,6,(10+th)/N,0.7071)[0]
ref=vals[0.5]; print("theta scan (r=1e-3): max/ref %.3f min/ref %.3f"%(max(vals.values())/ref,min(vals.values())/ref))
# (3) without interface node (straddling interpolation)
for N in (32,64,128):
    a=S.run(N,1e3,6,x1,x2)[0]; b=S.run(N,1e3,6,x1,x2,use_iface=False)[0]
    print("N",N,"with iface node %.2e  without %.2e  ratio %.1f"%(a,b,b/a))
# conditioning vs theta of the Gram/stiffness matrix A (raw, and diagonally scaled)
for th in [0.5,1e-3,1e-6]:
    e,ei,A,parts=S.run(32,1e3,6,(10+th)/32,0.7071,ret_cov=True)
    d=1/np.sqrt(np.diag(A)); As=A*d[:,None]*d[None,:]
    print("theta %.0e cond(A) %.2e  cond(diag-scaled) %.2e"%(th,np.linalg.cond(A),np.linalg.cond(As)))
