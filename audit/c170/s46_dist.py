import numpy as np, warnings, sys
import s30_integral_force as S30, s38_volfrac_geometry as G38
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr
warnings.simplefilter("ignore")
n=int(sys.argv[1]); eps=float(sys.argv[2]); h=1.0/n; g=Grid3(n,True,True,rho=(1.0,1.0))
def noisy(f,eps,seed):
    rng=np.random.default_rng(1000+seed); m=(f>1e-12)&(f<1-1e-12); q=f.copy(); q[m]=np.clip(f[m]+rng.uniform(-eps,eps,int(m.sum())),1e-9,1-1e-9); return q
for (ox,oy) in ((0.0,0.0),(0.37,0.21)):
    base=S30.fractions(n,0.5+ox*h+1e-9,0.5+oy*h+1e-9,0.2); row=[]
    for sd in range(6):
        f=noisy(base,eps,sd+17*n); G=G38.Geometry(f,'circle'); row.append(Gr.residual_acceleration(g,f,*G38.forces(G)))
    print("N=%d eps=%.0e offset (%g,%g)：種ごとの a_⊥ %s"%(n,eps,ox,oy,["%.3g"%x for x in row]))
