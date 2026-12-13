import numpy as np, s8_normal_1d as S
# (1) unmodified rows: slopes
for r in [10,1e3]:
    e=[S.run(N,r,fix=False) for N in (32,64,128,256)]
    print("unmodified r",r,"flux slopes",["%.2f"%np.log2(e[i][1]/e[i+1][1]) for i in range(3)],"u slopes",["%.2f"%np.log2(e[i][0]/e[i+1][0]) for i in range(3)])
    print("  flux err ratio unmod/fixed at N=64:", e[1][1]/S.run(64,r)[1])
# (2) theta scan: move interface X1 relative to cell by shifting X1 within one cell; track error / error(theta=.5)
import types
base=None
res=[]
for th in [1e-6,1e-3,0.1,0.3,0.5,0.7,0.9,1-1e-3,1-1e-6]:
    N=64;h=1/N
    S.X1=(20+ (1-th))*h+0.0   # interface inside CV of face 21 ... theta fraction defines left part ; vary only position
    S.X2=0.7071
    res.append((th,S.run(N,1e3)))
ref=[v for t,v in res if t==0.5][0]
for t,v in res: print("theta %.0e"%t,"u %.2e U %.2e p %.2e"%v," ratio to theta=.5:",["%.2f"%(v[i]/ref[i]) for i in range(3)])
