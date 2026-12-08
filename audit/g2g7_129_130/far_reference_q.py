# C の確かめ：133.4 節の「離れた所」の測りは、基準の x_Pπ(256) の誤差に支配されていないか（基準の小区間の数を替える）
import importlib.util, math, sys, os
import numpy as np
sys.path.insert(0,'design/checks'); sys.path.insert(0,'.')
spec=importlib.util.spec_from_file_location("m133","design/checks/482_133_band_pressure_theory.py")
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
P=m.P129; n=32
jf,jb=3*n//8+1,n//8+1
dist=lambda j,j0:min((j-j0)%n,(j0-j)%n)
near=np.array([dist(j,jf)<=2 for j in range(n)])
out=np.array([not (n//8<=j<3*n//8+1) for j in range(n)])
far=np.array([dist(j,jf)>=4 and dist(j,jb)>=4 for j in range(n)])&out
for ratio in (1e5,):
    for C in (0.25,0.03125):
        xP=P.march(ratio,C,"P")
        for q in (64,256,1024):
            d2=(xP-P.march(ratio,C,"Ppi",q))**2; col=d2.reshape(d2.size//n,n).sum(axis=0)
            print("密度比 %g C=%g 基準 q=%d：前の縁 %.3e 離れた所 %.3e"%(ratio,C,q,math.sqrt(col[near].sum()),math.sqrt(col[far].sum())),flush=True)
