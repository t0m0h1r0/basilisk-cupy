import sys, numpy as np, time
sys.path.insert(0,"<A の head の木>")
import mpmath as mp, scipy.sparse as sp, scipy.sparse.linalg as spla
mp.mp.dps=60
from prototypes.mac_v3 import band_a1 as A, band_c1 as BC, band_c2 as B2
exec(open("/tmp/c617_exactcoef.py").read().split("ratio=float")[0].split("def exact_coef")[1].join(["def exact_coef",""]) if False else "")
def exact_coef(m0,m1,Fin,Fout):
    W=np.empty(m0.size); X=np.empty(m0.size)
    for i in range(m0.size):
        a,b_,fi,fo=mp.mpf(float(m0[i])),mp.mpf(float(m1[i])),mp.mpf(float(Fin[i])),mp.mpf(float(Fout[i]))
        r=b_/a; d=r-1; L=mp.mpf(1) if d==0 else mp.log(r)/d; bb=fo/a
        w=L if bb==0 else (1-mp.e**(-bb*L))/bb
        W[i]=float(w); X[i]=float((1-w)/fi) if fi!=0 else np.inf
    return W,X
ratio=float(sys.argv[1]); a=float(sys.argv[2]); C=0.25
B=BC.Band(BC.N,ratio,a,C); m2=BC.N*BC.N; one=np.concatenate([np.ones(m2),np.zeros(m2)]); line=B2.line(ratio)
BC.coef=exact_coef
orig_splu=spla.splu
class Refined:
    def __init__(s,K):
        s.K=K.tocsc(); 
        r=1.0/np.maximum(np.abs(s.K).max(axis=1).toarray().ravel(),1e-300); s.r=r
        Ks=sp.diags(r).dot(s.K); c=1.0/np.maximum(np.abs(Ks).max(axis=0).toarray().ravel(),1e-300); s.c=c
        s.Ks=(Ks.dot(sp.diags(c))).tocsc(); s.lu=orig_splu(s.Ks)
    def solve(s,R):
        b=s.r*R; y=s.lu.solve(b)
        for it in range(8):
            res=b-s.Ks.dot(y); dy=s.lu.solve(res); y=y+dy
            if np.linalg.norm(dy)<1e-16*np.linalg.norm(y): break
        return s.c*y
def run(label):
    worst=0.0; resw=0.0
    for k in range(B.nc):
        v,res,q=A.step_ploc_w(B,k,one,A.step_points_a1(B,k)); worst=max(worst,float(np.abs(v-one).max())); resw=max(resw,res)
    print("%s：一様な場の像−1 の最大 %.3e（量÷線 %.2e）、連立の相対残差の最大 %.2e"%(label,worst,worst/line,resw),flush=True)
run("厳密な係数＋通常の LU")
spla.splu=lambda K: Refined(K)
A.spla.splu=spla.splu
run("厳密な係数＋行列の釣り合い＋反復の改良")
