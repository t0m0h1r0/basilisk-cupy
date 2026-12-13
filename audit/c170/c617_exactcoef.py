# #617：A の直し（coef_a1）後も「一様な場の像−1」が線を超える。原因が (a) 係数 W,X の精度か (b) 連立の解きの精度か：係数を mpmath（60 桁）で厳密に作って倍精度に丸めた物に差し替えて、同じ 1 段を解く。
import sys, numpy as np, time
sys.path.insert(0,"<A の head の木>")
import mpmath as mp
mp.mp.dps=60
from prototypes.mac_v3 import band_a1 as A, band_c1 as BC, band_c2 as B2
import warnings; warnings.simplefilter("ignore")
def exact_coef(m0,m1,Fin,Fout):
    W=np.empty(m0.size); X=np.empty(m0.size)
    for i in range(m0.size):
        a,b_,fi,fo=mp.mpf(float(m0[i])),mp.mpf(float(m1[i])),mp.mpf(float(Fin[i])),mp.mpf(float(Fout[i]))
        r=b_/a; d=r-1; L=mp.mpf(1) if d==0 else mp.log(r)/d
        bb=fo/a
        w=L if bb==0 else (1-mp.e**(-bb*L))/bb
        W[i]=float(w); X[i]=float((1-w)/fi) if fi!=0 else np.inf
    return W,X
ratio=float(sys.argv[1]); a=float(sys.argv[2]); C=0.25
B=BC.Band(BC.N,ratio,a,C); m2=BC.N*BC.N; one=np.concatenate([np.ones(m2),np.zeros(m2)])
line=B2.line(ratio)
orig=BC.coef
def run(label):
    worst=0.0
    for k in range(B.nc):
        v=A.step_ploc_w(B,k,one,A.step_points_a1(B,k))[0]
        worst=max(worst,float(np.abs(v-one).max()))
    print("%s：一様な場の像−1 の最大 %.3e（線 %.2e、量÷線 %.2e）"%(label,worst,line,worst/line),flush=True)
t=time.time()
run("band_c1.coef（head のまま：1 の桁落ちの形）")
BC.coef=exact_coef
run("厳密な係数（mpmath 60 桁→倍精度）")
print("秒",time.time()-t)
