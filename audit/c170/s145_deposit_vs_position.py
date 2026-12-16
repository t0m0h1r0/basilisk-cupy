# P1：交差ごとの押し込み δw_a（界面の点の値）が、交差の位置 x_c の滑らかな関数か（→ 溜まりが回数に比例＝コヒーレント）・符号が揃うか
import numpy as np, sys, io, contextlib, re
sys.path.insert(0,'.')
src=open('s144_grown_deposit.py').read().split("for rr in (1,1000):")[0]
src=src.replace("jc=N//4;","jc=JC;")
ns={}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile("JC=0\n"+src,'s144x','exec'),ns)
trial=ns['trial']; u0=ns['u0']; d2u0=ns['d2u0']
def du0(x): return 2*np.pi*np.cos(2*np.pi*x)-2*np.pi*np.sin(4*np.pi*x+0.3)
N=64; h=1.0/N; rr=1000
print("N=%d r=%d δ=h³：交差の位置 x_c ごとの δw_a/h^{3.5}・u′・u″"%(N,rr))
rows=[]
for jc in range(4,N-14,6):    # X2 (=0.5+0.3h を超えない範囲：x_c<0.45)
    ns['JC']=jc
    o=trial(N,rr,delta=h**3)
    xc=jc*h
    rows.append((xc,o['dwa']/h**3.5,du0(xc),d2u0(xc),o['cu']/h))
    print("  x_c=%.3f δw_a/h^3.5=%+.1f  c/h=%+.3f  u′=%+.2f u″=%+.1f"%(xc,o['dwa']/h**3.5,o['cu']/h,du0(xc),d2u0(xc)),flush=True)
r=np.array(rows)
print("符号の揃い：正 %d・負 %d／δw_a の平均 %.1f・絶対値の平均 %.1f（平均/絶対平均＝コヒーレントさ）"%((r[:,1]>0).sum(),(r[:,1]<0).sum(),r[:,1].mean(),np.abs(r[:,1]).mean()))
for name,k in (("u′",2),("u″",3)):
    print("  相関係数 corr(δw_a, %s)=%+.2f"%(name,np.corrcoef(r[:,1],r[:,k])[0,1]))
