# E 7771525376：係数 −19.7（C）対 −39（E）：縮む相の始めの長さ L₀（C：0.63h＝f=0.37・実際の通過：先の要素は L₀=h から縮み始める）の依存
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
src=open('s144_grown_deposit.py').read().split("for rr in (1,1000):")[0]
src=src.replace("jc=N//4;","jc=JC;").replace("X2_0=0.5+0.3*h","X2_0=0.5+0.02*h")
ns={}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile("JC=0\n"+src,'s144z','exec'),ns)
trial=ns['trial']; d2=ns['d2u0']
N=32; h=1.0/N; xc=0.25; ns['JC']=int(round(xc*N))
print("N=32・r=1000・δ=h³・x_c=0.25：δw_a/(h^3.5 u″) の L₀/h 依存（f=1−L₀/h）")
res=[]
for L0h in (0.95,0.8,0.63,0.5,0.35):
    f=1.0-L0h
    o=trial(N,1000,f=f,delta=h**3)
    v=o['dwa']/h**3.5/d2(xc); res.append((L0h,v)); print("  L₀/h=%.2f：%+.1f"%(L0h,v),flush=True)
a=np.array(res); k=np.polyfit(np.log(a[:,0]),np.log(np.abs(a[:,1])),1)[0]
print("べき指数（|係数|∝(L₀/h)^p）p≈%.2f"%k)
