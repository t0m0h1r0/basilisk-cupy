# E 7771525376：δw_a/(h^{3.5}u″) の係数の定義の確認：C（−19.7）と E（−39）の差が、初期値の入れ方（C の規則 m=u+L²u″/48 か、補間 m=u か）で説明できるか
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
src=open('s144_grown_deposit.py').read().split("for rr in (1,1000):")[0]
src=src.replace("jc=N//4;","jc=JC;").replace("w[mid]+=Ls[mid]**2/48*d2u0(xs[mid])","w[mid]+=INITC*Ls[mid]**2/48*d2u0(xs[mid])")
ns={}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile("JC=0\nINITC=1.0\n"+src,'s144y','exec'),ns)
trial=ns['trial']; d2=ns['d2u0']
for N in (32,64,128):
    h=1.0/N
    for initc,name in ((1.0,"C の規則 m=u+L²u″/48"),(0.0,"補間 m=u")):
        ns['INITC']=initc; out=[]
        for xc in (0.0625,0.25,0.4375):
            ns['JC']=int(round(xc*N)); o=trial(N,1000,delta=h**3)
            out.append(o['dwa']/h**3.5/d2(xc))
        print("N=%d %s：δw_a/(h^3.5·u″)＝%s"%(N,name," ".join("%+.1f"%v for v in out)),flush=True)
