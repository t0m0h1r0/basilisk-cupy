"""D の T1 (ii)：(a)＋(N1) の解の上の (N2′) の（左辺−右辺）E を、自前の組み立て（s109）で：平均／中心の 2 通りで、側ごとに。D の E = θ²(θ/3 − h) と比べる。"""
import numpy as np, sympy as sp, sys
import s109_palpha_rank as Q
R=sp.Rational
def Eval(rl,rr,th,avg):
    Q.PIAVG=avg
    n,A,b=Q.build(rl,rr,th,'P11',1,True,True,True,0)
    An=np.array(A.tolist(),dtype=float); bn=np.array(b.tolist(),dtype=float).ravel()
    A0,b0=An[:-2],bn[:-2]; an2,bn2=An[-2:],bn[-2:]
    x0=np.linalg.lstsq(A0,b0,rcond=None)[0]; U,S,Vt=np.linalg.svd(A0); rk=int((S>1e-9).sum()); N0=Vt[rk:].T
    rng=np.random.default_rng(0); vals=[]
    for t in range(6):
        x=x0+np.dot(N0,rng.normal(0,1.0,N0.shape[1])); vals.append(np.dot(an2,x)-bn2)
    vals=np.array(vals); return vals.mean(0),vals.std(0)
if __name__=='__main__':
    H=Q.HVAL
    for (rl,rr,th) in ((1,10,R(1,4)),(1,1,R(1,2)),(1,10,R(3,4))):
        for avg in (True,False):
            m,s=Eval(rl,rr,th,avg)
            thl=th; thr=1-th
            Edl=float(thl**2*(thl/3-H[thl])); Edr=float(thr**2*(thr/3-H[thr]))
            print("θ_ℓ=%s ρ=(%s,%s) %s：私の (N2′) の左辺−右辺（左の相の側・右の相の側）= %.6f・%.6f（ばらつき %.1e・%.1e）｜D の E = θ²(θ/3−h)：%.6f・%.6f"%(th,rl,rr,"平均" if avg else "中心",m[0],m[1],s[0],s[1],Edl,Edr),flush=True)
