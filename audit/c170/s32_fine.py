# B 7673677712：δ を固定した案 A（C の Pπ：定義から独立に実装）の、帯の位置 0（事象が刻みの境）・細かい刻み C=1/16…1/256 での次数。参照＝A1m（別の族）の一様 8192 と 16384（収束も見る）。D の質量の定義（面の質量＝隣のセルの平均）。
import numpy as np, sys, math
import s14_own_band_model as MM
_cm=MM.cellmass
def cm(rho,sh,which):
    if which=='v': return _cm(rho,sh,'v')
    v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
MM.cellmass=cm
import s24_ppi as P, s16_graded as G
rho=float(sys.argv[1]); ic=sys.argv[2]; n0=np.linalg.norm(G.init_g(ic,rho)[0])
def segs(t0,t1):
    ks=[float(x) for x in range(int(math.floor(t0))+1,int(math.floor(t1))+2) if t0+1e-12<x<t1-1e-12]
    pts=[t0]+ks+[t1]; return list(zip(pts[:-1],pts[1:]))
def rule(ta,tb,delta):
    ma,mb=G.mass4(rho,ta),G.mass4(rho,tb); sl=(mb-ma)/(tb-ta); t=ta; b=[ta]
    while t<tb-1e-15:
        m=ma+sl*(t-ta); w=np.full(m.shape,np.inf); up=sl>1e-30; dn=sl<-1e-30
        w[up]=delta*m[up]/sl[up]; w[dn]=(1-1/(1+delta))*m[dn]/(-sl[dn]); t=min(tb,t+float(w.min())); b.append(t)
    return b
def mkA(delta):
    def f(t0,t1):
        b=[t0]
        for (x,y) in segs(t0,t1): b+=rule(x,y,delta)[1:]
        return b
    return f
def refstate(n):
    g=P.init_a(ic,rho,0.0)
    for j in range(n): g=G.step(g,rho,j/n,(j+1)/n,1.0)
    return g
r8=refstate(8192); r16=refstate(16384)
print("rho %.0e ic %s 参照の収束（8192 対 16384）%.2e"%(rho,ic,np.linalg.norm(r16-r8)/n0),flush=True)
for name,mk in (("P(=端に入れるだけ)",lambda a,b:[a,b]),("案 A δ=1",mkA(1.0)),("案 A δ=1/2",mkA(0.5)),("案 A δ=1/4",mkA(0.25))):
    r=[];ns=[]
    for k in range(4,9):
        C=2.0**-k; g,n=P.run_pi(rho,ic,C,mk,0.0); r.append(np.linalg.norm(g-r16)/n0); ns.append(n)
    o=[math.log(r[i]/r[i+1])/math.log(2) for i in range(len(r)-1)]
    print(" %-16s 誤差(C=1/16..1/256) %s 解き %s 次数 %s"%(name,["%.2e"%x for x in r],["%.2f"%x for x in ns]," ".join("%.2f"%x for x in o)),flush=True)
