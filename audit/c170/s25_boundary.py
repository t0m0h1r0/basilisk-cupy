# B 7671986421：(1) 帯の位置 1/4（事象がどの C でも刻みの境）で、形 P は 2 次か (2) 事象が境の少し前・後（刻みの幅の割合 f）で、事象の時刻を端に入れるだけで次数が戻るか。
# 形 Pπ は s24_ppi（D の 94.1・176.3 の文から C が実装）。質量は D の 178.1 と同じ（u の制御体積の質量＝両隣のセルの平均）。参照＝A1m 一様 4096（θ=1）、その位置で。
import numpy as np, sys, math
import s24_ppi as P, s16_graded as G, s14_own_band_model as MM
_cm=MM.cellmass
def cm(rho,sh,which):
    if which=='v': return _cm(rho,sh,'v')
    v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
MM.cellmass=cm
rho=float(sys.argv[1]); ic=sys.argv[2]
n0=np.linalg.norm(G.init_g(ic,rho)[0])
def segs(t0,t1):
    ks=[float(x) for x in range(int(math.floor(t0))+1,int(math.floor(t1))+2) if t0+1e-12<x<t1-1e-12]
    pts=[t0]+ks+[t1]; return list(zip(pts[:-1],pts[1:]))
def rule(ta,tb,delta):
    ma,mb=G.mass4(rho,ta),G.mass4(rho,tb); sl=(mb-ma)/(tb-ta); t=ta; b=[ta]
    while t<tb-1e-15:
        m=ma+sl*(t-ta); w=np.full(m.shape,np.inf); upm=sl>1e-30; dn=sl<-1e-30
        w[upm]=delta*m[upm]/sl[upm]; w[dn]=(1-1/(1+delta))*m[dn]/(-sl[dn]); t=min(tb,t+float(w.min())); b.append(t)
    return b
def mk(kind,delta=1.0):
    def f(t0,t1):
        if kind=="P": return [t0,t1]
        if kind=="ev": return [t0]+[s[1] for s in segs(t0,t1)]
        b=[t0]
        for (x,y) in segs(t0,t1): b+=rule(x,y,delta)[1:]
        return b
    return f
cache={}
def ref(a):
    k=round(a,12)
    if k not in cache:
        g=G.init_g(ic,rho)[0]; n=4096
        for j in range(n): g=G.step(g,rho,a+j/n,a+(j+1)/n,1.0)
        cache[k]=g
    return cache[k]
CS=(1/4,1/8,1/16,1/32)
def line(label,afun,kinds):
    for name,m in kinds:
        r=[];ns=[]
        for C in CS:
            a=afun(C); g,n=P.run_pi(rho,ic,C,m,a); r.append(np.linalg.norm(g-ref(a))/n0); ns.append(n)
        o=[math.log(r[i]/r[i+1])/math.log(2) for i in range(len(r)-1)]
        print(" %-22s %-14s 誤差 %s 解き/ステップ %s 次数 %s"%(label,name,["%.2e"%x for x in r],["%.2f"%x for x in ns]," ".join("%.2f"%x for x in o)),flush=True)
kinds=(("P",mk("P")),("事象を端に入れるだけ",mk("ev")),("案 A δ=1",mk("A",1.0)))
print("rho %.0e ic %s"%(rho,ic),flush=True)
line("a=0（事象＝境）",lambda C:0.0,kinds)
line("a=1/4（事象＝境）",lambda C:0.25,kinds)
for f in (-0.25,-0.05,0.05,0.25):
    line("事象が境から %+.2f 刻み"%f,(lambda f: (lambda C:(f*C)%1.0))(f),kinds)
