# 形 Pπ（s24_ppi：定義から C が実装）で、事象が境にある配置（a=0）と位相 k/7 の配置の、案 A の型の次数。参照＝A1m 一様 4096（θ=1：提供側、別の実装）
import numpy as np, sys, math
import s24_ppi as P, s16_graded as G, s14_own_band_model as MM
if len(sys.argv)>4 and sys.argv[4]=="avg":      # D の 178.1 と同じ：u の制御体積の質量＝両隣のセルの質量の平均（折れは整数の τ だけ）
    _cm=MM.cellmass
    def cm(rho,sh,which):
        if which=='v': return _cm(rho,sh,'v')
        v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
    MM.cellmass=cm
rho=float(sys.argv[1]); ic=sys.argv[2]; wt=sys.argv[3]
n0=np.linalg.norm(G.init_g(ic,rho)[0])
def segs(t0,t1):   # 質量の折れ：v の制御体積は整数の τ、u の制御体積は半整数の τ（0.5 刻みの全て）
    ks=[float(x) for x in range(int(math.floor(t0))+1,int(math.floor(t1))+2) if t0+1e-12<x<t1-1e-12]
    pts=[t0]+ks+[t1]; return list(zip(pts[:-1],pts[1:]))
def rule(ta,tb,delta):
    ma,mb=G.mass4(rho,ta),G.mass4(rho,tb); sl=(mb-ma)/(tb-ta); t=ta; b=[ta]
    while t<tb-1e-15:
        m=ma+sl*(t-ta); w=np.full(m.shape,np.inf); upm=sl>1e-30; dn=sl<-1e-30
        w[upm]=delta*m[upm]/sl[upm]; w[dn]=(1-1/(1+delta))*m[dn]/(-sl[dn]); t=min(tb,t+float(w.min())); b.append(t)
    return b
def mk(kind,delta=1.0,q=1):
    def f(t0,t1):
        if kind=="P": return [t0,t1]
        if kind=="eq": return [t0+(t1-t0)*j/q for j in range(q+1)]
        if kind=="ev": return [t0]+[s[1] for s in segs(t0,t1)]
        b=[t0]
        for (x,y) in segs(t0,t1): b+=rule(x,y,delta)[1:]
        return b
    return f
phases_all={"k/7":[k/7 for k in range(1,7)]} if len(sys.argv)>5 else {"a=0":[0.0],"k/7":[k/7 for k in range(1,7)]}
refs={}
def ref(a):
    if a not in refs: refs[a]=G.step  # placeholder
    return refs[a]
def refstate(a):
    g,_=G.init_g(ic,rho); n=4096; C=1/n
    for k in range(n): g=G.step(g,rho,a+k*C,a+(k+1)*C,1.0)
    return g
R={}
CS=tuple(2.0**-k for k in range(2,int(sys.argv[5])+1)) if len(sys.argv)>5 else (1/4,1/8,1/16)
for lab,ph in phases_all.items():
    for a in ph: R[a]=refstate(a)
print("rho %.0e ic %s 入る値の重み %s"%(rho,ic,wt),flush=True)
for lab,ph in phases_all.items():
    for name,m in (("P(q=1)",mk("P")),("等分 8",mk("eq",q=8)),("事象を端に入れるだけ",mk("ev")),("案 A δ=1",mk("A",1.0)),("案 A δ=1/2",mk("A",0.5)),("案 A δ=1/4",mk("A",0.25)),("案 A δ=1/8",mk("A",0.125))):
        r=[];ns=[]
        for C in CS:
            es=[];nn=[]
            for a in ph:
                g,n=P.run_pi(rho,ic,C,m,a,wt); es.append(np.linalg.norm(g-R[a])/n0); nn.append(n)
            r.append(math.sqrt(np.mean(np.square(es)))); ns.append(np.mean(nn))
        o=[math.log(r[i]/r[i+1])/math.log(2) for i in range(len(r)-1)]
        print(" %-6s %-16s 誤差 %s 解き/ステップ %s 次数 %s"%(lab,name,["%.2e"%x for x in r],["%.2f"%x for x in ns]," ".join("%.2f"%x for x in o)),flush=True)
