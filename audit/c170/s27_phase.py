import numpy as np, sys, math
import s14_own_band_model as MM
_cm=MM.cellmass
def cm(rho,sh,which):
    if which=='v': return _cm(rho,sh,'v')
    v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
MM.cellmass=cm
import s27_skew_pi as S, s24_ppi as P, s16_graded as G
rho=1e3; ic=sys.argv[1]; n0=np.linalg.norm(G.init_g(ic,rho)[0])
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
cache={}
def ref(a):
    if a not in cache:
        g=P.init_a(ic,rho,a); n=4096
        for j in range(n): g=G.step(g,rho,a+j/n,a+(j+1)/n,0.0)
        cache[a]=g
    return cache[a]
print("歪対称（平均）の局所の閉じた解の版 ic %s：参照 A1m θ=0 一様 4096"%ic)
for lab,ph in (("a=0",[0.0]),("k/7",[k/7 for k in range(1,7)])):
    for name,mk in (("P",lambda t0,t1:[t0,t1]),("等分 8",lambda t0,t1:[t0+(t1-t0)*j/8 for j in range(9)]),("案 A δ=1",mkA(1.0)),("案 A δ=1/4",mkA(0.25))):
        r=[];ns=[]
        for C in (1/4,1/8,1/16,1/32):
            es=[];nn=[]
            for a in ph:
                g,n=S.run_skew(rho,ic,C,mk,a); es.append(np.linalg.norm(g-ref(a))/n0); nn.append(n)
            r.append(math.sqrt(np.mean(np.square(es)))); ns.append(np.mean(nn))
        o=[math.log(r[i]/r[i+1])/math.log(2) for i in range(3)]
        print(" %-4s %-10s 誤差 %s 解き %s 次数 %s"%(lab,name,["%.2e"%x for x in r],["%.1f"%x for x in ns]," ".join("%.2f"%x for x in o)),flush=True)
