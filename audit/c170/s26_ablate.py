# 切り分け：Pπ の「局所の閉じた解」の係数 L=ln(r)/(r-1)（質量が小区間で線形に変わる事を厳密に使う）を、凍結（L=1）または中点（L=2/(1+r)）に替えて、案 A の次数が保たれるか
import numpy as np, sys, math
import s24_ppi as P, s16_graded as G, s14_own_band_model as MM
_cm=MM.cellmass
def cm(rho,sh,which):
    if which=='v': return _cm(rho,sh,'v')
    v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
MM.cellmass=cm
rho=1e3; ic=sys.argv[1]; mode=sys.argv[2]
orig=P.Lq
if mode=="frozen": P.Lq=lambda m0,m1: np.ones_like(m0)
elif mode=="mid": P.Lq=lambda m0,m1: 2.0/(1.0+m1/m0)
n0=np.linalg.norm(G.init_g(ic,rho)[0])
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
        for j in range(n): g=G.step(g,rho,a+j/n,a+(j+1)/n,1.0)
        cache[a]=g
    return cache[a]
print("ic %s L の形 %s"%(ic,mode))
for lab,ph in (("a=0",[0.0]),("k/7",[k/7 for k in range(1,7)])):
    for d in (1.0,0.25):
        r=[];ns=[]
        for C in (1/4,1/8,1/16,1/32):
            es=[];nn=[]
            for a in ph:
                g,n=P.run_pi(rho,ic,C,mkA(d),a); es.append(np.linalg.norm(g-ref(a))/n0); nn.append(n)
            r.append(math.sqrt(np.mean(np.square(es)))); ns.append(np.mean(nn))
        o=[math.log(r[i]/r[i+1])/math.log(2) for i in range(3)]
        print(" %-4s 案 A δ=%.2f 誤差 %s 解き %s 次数 %s"%(lab,d,["%.2e"%x for x in r],["%.1f"%x for x in ns]," ".join("%.2f"%x for x in o)),flush=True)
