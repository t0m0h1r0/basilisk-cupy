# D の順 177 段 3 の独立の確かめ：帯の位置 a=k/7（事象＝質量の折れ＝整数の τ が、ステップの途中に来る）で、案 A の型の次数。
# C の A1m 形（定理 172-1 の形、拘束つきガラーキン）、帯の位置は τ を a だけずらして 1 セル進める（τ∈[a,a+1]）。参照は一様 n=4096（小区間なし）。
import numpy as np, sys, math
import s16_graded as G, s14_own_band_model as M
if len(sys.argv)>4 and sys.argv[4]=="avg":      # D の 178.1 と同じ：u の制御体積の質量＝両隣のセルの質量の平均
    _cm=M.cellmass
    def cm(rho,sh,which):
        if which=='v': return _cm(rho,sh,'v')
        v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
    M.cellmass=cm
rho=float(sys.argv[1]); ic=sys.argv[2]; th=float(sys.argv[3]); BOX=not(len(sys.argv)>4 and sys.argv[4]=='avg')
n0=np.linalg.norm(G.init_g(ic,rho)[0])
def segs(t0,t1):   # 質量の折れ：v の制御体積は整数の τ、u の制御体積は半整数の τ（0.5 刻みの全て）
    ks=[x/2.0 for x in range(int(math.floor(2*t0))+1,int(math.floor(2*t1))+2) if t0+1e-12<x/2.0<t1-1e-12 and (BOX or x%2==0)]
    pts=[t0]+ks+[t1]; return list(zip(pts[:-1],pts[1:]))
def rule(ta,tb,delta):
    ma,mb=G.mass4(rho,ta),G.mass4(rho,tb); sl=(mb-ma)/(tb-ta); t=ta; b=[ta]
    while t<tb-1e-15:
        m=ma+sl*(t-ta); w=np.full(m.shape,np.inf); up=sl>1e-30; dn=sl<-1e-30
        w[up]=delta*m[up]/sl[up]; w[dn]=(1-1/(1+delta))*m[dn]/(-sl[dn])
        t=min(tb,t+float(w.min())); b.append(t)
    return b
def march(a,C,kind,delta=1.0,q=1):
    g0,m00=G.init_g(ic,rho); g=np.sqrt(G.mass4(rho,a))*(g0/np.sqrt(m00)); n=0; K=int(round(1/C))
    for k in range(K):
        t0,t1=a+k*C,a+(k+1)*C; bps=[t0]
        if kind=="P": bps=[t0,t1]
        elif kind=="eq": bps=[t0+(t1-t0)*j/q for j in range(q+1)]
        elif kind=="ev": bps=[t0]+[s[1] for s in segs(t0,t1)]
        elif kind=="A":
            bps=[t0]
            for (x,y) in segs(t0,t1): bps+=rule(x,y,delta)[1:]
        for x,y in zip(bps[:-1],bps[1:]): g=G.step(g,rho,x,y,th); n+=1
    return g,n/K
phases=[k/7 for k in range(1,7)]
refs={a:march(a,1/4096,"P")[0] for a in phases}
def err(C,kind,**kw):
    es=[];ns=[]
    for a in phases:
        g,n=march(a,C,kind,**kw); es.append(np.linalg.norm(g-refs[a])/n0); ns.append(n)
    return math.sqrt(np.mean(np.square(es))),np.mean(ns)
print("rho %.0e ic %s theta %d：位置 k/7 の 6 つの 2 乗平均（参照：一様 4096）"%(rho,ic,th),flush=True)
for name,kind,kw in (("P（1 解き）","P",{}),("等分 8","eq",{"q":8}),("事象を端に入れるだけ","ev",{}),("案 A δ=1","A",{"delta":1.0}),("案 A δ=1/2","A",{"delta":0.5})):
    r=[err(C,kind,**kw) for C in (1/4,1/8,1/16)]
    o=[math.log(r[i][0]/r[i+1][0])/math.log(2) for i in (0,1)]
    print(" %-14s 誤差 %s  解き/ステップ %s  次数(1/4→1/8,1/8→1/16) %.2f %.2f"%(name,["%.2e"%x[0] for x in r],["%.2f"%x[1] for x in r],o[0],o[1]),flush=True)
