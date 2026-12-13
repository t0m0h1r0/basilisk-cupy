# D の順 179（#482 7674792057）の独立の確かめ：拘束なし・2 点の平均の歪対称の生成子（C が自分で導いた：g=√m u、A[i,i-1]=½Fin_i/√(m_i m_{i-1})、A[i,i+1]=−½Fout_i/√(m_i m_{i+1})）
# の、時間について厳密な積分の指数（MAG1：exp(∫A)、MAG2：exp(∫A + ½∫[A(s),∫_0^s A])）。参照＝scipy の Radau（別の族）で g'=A(t)g を細かく。C の模型の u の環（N=32、質量は D の定義：面の質量＝隣のセルの平均）。
import numpy as np, math, sys
import scipy.linalg as sla
from scipy.integrate import solve_ivp
import s14_own_band_model as MM
_cm=MM.cellmass
def cm(rho,sh,which):
    if which=='v': return _cm(rho,sh,'v')
    v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
MM.cellmass=cm
N=MM.N
GX,GW=np.polynomial.legendre.leggauss(6)
class Ring:
    def __init__(s,rho): s.rho=rho; s._r={}
    def m0(s,t): return MM.cellmass(s.rho,t,'u')
    def rates(s,j):
        if j not in s._r:
            ma,mb=s.m0(float(j)),s.m0(float(j+1)); s._r[j]=(ma,mb-ma,MM.flux(ma,mb,1.0))
        return s._r[j]
    def A(s,t,j):
        ma,dm,Fo=s.rates(j); m=ma+dm*(t-j)
        Fi=np.roll(Fo,1)
        up=np.roll(m,1); dn=np.roll(m,-1)
        a_lo=0.5*Fi/np.sqrt(m*up)            # A[i,i-1]
        a_hi=-0.5*Fo/np.sqrt(m*dn)           # A[i,i+1]
        M=np.zeros((N,N)); idx=np.arange(N)
        M[idx,(idx-1)%N]+=a_lo; M[idx,(idx+1)%N]+=a_hi
        return M
def panels(j,t0,t1,eps0=1e-8):
    pts={t0,t1}
    for k in range(0,40):
        d=eps0*4.0**k
        if d>1: break
        for p in (j+d,j+1-d):
            if t0<p<t1: pts.add(p)
    return sorted(pts)
def omega(R,j,t0,t1,stage):
    P=panels(j,t0,t1); Om1=np.zeros((N,N)); Om2=np.zeros((N,N)); cum=np.zeros((N,N))
    for a,b in zip(P[:-1],P[1:]):
        h=b-a; ts=a+0.5*h*(GX+1); ws=0.5*h*GW
        As=[R.A(t,j) for t in ts]
        Pq=sum(w*M for w,M in zip(ws,As))
        if stage>=2:
            for i,(t,w) in enumerate(zip(ts,ws)):
                # B(t)=cum+∫_a^t A（内側のガウス）
                hh=t-a; tin=a+0.5*hh*(GX+1); win=0.5*hh*GW
                Bt=cum+sum(wi*R.A(ti,j) for ti,wi in zip(tin,win))
                Om2+=0.5*w*(np.matmul(As[i],Bt)-np.matmul(Bt,As[i]))
        Om1+=Pq; cum=cum+Pq
    return Om1 if stage==1 else Om1+Om2
def kinks_between(t0,t1):
    ks=[float(x) for x in range(int(math.floor(t0))+1,int(math.floor(t1))+2) if t0+1e-12<x<t1-1e-12]
    pts=[t0]+ks+[t1]; return list(zip(pts[:-1],pts[1:]))
def magnus_run(rho,g0,a,C,stage):
    R=Ring(rho); g=g0.copy(); K=int(round(1/C))
    for k in range(K):
        for (x,y) in kinks_between(a+k*C,a+(k+1)*C):
            j=int(math.floor(0.5*(x+y)))
            g=np.matmul(sla.expm(omega(R,j,x,y,stage)),g)
    return g
def reference(rho,g0,a):
    R=Ring(rho); g=g0.copy()
    for (x,y) in kinks_between(a,a+1.0):
        j=int(math.floor(0.5*(x+y)))
        sol=solve_ivp(lambda t,v: np.matmul(R.A(t,j),v),(x,y),g,method='Radau',rtol=1e-12,atol=1e-15)
        g=sol.y[:,-1]
    return g
def init_u(ic):
    psi=np.sin(2*math.pi*np.arange(N)*MM.h)+0.3*np.cos(4*math.pi*np.arange(N)*MM.h) if ic=='S' else np.zeros(N)
    if ic!='S': psi[(3*N)//8+1]=1.0
    return psi
if __name__=="__main__":
    rho=float(sys.argv[1]); ic=sys.argv[2]; phases=[0.0] if sys.argv[3]=="0" else [k/7 for k in range(1,7)]
    Cs=[1/4,1/16,1/64] if len(sys.argv)<=4 else [1/4,1/8,1/16,1/32,1/64]
    psi=init_u(ic); R0=Ring(rho)
    res={}
    for st in (1,2):
        errs=[[] for _ in Cs]
        for a in phases:
            m0=R0.m0(a); g0=np.sqrt(m0)*psi; n0=np.linalg.norm(g0)
            gr=reference(rho,g0,a)
            for ic_,C in enumerate(Cs): errs[ic_].append(np.linalg.norm(magnus_run(rho,g0,a,C,st)-gr)/n0)
        e=[math.sqrt(np.mean(np.square(x))) for x in errs]
        o=[math.log(e[i]/e[i+1])/math.log(Cs[i]/Cs[i+1]) for i in range(len(e)-1)]
        print("rho %.0e ic %s 位置 %s MAG%d：誤差 %s 次数 %s"%(rho,ic,sys.argv[3],st,["%.2e"%x for x in e],["%.2f"%x for x in o]),flush=True)
