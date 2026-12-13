# D の順 181（#482 7675989403）の独立の確かめ：拘束つき（D u=0）・2 点の平均の歪対称の形の、生成子 A_c の積分の有界性と、MAG1/MAG2 の次数。
# C が自分で導いた：(M u)'=(K+½M')u−Gp、K 歪対称（u の空間）、u=Z y（Z：D の零空間）、M_Z y'=(K_Z−½M_Z')y、ĝ=S y（S=M_Z^{1/2}）、ĝ'=A_c ĝ、A_c=S^{-1}K_Z S^{-1}+½(S'S^{-1}−S^{-1}S')。
# 模型：C の s14（N=32・波数 4）、質量は D の定義（面の質量＝隣のセルの平均）。参照＝Radau（ĝ の形）。
import numpy as np, math, sys
import scipy.linalg as sla
from scipy.integrate import solve_ivp
import s14_own_band_model as MM
_cm=MM.cellmass
def cm(rho,sh,which):
    if which=='v': return _cm(rho,sh,'v')
    v=_cm(rho,sh,'v'); return 0.5*(v+np.roll(v,1))
MM.cellmass=cm
import s16_graded as G
N=MM.N; Z=MM.Z; DD=MM.DD
GX,GW=np.polynomial.legendre.leggauss(6)
class RingK:
    def __init__(s,rho,which): s.rho=rho; s.which=which; s._r={}
    def piece(s,j):
        if j not in s._r:
            ma=MM.cellmass(s.rho,float(j),s.which); mb=MM.cellmass(s.rho,float(j+1),s.which); Fo=MM.flux(ma,mb,1.0)
            Fi=np.roll(Fo,1); K=np.zeros((N,N)); idx=np.arange(N)
            K[idx,(idx-1)%N]+=0.5*Fi; K[idx,(idx+1)%N]+=-0.5*Fo
            s._r[j]=(ma,mb-ma,K)
        return s._r[j]
class Sys:
    def __init__(s,rho):
        s.ru=RingK(rho,'u'); s.rv=RingK(rho,'v'); s._pc={}
    def piece(s,j):
        if j not in s._pc:
            mau,dmu,Ku=s.ru.piece(j); mav,dmv,Kv=s.rv.piece(j)
            ma=np.concatenate([mau,mau,mav,mav]); dm=np.concatenate([dmu,dmu,dmv,dmv]); K=sla.block_diag(Ku,Ku,Kv,Kv)
            s._pc[j]=(ma,dm,np.matmul(Z.T,np.matmul(K,Z)),np.matmul(Z.T*dm[None,:],Z))      # M(j), M', K_Z, M_Z'
        return s._pc[j]
    def S(s,t,j):
        ma,dm,KZ,MZd=s.piece(j); m=ma+dm*(t-j); MZ=np.matmul(Z.T*m[None,:],Z)
        lam,Q=np.linalg.eigh(MZ); sq=np.sqrt(lam); return Q,sq,KZ,MZd
    def A(s,t,j):
        Q,sq,KZ,MZd=s.S(t,j)
        Si=np.matmul(Q/sq[None,:],Q.T)
        Dq=np.matmul(Q.T,np.matmul(MZd,Q)); Sp=np.matmul(Q,np.matmul(Dq/(sq[:,None]+sq[None,:]),Q.T))
        t1=np.matmul(Si,np.matmul(KZ,Si)); t2=np.matmul(Sp,Si)
        return t1+0.5*(t2-t2.T), t1, 0.5*(t2-t2.T)       # S'S^{-1}−S^{-1}S' = t2 − t2ᵀ（(S'S^{-1})ᵀ=S^{-1}S'）
    def Sat(s,t,j):
        Q,sq,_,_=s.S(t,j); return np.matmul(Q*sq[None,:],Q.T)
def panels(j,t0,t1,eps0=1e-6):
    pts={t0,t1}
    for k in range(0,40):
        d=eps0*4.0**k
        if d>1: break
        for p in (j+d,j+1-d):
            if t0<p<t1: pts.add(p)
    return sorted(pts)
def omega(R,j,t0,t1,stage,parts=False):
    P=panels(j,t0,t1); nz=Z.shape[1]; Om1=np.zeros((nz,nz)); Om2=np.zeros((nz,nz)); cum=np.zeros((nz,nz)); o1a=np.zeros((nz,nz)); o1b=np.zeros((nz,nz))
    for a,b in zip(P[:-1],P[1:]):
        h=b-a; ts=a+0.5*h*(GX+1); ws=0.5*h*GW
        As=[R.A(t,j) for t in ts]
        Pq=sum(w*x[0] for w,x in zip(ws,As)); o1a+=sum(w*x[1] for w,x in zip(ws,As)); o1b+=sum(w*x[2] for w,x in zip(ws,As))
        if stage>=2:
            for i,(t,w) in enumerate(zip(ts,ws)):
                hh=t-a; tin=a+0.5*hh*(GX+1); win=0.5*hh*GW
                Bt=cum+sum(wi*R.A(ti,j)[0] for ti,wi in zip(tin,win))
                Om2+=0.5*w*(np.matmul(As[i][0],Bt)-np.matmul(Bt,As[i][0]))
        Om1+=Pq; cum=cum+Pq
    if parts: return Om1,o1a,o1b
    return Om1 if stage==1 else Om1+Om2
def kinks_between(t0,t1):
    ks=[float(x) for x in range(int(math.floor(t0))+1,int(math.floor(t1))+2) if t0+1e-12<x<t1-1e-12]
    pts=[t0]+ks+[t1]; return list(zip(pts[:-1],pts[1:]))
def magnus_run(R,gh0,a,C,stage):
    g=gh0.copy(); K=int(round(1/C))
    for k in range(K):
        for (x,y) in kinks_between(a+k*C,a+(k+1)*C):
            j=int(math.floor(0.5*(x+y))); g=np.matmul(sla.expm(omega(R,j,x,y,stage)),g)
    return g
def reference(R,gh0,a):
    g=gh0.copy()
    for (x,y) in kinks_between(a,a+1.0):
        j=int(math.floor(0.5*(x+y)))
        sol=solve_ivp(lambda t,v: np.matmul(R.A(t,j)[0],v),(x,y),g,method='Radau',rtol=1e-12,atol=1e-15); g=sol.y[:,-1]
    return g
def init_state(R,rho,ic,a):
    g,m0=G.init_g(ic,rho); x0=g/np.sqrt(m0); y0=np.matmul(Z.T,x0)
    return np.matmul(R.Sat(a,int(math.floor(a+1e-12))),y0), np.linalg.norm(y0)
if __name__=="__main__":
    mode=sys.argv[1]; rho=float(sys.argv[2])
    R=Sys(rho)
    if mode=="bound":
        for rr in (1e2,1e3,1e4,1e6):
            R=Sys(rr)
            for C in (0.25,1/16):
                Om1,oa,ob=omega(R,0,0.0,C,1,parts=True)
                print("rho %.0e 区間 %.4f：‖Ω1‖F %.4f  ‖∫S⁻¹K_ZS⁻¹‖F %.4f  ‖∫回る項‖F %.4f"%(rr,C,np.linalg.norm(Om1),np.linalg.norm(oa),np.linalg.norm(ob)),flush=True)
    else:
        ic=sys.argv[3]; ph=[0.0] if sys.argv[4]=="0" else [k/7 for k in range(1,7)]; Cs=[1/4,1/16,1/64]
        for st in (1,2):
            errs=[[] for _ in Cs]
            for a in ph:
                gh0,n0=init_state(R,rho,ic,a); gr=reference(R,gh0,a)
                for q,C in enumerate(Cs): errs[q].append(np.linalg.norm(magnus_run(R,gh0,a,C,st)-gr)/n0)
            e=[math.sqrt(np.mean(np.square(x))) for x in errs]
            o=[math.log(e[i]/e[i+1])/math.log(Cs[i]/Cs[i+1]) for i in range(len(e)-1)]
            print("rho %.0e ic %s 位置 %s MAG%d：誤差 %s 次数 %s"%(rho,ic,sys.argv[4],st,["%.2e"%x for x in e],["%.2f"%x for x in o]),flush=True)
