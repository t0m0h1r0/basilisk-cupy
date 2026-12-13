# C の独立の実装：層の模型（静止・線形・周期・界面 2 つ・界面が格子にそろう）。法線の流束 U を節点（面＋界面）の値から相ごとに多項式で再構築、
# 接線 V=-U'/k、質量の内積(ρ 重み L2)での Galerkin 射影。D の台本は見ていない。
import numpy as np
from numpy.polynomial.legendre import leggauss
G,GW=leggauss(14)
def build(N,x1,x2,s,use_iface=True):
    xs=[f/N for f in range(N)]
    pos=sorted(set([round(v,15) for v in xs]+([x1,x2] if use_iface else [])))
    pos=np.array(pos); M=len(pos)
    return pos,M
def phase_of(m,x1,x2): return 1 if (x1<m<x2) else 0      # 1: heavy(r) inside [x1,x2]
def stencils(pos,x1,x2,s,use_iface):
    M=len(pos); sten={}
    # unwrapped region lists: heavy region [x1,x2], light region [x2,x1+1]
    def region(lo,hi):
        lst=[]
        for j in range(M):
            for sh in (0,1):
                p=pos[j]+sh
                if lo-1e-14<=p<=hi+1e-14: lst.append((p,j))
        lst.sort(); return lst
    if use_iface:
        regs={1:region(x1,x2),0:region(x2,x1+1)}
    else:
        regs={1:region(-1,2),0:region(-1,2)}
    return regs
def basis_on_interval(a,b,ph,regs,s):
    lst=regs[ph]; ps=np.array([p for p,_ in lst]); ids=[j for _,j in lst]
    # interval [a,b] lies inside region; find index i with ps[i]<=a+eps and ps[i+1]>=b-eps
    i=int(np.searchsorted(ps,0.5*(a+b)))-1
    i=max(0,min(i,len(ps)-2)); lo=i-(s-1)//2 if s%2==0 else i-(s-1)//2
    lo=i-(s//2-1); lo=max(0,min(lo,len(ps)-s)); sel=list(range(lo,lo+s))
    return ps[sel],[ids[k] for k in sel]
def lagr(xn,x):
    L=np.ones((len(xn),len(x))); dL=np.zeros_like(L)
    for k in range(len(xn)):
        for m in range(len(xn)):
            if m!=k: L[k]*= (x-xn[m])/(xn[k]-xn[m])
    for k in range(len(xn)):
        for m in range(len(xn)):
            if m==k: continue
            t=np.ones_like(x)/(xn[k]-xn[m])
            for l in range(len(xn)):
                if l!=k and l!=m: t=t*(x-xn[l])/(xn[k]-xn[l])
            dL[k]+=t
    return L,dL
def run(N,r,s,x1,x2,k=3.0,use_iface=True,ret_cov=False,xform=False):
    pos,M=build(N,x1,x2,s,use_iface); regs=stencils(pos,x1,x2,s,use_iface)
    def Uex(x):
        xm=np.mod(x,1.0)
        gA=np.where((xm>x1)&(xm<x2),np.sin(np.pi*(xm-x1)/(x2-x1)),0.0)
        w=1-(x2-x1); u=np.where(xm>=x2,xm-x2,xm+1-x2)
        gB=np.where((xm<=x1)|(xm>=x2),np.sin(np.pi*u/w),0.0)
        return np.sin(2*np.pi*x+0.4)+0.3*(gA+0.5*gB)
    def dUex(x,e=1e-6): 
        # analytic derivative per phase via complex-free central diff on smooth side (use one-sided away from kinks): use tiny step with phase-consistent evaluation
        return None
    def Uex_d(x):
        xm=np.mod(x,1.0)
        dA=np.where((xm>x1)&(xm<x2),np.pi/(x2-x1)*np.cos(np.pi*(xm-x1)/(x2-x1)),0.0)
        w=1-(x2-x1); u=np.where(xm>=x2,xm-x2,xm+1-x2)
        dB=np.where((xm<=x1)|(xm>=x2),np.pi/w*np.cos(np.pi*u/w),0.0)
        return 2*np.pi*np.cos(2*np.pi*x+0.4)+0.3*(dA+0.5*dB)
    # intervals
    pts=np.concatenate([pos,[pos[0]+1]])
    A=np.zeros((M,M)); b=np.zeros(M); parts=[]
    for q in range(M):
        a,bb=pts[q],pts[q+1]; m=0.5*(a+bb); mm=np.mod(m,1)
        ph=phase_of(mm,x1,x2); rho=r if ph else 1.0
        if use_iface and ph==0 and mm<x1: a,bb=a+1,bb+1
        xn,ids=basis_on_interval(a,bb,ph,regs,s)
        x=0.5*(bb-a)*G+0.5*(bb+a); w=0.5*(bb-a)*GW*rho
        L,dL=lagr(xn,x)
        ex=Uex(x); dex=Uex_d(x)
        for p,ip in enumerate(ids):
            b[ip]+=np.sum(w*(ex*L[p]+dex*dL[p]/k**2))
            for pp,jp in enumerate(ids):
                A[ip,jp]+=np.sum(w*(L[p]*L[pp]+dL[p]*dL[pp]/k**2))
        parts.append((a,bb,ph,xn,ids,rho))
    if xform:
        T=np.eye(M); hh=1.0/N
        for xi in (x1,x2):
            j=int(np.argmin(np.abs(pos-xi))); d=np.abs(pos-xi); d[j]=9; i=int(np.argmin(d)); delta=pos[j]-pos[i]
            if abs(delta)<0.5*hh:
                T[j,i]=1.0; T[j,j]=delta/hh
        d2=1/np.sqrt(np.diag(np.matmul(np.matmul(T.T,A),T)))
        A2=np.matmul(np.matmul(T.T,A),T)*d2[:,None]*d2[None,:]; b2=np.matmul(T.T,b)*d2
        U=np.matmul(T,np.linalg.solve(A2,b2)*d2)
    else:
        U=np.linalg.solve(A,b)
    err2=0.0; e_inf={}
    for (a,bb,ph,xn,ids,rho) in parts:
        x=0.5*(bb-a)*G+0.5*(bb+a); w=0.5*(bb-a)*GW*rho
        L,dL=lagr(xn,x); Uh=sum(U[j]*L[p] for p,j in enumerate(ids)); dUh=sum(U[j]*dL[p] for p,j in enumerate(ids))
        eU=Uex(x)-Uh; eV=-(Uex_d(x)-dUh)/k
        err2+=np.sum(w*(eU**2+eV**2))
        dist=np.min(np.abs(np.mod(x[:,None]-np.array([x1,x2])[None,:]+0.5,1)-0.5),axis=1)
        far=dist>1/8
        for key,mask in (("far",far),("near",~far)):
            if mask.any():
                e_inf[(ph,key,'U')]=max(e_inf.get((ph,key,'U'),0),np.abs(eU[mask]).max())
                e_inf[(ph,key,'V')]=max(e_inf.get((ph,key,'V'),0),np.abs(eV[mask]).max())
    out=np.sqrt(err2)
    Ui=Uex(pos); e2i=0.0
    for (a,bb,ph,xn,ids,rho) in parts:
        x=0.5*(bb-a)*G+0.5*(bb+a); w=0.5*(bb-a)*GW*rho
        L,dL=lagr(xn,x); Uh=sum(Ui[j]*L[p] for p,j in enumerate(ids)); dUh=sum(Ui[j]*dL[p] for p,j in enumerate(ids))
        e2i+=np.sum(w*((Uex(x)-Uh)**2+((Uex_d(x)-dUh)/k)**2))
    e_inf['interp_energy']=np.sqrt(e2i)
    if ret_cov: return out,e_inf,A,parts
    return out,e_inf
if __name__=="__main__":
    x1,x2=0.3137,0.7071
    for s in (4,6):
        for r in (10,1e3,1e-3):
            e=[run(N,r,s,x1,x2)[0] for N in (32,64,128)]
            print("s",s,"r",r,"energy err",["%.2e"%v for v in e],"slopes",["%.2f"%np.log2(e[i]/e[i+1]) for i in range(2)])
