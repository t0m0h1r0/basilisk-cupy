# 一般の目標 u*（発散 0 でない）の射影：離散の射影 u_h と、細かい参照 u_ref の差のエネルギー誤差が、密度比にどう依るか
import numpy as np, s11_layer_galerkin as S
G,GW=S.G,S.GW
x1,x2=0.3137,0.7071
def Ustar(x): return np.cos(2*np.pi*x+0.3)+0.5*np.sin(6*np.pi*x)
def Vstar(x): return np.sin(4*np.pi*x+0.1)+0.3*np.cos(2*np.pi*x)
def solve(N,r,s,k=3.0):
    pos,M=S.build(N,x1,x2,s,True); regs=S.stencils(pos,x1,x2,s,True)
    pts=np.concatenate([pos,[pos[0]+1]]); A=np.zeros((M,M)); b=np.zeros(M); parts=[]
    for q in range(M):
        a,bb=pts[q],pts[q+1]; mm=np.mod(0.5*(a+bb),1); ph=S.phase_of(mm,x1,x2); rho=r if ph else 1.0
        if ph==0 and mm<x1: a,bb=a+1,bb+1
        xn,ids=S.basis_on_interval(a,bb,ph,regs,s)
        x=0.5*(bb-a)*G+0.5*(bb+a); w=0.5*(bb-a)*GW*rho; L,dL=S.lagr(xn,x)
        for p,ip in enumerate(ids):
            b[ip]+=np.sum(w*(Ustar(x)*L[p]-Vstar(x)*dL[p]/k))
            for pp,jp in enumerate(ids): A[ip,jp]+=np.sum(w*(L[p]*L[pp]+dL[p]*dL[pp]/k**2))
        parts.append((a,bb,ph,xn,ids,rho))
    U=np.linalg.solve(A,b); return U,parts,k
def field(U,parts,k,x):   # evaluate (U_h,V_h) at points x (unwrapped consistent with parts)
    xm=np.mod(x,1.0); out=np.zeros((2,len(x)))
    for (a,bb,ph,xn,ids,rho) in parts:
        sh=0.0
        if (bb-a)>0:
            # parts may be shifted by +1 : map x into [a,bb] by trying shifts
            for sh_ in (0.0,1.0):
                m=(x+sh_>=a-1e-15)&(x+sh_<=bb+1e-15)
                if m.any():
                    L,dL=S.lagr(xn,x[m]+sh_); out[0,m]=sum(U[j]*L[p] for p,j in enumerate(ids)); out[1,m]=-sum(U[j]*dL[p] for p,j in enumerate(ids))/k
    return out
def err(Uc,pc,Ur,pr,k,r):
    e2=0.0; n2=0.0
    for (a,bb,ph,xn,ids,rho) in pc:
        x=0.5*(bb-a)*G+0.5*(bb+a); w=0.5*(bb-a)*GW*rho
        xs=x-(1.0 if (ph==0 and np.mod(0.5*(a+bb),1)<x1 and a>=1-1e-12) else 0.0)
        fc=field(Uc,pc,k,xs); fr=field(Ur,pr,k,xs)
        e2+=np.sum(w*((fc[0]-fr[0])**2+(fc[1]-fr[1])**2)); n2+=np.sum(w*(fr[0]**2+fr[1]**2))
    return np.sqrt(e2),np.sqrt(n2)
for r in (1,1e2,1e4):
    Ur,pr,k=solve(192,r,8)
    row=[]
    for N in (24,48,96):
        Uc,pc,_=solve(N,r,6); e,n=err(Uc,pc,Ur,pr,k,r); row.append(e/n)
    print("r %.0e relative energy err (s=6, N=24,48,96):"%r,["%.2e"%v for v in row],"slopes",["%.2f"%np.log2(row[i]/row[i+1]) for i in range(2)])
