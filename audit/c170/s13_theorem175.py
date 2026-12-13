# 定理 175-1 の証明の連鎖（段 1〜3, 6）の独立の数値確認。仮定 (H1)〜(H4) を満たす任意の対称な局所 H_nn で、
#  w^T e_U = -[ sum_g c_g U(x_g) + T(U) ],  T(U)= int rho (I_h U - U),  c=w - r_hat,  w=H 1
import numpy as np
from numpy.polynomial.legendre import leggauss
GX,GW=leggauss(10)
rng=np.random.default_rng(2)
x1,x2=0.3137,0.7071
def run(N,r,k=3.0,hrand=True,seed=0,dense=False):
    rng=np.random.default_rng(seed)
    pos=np.array(sorted(set([f/N for f in range(N)]+[x1,x2]))); M=len(pos)
    pts=np.concatenate([pos,[1.0]]); hc=np.diff(pts)               # cell c = [pos[c],pos[c+1]] ; node g=c is its left node
    rho=lambda x: np.where((x>x1)&(x<x2),r,1.0)
    beta_c=np.array([1.0/(r if x1<0.5*(pts[c]+pts[c+1])<x2 else 1.0) for c in range(M)])
    rho_c=1/beta_c
    # exact solution: U kinked at interfaces, shifted so int rho U = 0
    def U0(x):
        xm=np.mod(x,1.0)
        gA=np.where((xm>x1)&(xm<x2),np.sin(np.pi*(xm-x1)/(x2-x1)),0.0); w=1-(x2-x1); u=np.where(xm>=x2,xm-x2,xm+1-x2)
        gB=np.where((xm<=x1)|(xm>=x2),np.sin(np.pi*u/w),0.0)
        return np.sin(2*np.pi*x+0.4)+0.3*(gA+0.5*gB)
    def quad(f,a,b,rr):
        x=0.5*(b-a)*GX+0.5*(b+a); return np.sum(0.5*(b-a)*GW*rr*f(x))
    mass=sum(quad(lambda x:U0(x),pts[c],pts[c+1],rho_c[c]) for c in range(M)); tot=sum(rho_c*hc)
    Uc=mass/tot; U=lambda x:U0(x)-Uc
    Un=U(pos)
    # exact pressure: P(x)=int_0^x rho U ; cell average
    def Pcum(a,b,c): return quad(U,a,b,rho_c[c])
    Pn=np.zeros(M+1)
    for c in range(M): Pn[c+1]=Pn[c]+Pcum(pts[c],pts[c+1],c)
    assert abs(Pn[-1])<1e-12
    Pbar=np.zeros(M)
    for c in range(M):
        a,b=pts[c],pts[c+1]; x=0.5*(b-a)*GX+0.5*(b+a)
        Pbar[c]=np.sum(0.5*(b-a)*GW*np.array([Pn[c]+quad(U,a,xx,rho_c[c]) for xx in x]))/hc[c]
    # hat kernels: r_hat_g = int rho kappa_g ; kappa_g: ascending on cell g, descending on cell g-1
    rhat=np.zeros(M)
    for c in range(M):
        rhat[c]+=0.5*rho_c[c]*hc[c]; rhat[(c+1)%M]+=0.5*rho_c[c]*hc[c]
    # local symmetric PD H: diag(rhat)*(1+...) + tridiagonal off-diagonals ~ h rho
    H=np.diag(rhat*(1+0.2*rng.random(M)))
    for g in range(M):
        j=(g+1)%M; o=0.15*np.sqrt(rhat[g]*rhat[j])*rng.normal(); H[g,j]+=o; H[j,g]+=o
    if dense:
        H=np.diag(rhat*1.3)
        for g in range(M):
            for j in range(M):
                d=min((g-j)%M,(j-g)%M)
                if d>0: H[g,j]+=0.15*np.sqrt(rhat[g]*rhat[j])*(0.4**d)*(-1)**d
        H=(H+H.T)/2
    assert np.linalg.eigvalsh(H).min()>0
    w=np.matmul(H,np.ones(M)); c_=w-rhat
    # discrete system: unknown U_h (M), p_c eliminated.  H1: U_{c+1}-U_c + k^2 beta_c h_c p_c = b_c ; normal: p_c - p_{c-1} = (H U_h)_g  (node g=c, between cell c-1 and c)
    b=np.array([ (Un[(c+1)%M]-Un[c]) + k*k*beta_c[c]*hc[c]*Pbar[c] for c in range(M)])
    S=np.zeros((M,M))   # p = (b - dU)/(k^2 beta h):  p_c = a_c*(b_c - (U_{c+1}-U_c)),  a=1/(k^2 beta h)
    a=1/(k*k*beta_c*hc)
    A=np.zeros((M,M)); rhs=np.zeros(M)
    for g in range(M):
        cm=(g-1)%M; c=g
        # p_c - p_{cm} - (H U)_g = 0
        A[g,(c+1)%M]+= -a[c]; A[g,c]+= a[c]; A[g,(cm+1)%M]-= -a[cm]; A[g,cm]-= a[cm]
        A[g,:]-=H[g,:]
        rhs[g]= -(a[c]*b[c]-a[cm]*b[cm])
    Uh=np.linalg.lstsq(A,rhs,rcond=None)[0]
    eU=Uh-Un
    lhs=np.dot(w,eU)
    # T(U)=int rho (I_h U - U)
    T=0.0
    for cc in range(M):
        a_,b_=pts[cc],pts[cc+1]
        f=lambda x: (Un[cc]+(Un[(cc+1)%M]-Un[cc])*(x-a_)/hc[cc])-U(x)
        T+=quad(f,a_,b_,rho_c[cc])
    rhs_id=-(np.dot(c_,Un)+T)
    # end-term formula
    def dU(x,side):
        e=1e-7; return (U(x+e)-U(x))/e if side>0 else (U(x)-U(x-e))/e
    jump=sum( (rho_L*dU(xi,-1)-rho_R*dU(xi,+1)) for xi,rho_L,rho_R in ((x1,1.0,r),(x2,r,1.0)))
    return lhs,rhs_id,T,h2_12(N)*jump,abs(np.dot(w,Uh))
def h2_12(N): return (1.0/N)**2/12
for r in (10,1e3,1e-3):
    for N in (128,256):
        lhs,rid,T,Tf,wU=run(N,r,dense=(N==256 and False))
        print("r %.0e N %d  w^T e_U = %.4e   -(sum c U + T) = %.4e   T = %.4e  formula (h^2/12)*jump = %.4e (ratio %.4f)  |w^T U_h| = %.1e"%(r,N,lhs,rid,T,Tf,T/Tf,wU))

print('dense (exponentially decaying) symmetric H:')
for r in (1e3,):
    lhs,rid,T,Tf,wU=run(256,r,dense=True); print('r %.0e  w^T e_U = %.6e   -(sum c U + T) = %.6e   |w^T U_h| = %.1e'%(r,lhs,rid,wU))
