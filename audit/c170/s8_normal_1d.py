# C の独立の実装：1 次元・周期・定常 p'=rho*U, U'=s の、界面を含む制御体積の行を替えた閉じ方（階数 1 の直し）。D の台本は見ていない。
import numpy as np
from numpy.polynomial.legendre import leggauss
X1,X2=0.3137,0.7071
def rho_of(x,r): return np.where((x>X1)&(x<X2),r,1.0)
def Uex(x,c): return np.sin(2*np.pi*x)/(2*np.pi)-0.5*np.cos(4*np.pi*x)/(4*np.pi)+c
def Vex(x,c): return -np.cos(2*np.pi*x)/(4*np.pi**2)-0.5*np.sin(4*np.pi*x)/(16*np.pi**2)+c*x   # int U
def Sex(x): return -np.cos(2*np.pi*x)/(4*np.pi**2)*0+ (-np.cos(2*np.pi*x)/(2*np.pi)*0)  # unused
def int_rho_U(a,b,r,c):
    pts=sorted(set([a,b]+[q for q in (X1,X2) if a<q<b])); s=0.0
    for lo,hi in zip(pts[:-1],pts[1:]):
        m=0.5*(lo+hi); rr=1.0 if not (X1<m<X2) else r; s+=rr*(Vex(hi,c)-Vex(lo,c))
    return s
def int_rho(a,b,r):
    pts=sorted(set([a,b]+[q for q in (X1,X2) if a<q<b])); s=0.0
    for lo,hi in zip(pts[:-1],pts[1:]):
        m=0.5*(lo+hi); s+=(1.0 if not (X1<m<X2) else r)*(hi-lo)
    return s
def run(N,r,fix=True,J=3):
    h=1.0/N; xf=np.arange(N)*h
    c=-int_rho_U(0,1,r,0)/int_rho(0,1,r)          # int rho U = 0
    # symmetric avg weights over CV [x-h/2,x+h/2] from points x+jh, j=-J..J (polynomial interpolation)
    j=np.arange(-J,J+1)
    def avg_weights(rho_fun,lo,hi,mass):
        # weights w_j with (1/mass) int rho * Lagrange_j  (interpolation through points j*h around x=0, in units of h)
        pts=sorted(set([lo,hi]+[q for q in rho_cuts if lo<q<hi])); w=np.zeros(len(j))
        g,gw=leggauss(12)
        for a,b in zip(pts[:-1],pts[1:]):
            m=0.5*(a+b); rr=rho_fun(m)
            xs=0.5*(b-a)*g+0.5*(a+b); ws=0.5*(b-a)*gw*rr
            for k in range(len(j)):
                L=np.ones_like(xs)
                for l in range(len(j)):
                    if l!=k: L*= (xs-j[l])/(j[k]-j[l])
                w[k]+=np.sum(ws*L)
        return w/mass
    W=np.zeros((N,N)); M=np.zeros(N); cuts_all=[]
    for f in range(N):
        a_,b_=xf[f]-h/2,xf[f]+h/2
        cut=[q for q in (X1,X2) for per in (0,) if a_<q<b_]
        m=int_rho(a_,b_,r); M[f]=m
        if cut and fix:
            # local coordinate in units of h about x_f
            global rho_cuts
            rho_cuts=[(q-xf[f])/h for q in cut]
            rf=lambda t: (r if (X1<xf[f]+t*h<X2) else 1.0)
            w=avg_weights(rf,-0.5,0.5,m/h*1.0/ (1.0)) if False else None
            # mass-weighted average: (1/m) int rho*L dx  with dx=h dt  -> weights = (h/m) int rho L dt
            rho_cuts=[(q-xf[f])/h for q in cut]
            w=avg_weights(rf,-0.5,0.5,m/h)
        else:
            rho_cuts=[]
            w=avg_weights(lambda t:1.0,-0.5,0.5,1.0)
        for k,jj in enumerate(j): W[f,(f+jj)%N]+=w[k]
    assert abs(W.sum(1)-1).max()<1e-12
    T=np.linalg.inv(W)
    # D0 (cells x faces): (D0 U)_c = U_{c+1}-U_c
    D0=np.zeros((N,N))
    for cc in range(N): D0[cc,(cc+1)%N]+=1; D0[cc,cc]-=1
    rhs=np.array([ (Uex((cc+1)*h,c)-Uex(cc*h,c)) for cc in range(N)])   # exact cell integral of s
    K=np.block([[np.diag(M),T.T@D0.T],[D0@T,np.zeros((N,N))]])
    b=np.concatenate([np.zeros(N),rhs])
    sol=np.linalg.lstsq(K,b,rcond=None)[0]; u=sol[:N]; ph=sol[N:]
    Uh=T@u; Ue=Uex(xf,c)
    # exact reading u_f
    ue=np.array([int_rho_U(xf[f]-h/2,xf[f]+h/2,r,c)/M[f] for f in range(N)])
    # point pressure by cumulation: p_f - p_{f-1} = m_f u_f  (centers y_f = (f+1/2)h); exact
    pc=np.cumsum(M*u); 
    pe=np.array([int_rho_U(0,(f+0.5)*h,r,c) for f in range(N)])
    pc-=pc[0]-pe[0]
    return np.abs(u-ue).max(),np.abs(Uh-Ue).max(),np.abs(pc-pe).max()
if __name__=="__main__":
    import sys
    for r in [10,1e3,1e-3]:
        res={N:run(N,r) for N in (32,64,128)}
        print("r",r)
        for q,name in enumerate(["u(reading)","U(flux)","p(point)"]):
            e=[res[N][q] for N in (32,64,128)]
            print("  ",name,["%.2e"%v for v in e],"slopes",["%.2f"%np.log2(e[i]/e[i+1]) for i in range(2)])
