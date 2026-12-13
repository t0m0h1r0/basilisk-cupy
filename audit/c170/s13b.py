import numpy as np
from numpy.polynomial.legendre import leggauss
GX,GW=leggauss(10)
# (a) 命題 173-3 の係数：点の値の読み（制御体積 = 面を中心とした幅 h の区間、指示関数の核）の全体の和 E=sum_f int_{CV_f} rho (F(x_f)-F(x)) dx ; 滑らかな F、界面 2 つ
x1,x2=0.3137,0.7071
def Ftest(x): return np.sin(2*np.pi*x+0.4)+0.5*np.cos(4*np.pi*x)
def dF(x): return 2*np.pi*np.cos(2*np.pi*x+0.4)-2*np.pi*np.sin(4*np.pi*x)
for r in (10,1e3):
  for N in (128,256,512):
    h=1/N; E=0.0
    for f in range(N):
        a,b=f*h-h/2,f*h+h/2; xf=f*h
        pts=sorted(set([a,b]+[q for q in (x1,x2) if a<q<b]))
        for lo,hi in zip(pts[:-1],pts[1:]):
            m=0.5*(lo+hi); rr=r if x1<np.mod(m,1)<x2 else 1.0
            x=0.5*(hi-lo)*GX+0.5*(hi+lo); E+=np.sum(0.5*(hi-lo)*GW*rr*(Ftest(xf)-Ftest(x)))
    # formula: sum over interfaces (rho_R-rho_L) h^2 F'(x_I) [1/24 - theta(1-theta)/2] with theta = fraction of the CV left of interface
    form=0.0; form_nolocal=0.0
    for xi,rl,rr in ((x1,1.0,r),(x2,r,1.0)):
        f=int(np.floor(xi/h+0.5)); th=(xi-(f*h-h/2))/h
        form+=(rr-rl)*h*h*dF(xi)*(1/24-th*(1-th)/2); form_nolocal+=(rr-rl)*h*h*dF(xi)*(-th*(1-th)/2)
    print("r %.0e N %d  E=%.4e  formula(1/24 - th(1-th)/2): %.4e (ratio %.3f) | without 1/24: %.4e (ratio %.3f)"%(r,N,E,form,E/form,form_nolocal,E/form_nolocal))
# (b) 恒等式の鎖が、非局所（指数減衰）な対称 H でも成り立つ事：s13 の H を密にして wTeU = -(sum cU + T)
import s13_theorem175 as S
