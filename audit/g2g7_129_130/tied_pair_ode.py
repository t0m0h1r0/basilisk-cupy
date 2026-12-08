# C の独立の確かめ（D の台本を使わない）：#518 129 節（補題 161-1〜161-3・命題 161-2）
import numpy as np, mpmath as mp
from scipy.integrate import solve_ivp, quad
import sympy as sy
rng=np.random.default_rng(3)
def W_closed(a,b):
    return -np.expm1(-a)/a if abs(a-b)<1e-12 else (1-(1+a-b)**(-b/(a-b)))/b
# 制御体積 1 つ（m0=1）：m(t)=1+(a-b)t、m u' = a (c-u) + pi（pi：一定の力）。時間平均 <u> = ∫0^1 u dt
def avg_u(a,b,u0,c,pi):
    f=lambda t,y:[(a*(c-y[0])+pi)/(1+(a-b)*t), y[0]]
    s=solve_ivp(f,[0,1],[u0,0],rtol=1e-12,atol=1e-14); return s.y[1,-1]
# (1) <u>=W u0+(1-W)c ，かつ 力への応答 d<u>/dpi = -(1-W)/a  （D の X = (1-W)/F_in）
dm=0;dx=0
for _ in range(200):
    a=10**rng.uniform(-2,2);b=10**rng.uniform(-2,2)
    if 1+a-b<0.01: continue
    u0,c=rng.normal(),rng.normal()
    W=W_closed(a,b)
    dm=max(dm,abs(avg_u(a,b,u0,c,0)-(W*u0+(1-W)*c)))
    dx=max(dx,abs((avg_u(a,b,u0,c,1)-avg_u(a,b,u0,c,0))+(1-W)/a))
print("(1) <u> の式との差 %.2e ，力への応答 -(1-W)/a との差 %.2e"%(dm,dx))
# (2) 結ばれた組：u_i = z_i y。時刻ごとに解いた形 vs 形 P を、D の閉じた式と比べる
def G(a,b): return a/(1-W_closed(a,b))
def resolved_ode(z,m0,a,b,c,y0):
    # 拘束 z^T pi = 0 ,  m_i(t) z_i y' = F_i (c_i - z_i y) + pi_i  → (Σ z^2 m(t)) y' = Σ z_i F_i c_i - Σ z_i^2 F_i y
    F=a*m0; Fo=b*m0
    def f(t,Y):
        m=m0+(F-Fo)*t
        return [ (np.sum(z*F*c)-np.sum(z*z*F)*Y[0])/np.sum(z*z*m), Y[0]]
    s=solve_ivp(f,[0,1],[y0,0],rtol=1e-12,atol=1e-14); return s.y[1,-1]
def formP(z,m0,a,b,c,y0):
    # <u>_i = b0_i - X_i pi_i ，X_i=(1-W_i)/F_i ，b0=(1-W)c+W u0 ；拘束 z^T pi=0 ，<u>=z <y>
    W=np.array([W_closed(x,y) for x,y in zip(a,b)]); F=a*m0
    X=(1-W)/F; b0=(1-W)*c+W*z*y0
    return np.dot(z,b0/X)/np.dot(z,z/X)
dmax=[0,0]
for _ in range(100):
    n=4
    z=rng.uniform(0.5,2,n)*rng.choice([1,-1],n); m0=rng.uniform(0.5,3,n)
    a=10**rng.uniform(-1.5,1.5,n); b=10**rng.uniform(-1.5,1.5,n)
    if np.any(1+a-b<0.05): continue
    c=rng.normal(size=n); y0=rng.normal()
    w=z*z*m0/np.sum(z*z*m0); ae=np.dot(w,a); be=np.dot(w,b); Gbar=np.dot(w,np.array([G(x,y) for x,y in zip(a,b)]))
    cbar=np.sum(z*a*m0*c)/np.sum(z*z*a*m0)
    if 1+ae-be<0.05: continue
    # 時刻ごとに解いた形の <y> の ODE と、D の式 (cbar-y0) ae/G(ae,be)+y0
    dmax[0]=max(dmax[0],abs(resolved_ode(z,m0,a,b,c,y0)-(y0+(cbar-y0)*ae/G(ae,be))))
    dmax[1]=max(dmax[1],abs(formP(z,m0,a,b,c,y0)-(y0+(cbar-y0)*ae/Gbar)))
print("(2) 結ばれた組（乱数 100 組）：時刻ごと −D の式 %.2e ，形 P −D の式 %.2e"%tuple(dmax))
# (3) G の展開（記号計算）と 2 本の線
a,b,e=sy.symbols('a b e',positive=True)
al,be_=sy.symbols('alpha beta',positive=True)
s=al-be_
Wexp=(1-(1+e*s)**(-be_/s))/(e*be_)   # a=e*alpha,b=e*beta :  W(a,b)
Gs=sy.series(e*al/(1-Wexp),e,0,3).removeO()
D_claim=2+(4*e*al-2*e*be_)/3-(e*al-2*e*be_)*(2*e*al-e*be_)/18
print("(3) G の 2 次までの展開と D の式の差:",sy.simplify(sy.expand(Gs-D_claim)))
