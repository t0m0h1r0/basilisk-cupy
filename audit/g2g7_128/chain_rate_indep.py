# C の独立の確かめ（D の台本を使わない）：拘束を外した鎖の率の式と上界（#518 128.1 節）
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
rng=np.random.default_rng(1)
def W_closed(a,b):
    if abs(a-b)<1e-12: return -np.expm1(-a)/a
    return (1-(1+a-b)**(-b/(a-b)))/b
# (1) 質量 M(t)=1+(a-b)t・d(Mu)/dt = a c - b u (u0=0, c=1) を数値積分して W = 1 - <u> を比べる
from scipy.integrate import solve_ivp
def W_ode(a,b):
    f=lambda t,y:[a*(1-y[0])/(1+(a-b)*t), (1-y[0])]  # y=(u, ∫(1-u)dt)
    s=solve_ivp(f,[0,1],[0,0],rtol=1e-12,atol=1e-14); return s.y[1,-1]
d=0
for _ in range(300):
    a=10**rng.uniform(-3,2); b=10**rng.uniform(-3,2)
    if 1+a-b<=1e-3: continue
    d=max(d,abs(W_closed(a,b)-W_ode(a,b))/max(1e-300,W_closed(a,b)))
print("W 式 vs 常微分方程式（300 組）の最大の相対差 %.2e"%d)
# (2) 上界 sqrt(b/a)(1-W) <= 1-1/(2(1+nu))  と mu 式
worst=1e9; n=0; wm=None
for _ in range(400000):
    a=10**rng.uniform(-4,4); b=10**rng.uniform(-4,4)
    m1=1+a-b
    if m1<=1e-9: continue
    nu=max(a,b); r=np.sqrt(b/a)*(1-W_closed(a,b))
    gap=(1-1/(2*(1+nu)))-r
    if gap<worst: worst=gap; wm=(a,b,r)
    n+=1
print("上界の余白 min = %.3e （%d 組）, 最小の組 a=%.4g b=%.4g r=%.6f"%(worst,n,*wm))
# (3) 鎖の行列（1 次元の鎖）で ‖𝒜‖_F が式と一致するか：各制御体積 i は a_i,b_i を持ち、F_out,k = F_in,{k+1}
N=12
for trial in range(5):
    Fout=10**rng.uniform(-1,0,N); m0=10**rng.uniform(0.3,0.9,N)
    Fin=np.r_[10**rng.uniform(-1,0),Fout[:-1]]
    a=Fin/m0; b=Fout/m0
    ok=(1+a-b)>0.05
    print('  (ok all:',ok.all(),')')
    if not ok.all(): continue
    Wv=np.array([W_closed(x,y) for x,y in zip(a,b)])
    # c_i' = <u_{i-1}> = (1-W_{i-1}) c_{i-1}; A = shift ∘ diag(1-W)
    A=np.zeros((N,N))
    for i in range(1,N): A[i,i-1]=1-Wv[i-1]
    w=np.sqrt(Fin); An=(w[:,None]*A)/w[None,:]
    nrm=np.linalg.norm(An[1:,:-1],2)
    form=np.max(np.sqrt(Fout[:-1]/Fin[:-1])*(1-Wv[:-1]))
    print("鎖 trial %d: 行列のノルム %.10f  式（最後の制御体積を除く）%.10f"%(trial,nrm,form))
