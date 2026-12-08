import mpmath as mp, numpy as np
mp.mp.dps=50
def W(a,b):
    a=mp.mpf(a);b=mp.mpf(b)
    return (1-(1+a-b)**(-b/(a-b)))/b if a!=b else (1-mp.e**(-a))/a
def G(a,b): return mp.mpf(a)/(1-W(a,b))
def Gd(a,b): return 2+(4*a-2*b)/3-(a-2*b)*(2*a-b)/18
for (al,be) in ((1,0.3),(0.4,1.1),(1,2),(0.5,1.0),(1,1e-12)):
    r=[]
    for e in (mp.mpf('1e-2'),mp.mpf('5e-3')):
        a,b=al*e,be*e
        if a==b: b=b*(1+mp.mpf('1e-30'))
        if a==0: a=mp.mpf('1e-40')
        r.append(abs(G(a,b)-Gd(a,b)))
    print((al,be),"余り %.3e %.3e 比 %.3f"%(r[0],r[1],r[0]/r[1] if r[1]!=0 else float('nan')))
# 2 本の線
for A in (0.1,0.5,0.9):
    print("b=2a a=%g: G-2 = %.2e ; a=2b b=%g: G-(2+a)= %.2e"%(A,G(A,2*A)-2,A,G(2*A,A)-(2+2*A)))
# 力への応答の符号と大きさ（再確認）：<u> の π への応答 ± (1-W)/a
from scipy.integrate import solve_ivp
def avg_u(a,b,u0,c,pi):
    f=lambda t,y:[(a*(c-y[0])+pi)/(1+(a-b)*t), y[0]]
    s=solve_ivp(f,[0,1],[u0,0],rtol=1e-12,atol=1e-14); return s.y[1,-1]
for (a,b) in ((0.5,0.2),(3,1),(0.2,0.7),(10,10)):
    Wv=float(W(a,b)); resp=avg_u(a,b,0,0,1)-avg_u(a,b,0,0,0)
    print((a,b),"応答 %.6f ，(1-W)/a=%.6f ，比 %.6f"%(resp,(1-Wv)/a,resp/((1-Wv)/a)))
