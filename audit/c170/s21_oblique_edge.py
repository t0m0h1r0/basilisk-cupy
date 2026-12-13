# D の順 178 の 178.1：斜めの縁の満ち始めの式を、幾何（単位セルと半平面の面積）から独立に数える
import numpy as np, math
def frac(s,a,b,n=4000):
    # 単位セル [0,1]^2 の中で a x + b y <= s の面積（細かい格子の和でなく、台形則の厳密な 1 次元の積分：x ごとの y の長さ）
    x=np.linspace(0,1,n+1); L=np.clip((s-a*x)/b,0,1)
    return float(np.sum((L[1:]+L[:-1])/2)/n)
a,b=3.0,1.0
print("(1) f(ξ)=(a/2b)ξ² の確かめ（ξ≤min(1,b/a)=1/3）：ξ 厳密/式")
for xi in (0.05,0.1,0.2,1/3):
    print("  ξ=%.3f 数え %.6f 式 %.6f"%(xi,frac(a*xi,a,b,200000),a/(2*b)*xi**2))
eps=1e-3; rho=1/eps
def m(xi): f=frac(a*xi,a,b,20000); return eps+(1-eps)*f/2     # 界面の面の質量＝満ち始めのセルと空のセルの平均
xs=np.linspace(1e-4,1/3,3000); ms=np.array([m(x) for x in xs]); r=np.gradient(ms,xs)/ms
print("(2) m'/m の最大：数え %.2f（ξ=%.4f）、式 √(ρa/4b)=%.2f（ξ*=%.4f）"%(r.max(),xs[r.argmax()],math.sqrt(rho*a/(4*b)),math.sqrt(4*b*eps/a)))
print("(3) 1 ステップ C の質量の比 m(C)/m(0)（斜め (3,1) と、そろった縁）と、D の「数」の関係")
for C in (1/4,1/8,1/16,1/64):
    ob=m(min(C,1/3))/m(0.0); al=(eps+(1-eps)*C/2)/eps if True else 0
    print("  C=1/%d  斜めの比 %.2f（1+数² = %.2f、数=C√(ρa/4b)=%.2f）  そろった比 %.2f（1+数 = %.2f）"%(round(1/C),ob,1+(C*math.sqrt(rho*a/(4*b)))**2,C*math.sqrt(rho*a/(4*b)),al,1+C*rho/2))
