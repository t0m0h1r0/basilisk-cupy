# スカラーの玩具：質量 m(θ)=1+aθ の制御体積。凍結した質量の n 回の解きの線形結合＝1/m の n 点の求積（∫0^1 dθ/(1+aθ)=log(1+a)/a）
import numpy as np, math, sys
def rel(q,a): return abs(q-math.log(1+a)/a)/(math.log(1+a)/a)
print("a   n  一様中点  ガウス  ガウスの予測 ρ^(-2n)  幾何分割(比1+δ=2, 各片で中点 1 点)")
for a in (25.0,250.0,2500.0):
    rho=1+2/a+math.sqrt((1+2/a)**2-1)
    for n in (2,4,8,16,32):
        th=(np.arange(n)+0.5)/n; mid=np.sum(1.0/(1+a*th))/n
        x,w=np.polynomial.legendre.leggauss(n); gq=np.sum(w/2/(1+a*(x+1)/2))
        print("%6.0f %3d  %.2e  %.2e  %.2e"%(a,n,rel(mid,a),rel(gq,a),rho**(-2*n)))
    # 幾何分割：質量が 2 倍ずつ（δ=1）になる点で切り、各片の中点 1 点
    br=[0.0]; 
    while br[-1]<1: br.append(min(1.0,(2*(1+a*br[-1])-1)/a))
    q=sum((b-a_)/(1+a*(a_+b)/2) for a_,b in zip(br[:-1],br[1:]))
    print("   幾何(δ=1)：片 %d 、相対誤差 %.2e"%(len(br)-1,rel(q,a)))
