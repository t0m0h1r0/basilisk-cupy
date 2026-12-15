# A 7745816420 の確かめ（自前）：一様な周期の輪の P2 の Bloch：2 つの枝（物理・偽）の位相速度と、拍の因子 |sin((1−c_s)πkt)|
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, U
N=64; h=1.0/N; pts=np.arange(N)*h
K,R,Kd=assemble(pts,np.zeros(N),np.ones(N))
A=np.linalg.solve(K,R)
ev,V=np.linalg.eig(A)
# 波数 k（整数）ごとに、位置の順の自由度 (点,中点) の Bloch ベクトルへ射影した 2 つの固有値
xs=np.zeros(2*N)
for e in range(N): xs[2*e]=e*h; xs[2*e+1]=e*h+h/2
for k in (1,2,3):
    ph=np.exp(-2j*np.pi*k*xs)
    # 固有ベクトルが e^{ikx} 成分を持つ（点の格子 k に対応）：固有値のうち Im(λ)/(−2πk) が物理（≈1）と偽の候補を拾う
    cand=[]
    for i in range(len(ev)):
        v=V[:,i]; vp=v[0::2]; amp=abs(np.vdot(np.exp(2j*np.pi*k*pts),vp))/np.linalg.norm(vp)/np.sqrt(N)
        if amp>0.95: cand.append((ev[i],abs(ev[i].imag)/(2*np.pi*k)*np.sign(-ev[i].imag)))
    print("k=%d：点の Bloch 成分が支配的な固有値の位相速度 c = −Im λ/(2πk)："%k,[ "%.4f"%c for _,c in cand])
print("拍の因子 |sin((1−c_s)π k t)|：c_s≈−4.98 → 1−c_s≈5.98；t=1/6 で sin(5.98π/6)≈ %.3f ≈ 0（1−c_s=6 が整数に近いので、1/6 の倍数で零）"%abs(np.sin((1+4.98)*np.pi/6)))
