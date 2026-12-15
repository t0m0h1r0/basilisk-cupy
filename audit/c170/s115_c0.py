"""H-13 段 B (2-内)：内部のセルの代表 π̂_c = s_c²/2 + c₀ の定数 c₀ = ∫(x−x_c)(χ(x)−1_{x<x_c})dx（D の定義を、自前で再現：χ＝『節点が x_c の手前で 1・先で 0』の階段の再構築）。再構築：𝔐₁ 線形・𝔐₃ 3 次エルミート（z¹ は階段のデータの CCD のジェット）・𝔐₅ 5 次エルミート。
自前の筋（先に）：𝔐₁ は手で 1/24（χ は 1−(x−c)、被積分は両側とも 1/48）。"""
import numpy as np, sys
import s107_pbeta as P      # ccd(N)：周期の CCD の連立の解 T：(z¹;z²)=T u
import s114_h13b as B
WIN=int(sys.argv[1]) if len(sys.argv)>1 else 8
def c0(kind,M=96):
    N=2*M; T=P.ccd(N); u=np.zeros(N); u[:M]=1.0          # 節点 0..M−1 が 1・M..2M−1 が 0：下がる階段は節点 M−1 と M の間（x_c=M−1+½）
    z=np.dot(T,u); z1,z2=z[:N],z[N:]
    c=M-1; xc=c+0.5; tot=0.0
    for i in range(c-WIN,c+WIN):                          # 階段の近くの区間 [i,i+1]
        if kind==1: v=np.array([u[i],u[i+1]]); po=[(i,0),(i+1,0)]
        elif kind==3: v=np.array([u[i],z1[i],u[i+1],z1[i+1]]); po=[(i,0),(i,1),(i+1,0),(i+1,1)]
        else: v=np.array([u[i],z1[i],z2[i],u[i+1],z1[i+1],z2[i+1]]); po=[(i,0),(i,1),(i,2),(i+1,0),(i+1,1),(i+1,2)]
        m=len(po); a=float(i); V=np.zeros((m,m))
        for r,(x,o) in enumerate(po):
            t=x-a
            for k in range(m):
                if k>=o:
                    f=1.0
                    for j in range(o): f*=(k-j)
                    V[r,k]=f*t**(k-o)
        coef=np.linalg.solve(V,v)
        xs=np.linspace(0,1,4001); chi=sum(coef[k]*xs**k for k in range(m)); x=a+xs
        step=(x<xc).astype(float); w=(x-xc)*(chi-step)
        tot+=np.trapezoid(w,x)
    return tot
for kd in (1,3,5): print("𝔐%d：c₀ = %.6f（1/24 = %.6f・−1/24 = %.6f）"%(kd,c0(kd),1/24,-1/24))
