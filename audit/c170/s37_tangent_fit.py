# D の命題 180-2（列の高さの固定した 1 次式の接線に、全ての円に厳密な物は無い）の数の確かめ：円（半径 R、中心の x のずれ ξ、y は任意）の列の高さ H_k と真の t^x=√(1−ξ²/R²) を多数作り、
# a0+Σ a_k H_k を最小二乗で当てた時の最小の残差（相対）を、台の幅を変えて見る。厳密な物が在れば残差は丸めになる。
import numpy as np, math
rng=np.random.default_rng(1)
def F(u,R): return 0.5*(u*np.sqrt(R*R-u*u)+R*R*np.arcsin(u/R))
def heights(R,xi,cy,K):
    return np.array([cy+(F((k+0.5)-xi,R)-F((k-0.5)-xi,R)) for k in range(-K,K+1)])
def sample(n,Rmin,Rmax,K):
    X=[];Y=[]
    for _ in range(n):
        R=rng.uniform(Rmin,Rmax); xi=rng.uniform(-0.5,0.5); cy=rng.uniform(-5,5)
        if R<K+1.5+abs(xi): continue
        X.append(heights(R,xi,cy,K)); Y.append(math.sqrt(1-xi*xi/R/R))
    return np.array(X),np.array(Y)
for (Rmin,Rmax) in ((8,16),(16,32)):
    for K in (1,2,3,4,6):
        X,Y=sample(4000,max(Rmin,K+2),Rmax,K)
        A=np.hstack([np.ones((len(Y),1)),X]); coef,*_=np.linalg.lstsq(A,Y,rcond=None)
        res=A@coef-Y; base=Y-Y.mean()
        print("R∈[%d,%d] 台 %d 列：最小二乗の残差 RMS %.2e（真の t^x の振れ RMS %.2e、比 %.3f）"%(Rmin,Rmax,2*K+1,np.sqrt(np.mean(res**2)),np.sqrt(np.mean(base**2)),np.sqrt(np.mean(res**2))/np.sqrt(np.mean(base**2))))
