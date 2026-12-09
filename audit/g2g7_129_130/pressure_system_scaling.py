# C の独立の確かめ：1 次元の圧力の連立（x 方向に密度の跳び・y 方向は波数 m のフーリエの 1 つ）の条件数が、対角の尺度で密度比に依らなくなるか
import numpy as np
def cond(N,R,m,band=(None,None)):
    lo,hi=N//8,3*N//8
    rho=np.ones(N); rho[lo:hi]=R               # セルの密度（周期。重い帯 [N/8, 3N/8)）
    # 面（セル i と i+1 の間）の係数 1/ρ_f：2 つのセルの密度の調和平均の逆＝算術平均の 1/ρ（速度の質量の逆数）
    rf=0.5*(rho+np.roll(rho,-1)); X=1.0/rf
    h=1.0
    L=np.zeros((N,N))
    for i in range(N):
        j=(i+1)%N
        L[i,i]+=X[i]; L[j,j]+=X[i]; L[i,j]-=X[i]; L[j,i]-=X[i]   # D diag(X) Dᵀ（x 方向）
    # y 方向の波数 m：セルごとの係数（1/ρ_cell）× 2(1 − cos(2π m/N))
    ky=2*(1-np.cos(2*np.pi*m/N)); L=L+np.diag(ky/rho)
    w=np.linalg.eigvalsh(L); k0=w[-1]/w[0]
    d=np.sqrt(np.diag(L)); Ls=L/np.outer(d,d); ws=np.linalg.eigvalsh(Ls); k1=ws[-1]/ws[0]
    return k0,k1
for N in (16,32,64):
    print("N=%d"%N,["R=%g: 尺度なし %.3e 尺度あり %.3f"%((R,)+cond(N,R,4)) for R in (1,1e2,1e4,1e6)])
