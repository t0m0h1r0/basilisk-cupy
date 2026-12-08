import numpy as np
from scipy.linalg import expm
rng=np.random.default_rng(8)
# 165-1：Π g = g − M^{-1} D^T G D g ，G = (D M^{-1} D^T)^+ （D の行が従属：定数が零空間）
n,m=10,5
M=np.diag(rng.uniform(.3,4,n)); Mi=np.linalg.inv(M)
D=rng.normal(size=(m,n)); D[-1]=-D[:-1].sum(0)           # 行の和が 0：L = D M^-1 D^T は特異（零空間＝定数）
L=np.matmul(D,np.matmul(Mi,D.T)); G=np.linalg.pinv(L)
g=rng.normal(size=n)
Pg=g-np.matmul(Mi,np.matmul(D.T,np.matmul(G,np.matmul(D,g))))
print("D Πg = %.1e ，M 内積で g−Πg ⟂ ker D：%.1e"%(np.abs(np.matmul(D,Pg)).max(), abs(np.dot(np.matmul(M,g-Pg),np.linalg.svd(D)[2][-1]))))
# 165-2：積み上がりの望遠鏡
k=7; S=[rng.normal(size=(n,n))*0.3 for _ in range(k)]; R=[rng.normal(size=(n,n))*0.3 for _ in range(k)]
xa=rng.normal(size=n); xb=xa.copy()
xs=[xb]
for i in range(k): xb=np.matmul(R[i],xb); xs.append(xb)
xA=xa
for i in range(k): xA=np.matmul(S[i],xA)
tot=np.zeros(n)
for i in range(k):
    delta=np.matmul(S[i]-R[i],xs[i]); P=np.eye(n)
    for j in range(i+1,k): P=np.matmul(S[j],P)
    tot+=np.matmul(P,delta)
print("望遠鏡の和 − (xA − xB) = %.1e"%np.abs(tot-(xA-xs[-1])).max())
# 166-1：u_δ(T)−u(T) = δ U1(T−t*)[J L0 − L1 J]u(t*⁻) + O(δ²)，J≠I
n=5; L0=rng.normal(size=(n,n)); L1=rng.normal(size=(n,n)); J=rng.normal(size=(n,n))
u0=rng.normal(size=n); T=1.0; ts=0.4
def uT(delta): return np.matmul(expm((T-ts-delta)*L1),np.matmul(J,np.matmul(expm((ts+delta)*L0),u0)))
um=np.matmul(expm(ts*L0),u0); w=np.matmul(expm((T-ts)*L1),np.matmul(np.matmul(J,L0)-np.matmul(L1,J),um))
for dl in (1e-1,5e-2,2.5e-2):
    err=np.linalg.norm(uT(dl)-uT(0)-dl*w)
    print("δ=%.3f ：|差 − δw| = %.3e （÷δ² = %.3f）"%(dl,err,err/dl**2))
