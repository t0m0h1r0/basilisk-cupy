# B 7676627402：歪対称＋生成子の積分の指数の 1 ステップは、制御体積ごとの流束の形（局所の運動量の保存）に書けるか。拘束なし・1 次元の環・2 点の平均・MAG2。
# 1 ステップの写像（u 空間）：m1 u1 = P u0、P = M1^{1/2} exp(Ω) M0^{1/2}。運動量の保存 ⇔ 1ᵀP = 1ᵀM0（列の和）。保てば、F_{i+½}=Σ_j c_ij u_j、c_ij=Σ_{k>i}P_kj (j≤i)、−Σ_{k≤i}P_kj (j>i) で
# m1u1−m0u0 = F_{i−½}−F_{i+½}（面を通る運動量の流束）。流束の局所性＝P の非対角の減衰。保存の欠け δ_j＝(1ᵀP−1ᵀM0)_j が、局所なら局所の補正 P'=P−wδᵀ（w 局所、Σw=1）で厳密に保てる。
import numpy as np, math, sys
import scipy.linalg as sla
import s35_magnus as S35
N=S35.N
def step_P(rho,a,C,k,stage=2):
    R=S35.Ring(rho); t0,t1=a+k*C,a+(k+1)*C
    E=np.eye(N)
    for (x,y) in S35.kinks_between(t0,t1):
        j=int(math.floor(0.5*(x+y))); E=np.matmul(sla.expm(S35.omega(R,j,x,y,stage)),E)
    m0=R.m0(t0); m1=R.m0(t1)
    return np.sqrt(m1)[:,None]*E*np.sqrt(m0)[None,:], m0, m1
def flux_coef(P):
    n=P.shape[0]; c=np.zeros((n,n))
    for i in range(n):
        c[i,:i+1]=P[i+1:,:i+1].sum(axis=0) if i+1<n else 0
        c[i,i+1:]=-P[:i+1,i+1:].sum(axis=0)
    return c
