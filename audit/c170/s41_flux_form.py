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
rho=float(sys.argv[1]); a=float(sys.argv[2]); C=float(sys.argv[3]); k=int(sys.argv[4])
P,m0,m1=step_P(rho,a,C,k)
d=P.sum(axis=0)-m0                      # 保存の欠け δ_j（運動量の列の和）
print("rho %.0e a=%.2f C=1/%d 段 %d：‖P‖max %.3e、保存の欠け |δ|max %.3e（相対 %.1e）、Σδ_j u_j の尺度（u=1）Σδ=%.3e"%(rho,a,round(1/C),k,np.abs(P).max(),np.abs(d).max(),np.abs(d).max()/np.abs(P).max(),d.sum()))
# δ の局所性：質量の変わる所の近くか
dm=np.abs(m1-m0); idx=np.argsort(-np.abs(d))[:6]
print("δ の大きい上位の j：",[(int(j),float("%.2e"%d[j])) for j in idx],"（質量の変化が大きい j：",[int(j) for j in np.argsort(-dm)[:6]],"）")
print("δ の分布：|δ|>1e-3×max の j の数 %d／%d"%(int((np.abs(d)>1e-3*np.abs(d).max()).sum()),N))
# P の非対角の減衰（環の距離）
dist=lambda i,j: min((i-j)%N,(j-i)%N)
dec=[max(abs(P[i,j])/max(abs(P[i,i]),1e-300) for i in range(N) for j in range(N) if dist(i,j)==r) for r in range(0,9)]
print("P の非対角の減衰（距離 r の最大 |P_ij|÷|P_ii|）：",["%.1e"%x for x in dec])
# 局所の補正：δ の質量の大きい所へ（w ∝ 質量 m0 の重い領域）。ここでは w を δ の台に合わせる（|δ| で重みづけ）
w=np.abs(d)/np.abs(d).sum(); Pp=P-np.outer(w,d)
print("補正 P'=P−wδᵀ（w∝|δ|）：列の和の欠け %.1e、‖wδᵀ‖F÷‖P‖F %.1e"%(np.abs(Pp.sum(axis=0)-m0).max(),np.linalg.norm(np.outer(w,d))/np.linalg.norm(P)))
c=flux_coef(Pp)
# 流束の局所性：F_{i+½} の係数 c_ij の、面からの距離への減衰（i を面、j を発生源）
cd=[max(abs(c[i,j]) for i in range(N) for j in range(N) if dist(i,j)==r) for r in range(0,9)]
print("流束の係数 |c_ij| の距離（i と j の環の距離）への減衰（最大）：",["%.1e"%x for x in cd])
# 検算：流束から更新した値が P' の更新と一致
u=np.random.default_rng(0).normal(size=N); F=np.matmul(c,u)
lhs=np.matmul(Pp,u)-m0*u; rhs=np.roll(F,1)-F          # F_{i−½}−F_{i+½}（F[i] は面 i+½）
print("検算 |(m1u1−m0u0) − (F_{i−½}−F_{i+½})|max = %.1e"%np.abs(lhs-rhs).max())
