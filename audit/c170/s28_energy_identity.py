# 流束の形（(m u)' = Σ_面 F_f ĉ_f(入る−出る)）の運動エネルギーの率 dE/dt = Σ_f F_f (u_R−u_L)(ĉ_f − (u_L+u_R)/2) を、行列から数で確かめる（周期の環、ĉ_f = (1−s_f)u_L + s_f u_R、s_f は面ごとに任意）
import numpy as np
rng=np.random.default_rng(5); n=12
F=rng.uniform(0.1,2.0,n); s=rng.uniform(-0.5,1.5,n); m=rng.uniform(0.5,3,n); u=rng.normal(size=n)
# 面 f（f=0..n-1）：左 L=f-1、右 R=f（流れは L→R）、流束 F_f≥0。CV i：入る面 i、出る面 i+1
T=np.zeros((n,n))
for f in range(n):
    L=(f-1)%n; R=f
    T[R,L]+=F[f]*(1-s[f]); T[R,R]+=F[f]*s[f]       # 入る
    T[L,L]-=F[f]*(1-s[f]); T[L,R]-=F[f]*s[f]       # 出る
Mdot=np.array([F[i]-F[(i+1)%n] for i in range(n)])   # ṁ_i = 入る − 出る
lhs=u@(T@u)-0.5*u@(Mdot*u)                            # dE/dt = uᵀ T u − ½ uᵀ Ṁ u （E=½ uᵀ M u、(M u)'=T u）
rhs=sum(F[f]*(u[f]-u[(f-1)%n])*(((1-s[f])*u[(f-1)%n]+s[f]*u[f])-0.5*(u[f]+u[(f-1)%n])) for f in range(n))
print("dE/dt 行列から %.12e  式から %.12e  差 %.1e"%(lhs,rhs,abs(lhs-rhs)))
print("s=1/2（平均）：", u@(np.where(True,1,1)*0)) if False else None
