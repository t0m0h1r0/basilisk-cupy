import numpy as np, math, sys
import scipy.linalg as sla
import s35_magnus as S35, s41_flux_form_core as FF, s41_banded_fix as BF
import s14_own_band_model as MM
N=S35.N; rho=1e3; C=1/16; a=0.0; k=1
R0=S35.Ring(rho); t0,t1=a+k*C,a+(k+1)*C; j=0
# (1) A1m（Cayley）：Ω=S^{-1}LS^{-1}、S=½(√m0+√m1)。運動量の保存の欠け・直交・帯の局所性
m0=R0.m0(t0); m1=R0.m0(t1); F=MM.flux(m0,m1,t1-t0); L=MM.ringL(F,0.0); S=0.5*(np.sqrt(m0)+np.sqrt(m1))
Om=(L/S[:,None])/S[None,:]
E=np.matmul(np.linalg.inv(np.eye(N)-0.5*Om),np.eye(N)+0.5*Om)
P=np.sqrt(m1)[:,None]*E*np.sqrt(m0)[None,:]
print("A1m（Cayley）：Ω の歪対称 %.1e、E の直交 %.1e、列の和の欠け max|1ᵀP−1ᵀM0|÷‖P‖ = %.1e、Ω s − d の残差 %.1e"%(np.abs(Om+Om.T).max(),np.abs(np.matmul(E.T,E)-np.eye(N)).max(),np.abs(P.sum(axis=0)-m0).max()/np.abs(P).max(),np.abs(np.matmul(Om,S)-(np.sqrt(m1)-np.sqrt(m0))).max()))
dist=lambda i,jj: min((i-jj)%N,(jj-i)%N)
print("  A1m の P の非対角の減衰（距離 0..8）：",["%.1e"%max(abs(P[i,jj])/max(abs(P[i,i]),1e-300) for i in range(N) for jj in range(N) if dist(i,jj)==r) for r in range(9)])
# (2) 帯幅 2 の補正つき exp：局所性（流束の係数の減衰）
E2,res,gm,m0b,m1b=BF.fixed_step(R0,j,t0,t1)
P2=np.sqrt(m1b)[:,None]*E2*np.sqrt(m0b)[None,:]; c=FF.flux_coef(P2)
print("帯幅 2 の補正：列の和の欠け %.1e、‖Γ‖max %.1e"%(np.abs(P2.sum(axis=0)-m0b).max()/np.abs(P2).max(),gm))
print("  P の非対角の減衰：",["%.1e"%max(abs(P2[i,jj])/max(abs(P2[i,i]),1e-300) for i in range(N) for jj in range(N) if dist(i,jj)==r) for r in range(9)])
print("  流束の係数 |c_ij| の距離への減衰：",["%.1e"%max(abs(c[i,jj]) for i in range(N) for jj in range(N) if dist(i,jj)==r) for r in range(9)])
# ゲージ：流束は、定数の関数 κ(u) の分だけ決まらない（周期の環で、起点の取り方）。列ごとに i の平均を引いた（平均のゲージ）係数の減衰
for name,cc in (("起点のゲージ",c),("平均のゲージ",c-c.mean(axis=0,keepdims=True))):
    print("  %s：|c_ij| の距離（i と j）への減衰："%name,["%.1e"%max(abs(cc[i,jj]) for i in range(N) for jj in range(N) if dist(i,jj)==r) for r in range(9)])
# 運動量が動く所：|P−M0 の非対角| の列 j ごとの大きさ（j の質量の変化）
moved=np.abs(P2-np.diag(np.diag(P2))).sum(axis=0)
print("  運動量が動く列 j の上位（質量の変化 |m1−m0| の上位と比べる）：",[int(x) for x in np.argsort(-moved)[:8]],[int(x) for x in np.argsort(-np.abs(m1b-m0b))[:8]])
# 最短経路のルーティング：j から k へ動く運動量 P_kj u_j は、環の最短経路の面だけを通る（周期の環の継ぎ目で、遠回りさせない）
def flux_shortest(P):
    n=P.shape[0]; cc=np.zeros((n,n))            # F_{i+½}=Σ_j cc[i,j] u_j、面 i＝セル i と i+1 の間（正＝i→i+1 への運動量）
    for j in range(n):
        for k in range(n):
            if k==j: continue
            fw=(k-j)%n
            if fw<=n//2:                          # 前向き：j→j+1→…→k：面 j,…,k−1 を通る
                for i in range(fw): cc[(j+i)%n,j]+=P[k,j]
            else:                                  # 後ろ向き：面 j−1,…,k を通る（負の向き）
                for i in range(n-fw): cc[(j-1-i)%n,j]-=P[k,j]
    return cc
cs=flux_shortest(P2); u=np.random.default_rng(1).normal(size=N); F=np.matmul(cs,u)
lhs=np.matmul(P2,u)-m0b*u; rhs=np.roll(F,1)-F
print("最短経路の流束：検算 |(m1u1−m0u0) − (F_{i−½}−F_{i+½})|max = %.1e"%np.abs(lhs-rhs).max())
print("  |c_ij| の距離（面 i と源 j）への減衰：",["%.1e"%max(abs(cs[i,jj]) for i in range(N) for jj in range(N) if min((i-jj)%N,(jj-i)%N)==r) for r in range(9)])
