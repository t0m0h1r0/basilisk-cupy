"""P-β の続き（s107）：(1) 各単項式の密度の記号 m(θ)（解析：平面波の記号）(2) 流束を作って、1 次の場での流束の定数 c＝κ−g₂ (3) 正の記号・m(0)=1 の密度の中での c の範囲（線形計画）。方式の名：CCD・周期・一様・単相・定速。"""
import numpy as np, sys
from scipy.optimize import linprog
import s107_pbeta as P
pairs6=P.pairs6
def symbols(theta):
    """平面波 u_j = e^{iθ j} の (u,z¹,z²) の記号：(1,τ1,τ2)。CCD の連立 A(θ)z=B(θ)u"""
    e=np.exp(1j*theta)
    A=np.array([[1+7/16*(e+1/e), -1/16*e+1/16/e],[9/8*(e-1/e), 1-1/8*(e+1/e)]]); B=np.array([15/16*(e-1/e),3*(e-2+1/e)])
    t=np.linalg.solve(A,B); return np.array([1,t[0],t[1]]),e
def m_of(c,theta):
    s,e=symbols(theta); v=np.concatenate([s,e*s])          # 節点 i と i+1 の 6 つの記号
    return sum(c[k]*(np.conj(v[a])*v[b]).real for k,(a,b) in enumerate(pairs6))
def flux_c(j,N=16,S=30):
    """単項式 j の密度に対する流束を最小 2 乗で作り、1 次の場での c=κ−g₂ を返す（流束が在る：残りも返す）"""
    M,T=P.build(N,S); Me=M[:,:21]; Mg=M[:,21:]
    rhs=-Me[:,j]; g,res,rk,sv=np.linalg.lstsq(Mg,rhs,rcond=None); resid=np.abs(np.dot(Mg,g)-rhs).max()
    return g,resid
def lin_values(j,g):
    b=1.0
    # e：面中心 u_{i+½}=0：u_i=−b/2・u_{i+1}=+b/2・z¹=b・z²=0
    v=np.array([-b/2,b,0,b/2,b,0]); ev=0.0
    k=pairs6.index((j[0],j[1])) if isinstance(j,tuple) else None
    return v
if __name__=='__main__':
    N=16; S=30; M,T=P.build(N,S); Me=M[:,:21]; Mg=M[:,21:]
    # 流束の最小 2 乗（全ての単項式を同時に）：Mg G = −Me
    G,res,rk,sv=np.linalg.lstsq(Mg,-Me,rcond=None); resid=np.abs(np.dot(Mg,G)+Me).max(axis=0)
    print("全ての単項式の密度に、流束が在る（最小 2 乗の残りの最大）：%.2e"%resid.max())
    # 新しい状態での検証（別の乱数）
    M2,_=P.build(N,10); r2=np.abs(np.dot(M2[:,21:],G)+M2[:,:21]).max(); print("別の乱数の状態での残りの最大 %.2e"%r2)
    # 1 次の場 u=a+bξ（b=1）：節点 i：u_i=0、z¹=1、z²=0、w=0：Y=(u,1,0,0,0)
    ev=lambda k: 0.0
    vE=np.array([-0.5,1,0,0.5,1,0])
    eval_e=np.array([vE[a]*vE[b] for a,b in pairs6])                      # 各単項式の値
    Yw=np.concatenate([np.array([k,1,0,0,0],dtype=float) for k in range(-2,3)])   # 節点 i（u_i=0）の窓：u_{i+k}=k
    eval_g=np.array([Yw[a]*Yw[b] for a,b in P.pairs25])
    cvec=eval_e-np.dot(eval_g,G)          # c_j = κ_j − g₂_j（j＝21 個の単項式）
    # 記号と質量
    th=np.linspace(0,np.pi,181)
    Msym=np.array([[m_of(np.eye(21)[k],t) for k in range(21)] for t in th])    # (θ, 単項式)
    print("単項式ごとの c と m(0)：")
    for k,(a,b) in enumerate(pairs6): print("  (%d,%d) c=%.5f m(0)=%.4f"%(a,b,cvec[k],Msym[0,k]))
    # 「½u²」： u_i² と u_{i+1}² の ¼ ずつ → c=1/24 の確認
    x=np.zeros(21); x[pairs6.index((0,0))]=0.25; x[pairs6.index((3,3))]=0.25
    print("½u² の型（¼(u_i²+u_{i+1}²)）：c = %.6f（期待 1/24=%.6f）・m(0) = %.4f"%(np.dot(x,cvec),1/24,np.dot(Msym[0],x)))
    # (u,z¹) だけの部分空間（変数 0,1,3,4）と全体：記号の張る次元・c の範囲
    uz=[k for k,(a,b) in enumerate(pairs6) if a in (0,1,3,4) and b in (0,1,3,4)]
    for name,idx in (('(u,z¹) だけ 10 個',uz),('全て 21 個',list(range(21)))):
        S_=Msym[:,idx]; sv=np.linalg.svd(S_,compute_uv=False); print("%s：総和の記号が張る次元 %d"%(name,int((sv>1e-9*sv[0]).sum())))
        # 線形計画：m(0)=1・m(θ)≥0.1 m(0)（正の記号）・c を最小/最大（x の絶対値は ±50 で有界）
        A_ub=-Msym[1:,idx]; b_ub=-0.1*np.ones(len(th)-1)*1.0
        for sgn,lab in ((1,'最小'),(-1,'最大')):
            r=linprog(sgn*cvec[idx],A_ub=A_ub,b_ub=b_ub,A_eq=Msym[:1,idx],b_eq=[1.0],bounds=[(-50,50)]*len(idx),method='highs')
            print("   c の%s（m(0)=1・m(θ)≥0.1・|係数|≤50）：%s c = %.5f"%(lab,r.status,sgn*r.fun if r.status==0 else float('nan')))
