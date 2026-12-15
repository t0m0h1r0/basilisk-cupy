"""D の 0a.1（定理 B は、界面の値の列を足しても通る）の自前の確かめ（#640、D 7721286042）。方式の名：読み W̃ の構造の代数（s92 と同じ陽な 3 点差分の比較の模型・CCD の連立は通さない）。
やり方：s92 の W̃（切られた部分 θ・純相 m 個・両端）に、両端の界面の点の自由度 Γ_L・Γ_R（位置 ξ=端の座標・体積 0）を足す。足した列は、端の近くの行に、(R1)(R3) を壊さない（行ごとに [1,ξ] に直交する）乱数の局所の項として入れる。
質量は対角（M_t/ρ = diag(列の和 μ)）：(R2) を満たす。(R2′) の欠けと ξᵀCξ（C=diag(μ)−diag(vol)）を、塊の長さ m で測る。"""
import numpy as np
exec(open('s92_gamma7.py').read().split("for th in (0.25")[0])
def aug(m,th,seed,amp=0.3):
    W,x,vol=build(m,th,th); n=m+2; rng=np.random.default_rng(seed)
    N=n+2; xe=np.concatenate([x,[0.0, x[-1]+th/2]])      # Γ_L：x=0（左の端）・Γ_R：右の端の座標
    xR_int=th+m+th                                       # 右の界面の座標
    xe[n+1]=xR_int; xe[n]=0.0
    We=np.zeros((N,N)); We[:n,:n]=W; vole=np.concatenate([vol,[0.0,0.0]])
    one=np.ones(N)
    for rows,gam,cols in (((0,1,2),n,(0,1,2,3)),((n-1,n-2,n-3),n+1,(n-1,n-2,n-3,n-4))):
        for j in rows:
            idx=[gam]+list(cols); A=np.vstack([one[idx],xe[idx]]); v=rng.normal(0,amp,len(idx))
            v=v-np.dot(A.T,np.linalg.solve(np.dot(A,A.T),np.dot(A,v)))               # [1,ξ] に直交
            We[j,idx]+=v
    return We,xe,vole
for th in (0.25,0.5,0.75):
    for m in (20,40,80):
        We,xe,vole=aug(m,th,seed=3); N=len(xe)
        r1=np.abs(np.dot(We,np.ones(N))-vole).max(); r3=np.abs(np.dot(We,xe)-vole*xe).max()
        mu=np.dot(We.T,np.ones(N)); C=mu-vole; n=N-2
        left=np.zeros(N,bool); left[:N//2-1]=True; left[n]=True       # 左の端の分（節点の前半 ＋ Γ_L）
        e_L=(C[left]*xe[left]).sum(); e_R=(C[~left]*xe[~left]).sum()
        d=np.dot(We.T,xe)-mu*xe; dL=d[left].sum(); dR=d[~left].sum()
        print("θ=%.2f m=%2d｜(R1)(R3) %.0e %.0e｜端ごとの Σ(μ−vol)ξ：%.5f・%.5f｜(R2′) の欠けの端ごとの和：%.5f・%.5f｜ξᵀCξ=%.4f（長さ/12=%.4f）｜μ_Γ=%.3f"%(th,m,r1,r3,e_L,e_R,dL,dR,(xe*C*xe).sum(),(xe[n-1]-xe[0])/12,mu[n]))
# 対照：質量の対称性を外す（M_t/ρ = W̃ᵀ）と、(R2)(R2′) が同時に厳密に満たせる
We,xe,vole=aug(40,0.5,seed=3); N=len(xe); M=We.T.copy()
print("対照（非対称 M_t/ρ=W̃ᵀ を許す）：(R2) 残り %.1e・(R2′) 残り %.1e｜M の非対称性 %.2e"%(np.abs(np.dot(M,np.ones(N))-np.dot(We.T,np.ones(N))).max(),np.abs(np.dot(M,xe)-np.dot(We.T,xe)).max(),np.abs(M-M.T).max()))
