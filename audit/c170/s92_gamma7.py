"""S-γ7 の読み W̃ の自前の確かめ（#640、B 7718623690 の 3 節）：(R1)(R3)・列の和 μ・端ごとの Σ(μ−vol)ξ・(R2) 後の (R2′) の欠け δ・定理 B の筋。
方式の名：発散は MAC の積分の形、CCD は読みの中にだけ入る形のうち、**最も簡単な作り**（内部の 2 階の微分 z² を、CCD でなく陽な 3 点の差分に替えた比較の模型：CCD の連立は通していない）。
設定は D の文書の語（層の模型・1 つの相の塊・切られた部分の幅 θ_L h・θ_R h・位置 ξ・体積 vol）だけ。読み：W̃_row_j = vol_j(v_j + (h²/24) z²_j)、z²_j = 不等間隔の 3 点の 2 階の差分（切られた行は片側 (0,1,2)）。h=1。
定理 B の筋は D の文を開く前に自前で：ξᵀW̃ᵀξ を 2 通り（(R3) と (R2′)）で書くと ξᵀCξ=0（C=M_t/ρ−diag(vol)）。端ごとの項が長さに比例しない事が矛盾の根。"""
import numpy as np
def d2row(x,j,idx):
    a,b,c=[x[i] for i in idx]; w=np.array([2/((b-a)*(c-a)),-2/((b-a)*(c-b)),2/((c-a)*(c-b))])*np.array([1,0,0])  # 仮
    # 3 点 (a,b,c) の 2 階の差分の係数（任意の点で）：f''≈ 2[f_a/((a-b)(a-c)) + f_b/((b-a)(b-c)) + f_c/((c-a)(c-b))]
    co=np.array([2/((a-b)*(a-c)),2/((b-a)*(b-c)),2/((c-a)*(c-b))]); return co
def build(m,thL,thR):
    # 位置：左の切られた部分（中心 thL/2・体積 thL）、純相 m 個（中心 thL+0.5+k）、右の切られた部分（体積 thR）
    x=[thL/2]+[thL+0.5+k for k in range(m)]; x.append(thL+m+thR/2); vol=np.array([thL]+[1.0]*m+[thR]); n=m+2; x=np.array(x)
    W=np.zeros((n,n))
    for j in range(n):
        if j==0: idx=(0,1,2)
        elif j==n-1: idx=(n-3,n-2,n-1)
        else: idx=(j-1,j,j+1)
        co=d2row(x,j,idx); W[j,j]+=1.0
        for c,i in zip(co,idx): W[j,i]+=c/24
        W[j,:]*=vol[j]
    return W,x,vol
for th in (0.25,0.5,0.75):
    m=40; W,x,vol=build(m,th,th); n=m+2
    r1=np.abs(np.dot(W,np.ones(n))-vol).max(); r3=np.abs(np.dot(W,x)-vol*x).max()
    mu=np.dot(W.T,np.ones(n)); half=n//2
    S0=((mu-vol)[:half]).sum(); S1=((mu-vol)[:half]*x[:half]).sum(); S1r=((mu-vol)[half:]*x[half:]).sum()
    d=np.dot(W.T,x)-mu*x; D0=d[:half].sum(); D0r=d[half:].sum()
    # 定理 B の筋：ξᵀCξ（M_t=μ ρ 込み：C=diag(μ−vol)）の値を塊の長さ m で
    xi=x; XCX=(xi*(mu-vol)*xi).sum()
    print("θ=%.2f｜(R1) %.1e・(R3) %.1e｜μ(切られた)=%.4f・隣=%.4f｜左：Σ(μ−vol)=%.1e・Σ(μ−vol)ξ=%.5f（−1/24=%.5f）｜右 Σ(μ−vol)ξ=%.5f｜(R2′) の欠け Σδ 左=%.5f・右=%.5f（±1/12=%.5f）｜ξᵀCξ=%.4f（m=%d）"%(th,r1,r3,mu[0],mu[1],S0,S1,-1/24,S1r,D0,D0r,1/12,XCX,m))
# ξᵀCξ が塊の長さに比例して増える（矛盾の根）：m を変える
th=0.5
for m in (20,40,80):
    W,x,vol=build(m,th,th); mu=np.dot(W.T,np.ones(m+2)); print("  θ=0.5 m=%d：ξᵀCξ=%.4f（(x_R−x_L)/12=%.4f）"%(m,(x*(mu-vol)*x).sum(),(x[-1]-x[0])/12))
# 既知の答え：周期・端なし（一様の間隔）：μ=1・δ=0
nn=24; Wp=np.zeros((nn,nn))
for j in range(nn): Wp[j,j]+=1; Wp[j,(j-1)%nn]+=1/24; Wp[j,(j+1)%nn]+=1/24; Wp[j,j]+=-2/24
xp=np.arange(nn)*1.0; print("周期・端なし：μ−1 の最大 %.1e"%np.abs(np.dot(Wp.T,np.ones(nn))-1).max())
