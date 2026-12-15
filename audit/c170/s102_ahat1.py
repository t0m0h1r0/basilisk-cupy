"""(あ-1) 条件の自前の導出の数値の裏付け（#640 B 7723215993 の 2 節）。方式の名：CCD の端の閉じ方（S-α2b の設定：p=1・幅 2・τ⁰ 独立）：内部の 2 行はライブラリ・端の 3 行は D の θ=½ の行（D 7717010538 の θ=0.500）・1 次元・輸送 u̇=−U D u。
導出（D の式は見ない）：エネルギー等式 H D + DᵀH = B（B＝境界の項）に D1=0 を適用すると Dᵀ(H1)=B1。H1（行の和）は D で決まる。積分の形の発散の随伴の重み w（(A0)）が H1 に等しい事を求めると、必要条件 Dᵀw = B1。
この台本：Dᵀw−B1 の残りを、(1) 相ごと（各相が自分のトレース）(2) 2 つの相を 1 つのトレースで繋いだ鎖（τ の時間変化を左の相の τ¹／右の相の τ¹／平均 で取る）で測る。重み w：内部の節点 1・端の節点 (1+θ)/2・トレース θ/2（その相の側の寄与）… 繋いだ鎖では、トレース 1/2。ρ=1・θ=½。"""
import numpy as np
n=24
rows=np.array([[-1.853777440476,-1.024046813000,-0.166935346547,5.513238695430,0,0,-3.659461254954,1.0]])  # 第 3 行（τ¹ の行）だけは別途
R=np.array([[+1.104880585458,+0.522622650219,+0.075570990335,-0.269396455935,1,0,-0.835484129522,0],[-3.015608400689,-1.153647296983,-0.131866935499,+6.739530608101,0,1,-3.723922207412,0],[-1.853777440476,-1.024046813000,-0.166935346547,+5.513238695430,0,0,-3.659461254954,1]])
th=0.5
def chain(nA,nB,tau_rule):
    """w=(τ_L, u^A_1..u^A_nA, τ_I, u^B_1..u^B_nB, τ_R)。各相は自分の端の 3 行（右端は D の行、左端は鏡）。内部は CCD の 2 行。未知 z¹,z² (全節点)・τ¹_L,τ¹_Ia,τ¹_Ib,τ¹_R。"""
    N=nA+nB; nw=N+3; nz=2*N+4
    iw=lambda i: i                 # w の添字：τ_L=0, A: 1..nA, τ_I=nA+1, B: nA+2..nA+1+nB, τ_R=nw−1
    nodes=list(range(1,nA+1))+list(range(nA+2,nA+2+nB))          # 節点の w の添字
    pos={w:k for k,w in enumerate(nodes)}                       # 節点 k
    iz1=lambda k: k; iz2=lambda k: N+k
    iTL,iTIa,iTIb,iTR=2*N,2*N+1,2*N+2,2*N+3
    A=np.zeros((nz,nz)); B=np.zeros((nz,nw)); r=0
    A_nodes=range(0,nA); B_nodes=range(nA,N)
    def interior(k0,k1,lo,hi):                      # 相の節点 lo..hi−1 のうち、両隣が相の中にある節点
        nonlocal r
        for k in range(lo+1,hi-1):
            wk=nodes[k]; wm=nodes[k-1]; wp=nodes[k+1]
            A[r,iz1(k)]+=1; A[r,iz1(k-1)]+=7/16; A[r,iz1(k+1)]+=7/16; A[r,iz2(k+1)]+=-1/16; A[r,iz2(k-1)]+=1/16; B[r,wp]+=15/16; B[r,wm]+=-15/16; r+=1
            A[r,iz2(k)]+=1; A[r,iz2(k-1)]+=-1/8; A[r,iz2(k+1)]+=-1/8; A[r,iz1(k+1)]+=9/8; A[r,iz1(k-1)]+=-9/8; B[r,wp]+=3; B[r,wk]+=-6; B[r,wm]+=3; r+=1
    interior(0,0,0,nA); interior(0,0,nA,N)
    def right_end(kN,kN1,wtau,itau):               # 相の右端：節点 N−1=kN1, N=kN
        nonlocal r
        for c in R:
            A[r,iz1(kN1)]+=c[1]; A[r,iz2(kN1)]+=c[2]; A[r,iz1(kN)]+=c[4]; A[r,iz2(kN)]+=c[5]; A[r,itau]+=c[7]
            B[r,nodes[kN1]]+=-c[0]; B[r,nodes[kN]]+=-c[3]; B[r,wtau]+=-c[6]; r+=1
    def left_end(k1,k2,wtau,itau):                 # 鏡
        nonlocal r
        for c in R:
            A[r,iz1(k2)]+=-c[1]; A[r,iz2(k2)]+=c[2]; A[r,iz1(k1)]+=-c[4]; A[r,iz2(k1)]+=c[5]; A[r,itau]+=-c[7]
            B[r,nodes[k2]]+=-c[0]; B[r,nodes[k1]]+=-c[3]; B[r,wtau]+=-c[6]; r+=1
    left_end(0,1,0,iTL); right_end(nA-1,nA-2,nA+1,iTIa); left_end(nA,nA+1,nA+1,iTIb); right_end(N-1,N-2,nw-1,iTR)
    assert r==nz,(r,nz)
    Z=np.linalg.solve(A,B)
    D=np.zeros((nw,nw)); D[0]=Z[iTL]; D[nw-1]=Z[iTR]
    for k,wk in enumerate(nodes): D[wk]=Z[iz1(k)]
    D[nA+1]={'A':Z[iTIa],'B':Z[iTIb],'avg':0.5*(Z[iTIa]+Z[iTIb])}[tau_rule]
    return D,nodes,nA,N,nw
def weights(nodes,nA,N,nw,coupled):
    w=np.zeros(nw)
    for wk in nodes: w[wk]=1.0
    w[1]=(1+th)/2; w[nA]=(1+th)/2; w[nA+2]=(1+th)/2; w[nw-2]=(1+th)/2         # 端の節点
    w[0]=th/2; w[nw-1]=th/2; w[nA+1]=0.5                                         # トレース（繋いだ鎖：両側の寄与の和 θ/2+(1−θ)/2=1/2）
    return w
for rule in ('A','B','avg'):
    D,nodes,nA,N,nw=chain(14,14,rule); w=weights(nodes,nA,N,nw,True)
    Bm=np.zeros(nw); Bm[nw-1]=1; Bm[0]=-1                       # 外端の境界の項（右 +1・左 −1）。界面は内部：境界の項なし
    r=np.dot(D.T,w)-Bm
    print("繋いだ鎖（τ_I の時間変化を %s の相の τ¹ から）：|D1|=%.1e｜Dᵀw−B1：外端の端の節点・トレース・界面の周り の残り："%(rule,np.abs(np.dot(D,np.ones(nw))).max()),np.round(r[[0,1,2,nA-1,nA,nA+1,nA+2,nA+3,nw-3,nw-2,nw-1]],4))
