# C の独立の確かめ（D の台本を使わずに）：#518 135 節 補題 167-1・命題 167-2・補題 167-3・定理 167-4 と K5・補題 112-2 の型
import numpy as np
rng=np.random.default_rng(21)
MM=lambda *a: __import__('functools').reduce(np.matmul,a)
# ---- (1) 補題 167-1：Σ_i ũ_i (N_i) − RHS = −½F(g−ũ_0)² + F[δᵀKδ + ½(cᵀδ)²]  （任意の K, c）
n=9; F=1.7
mx=0
for _ in range(2000):
    K=rng.normal(size=(n-1,n-1)); c=rng.normal(size=n-1); u=rng.normal(size=n); g=rng.normal()
    d=u[1:]-u[:-1]; mu=(u[1:]+u[:-1])/2; uh=mu+np.matmul(K,d); w=u[-1]+np.dot(c,d)
    # 制御体積 i：N_i = F(入る面の値 − 出る面の値)。面 j（内部）は i=j と j+1 の間。入る側の面 g は i=0 の左、出る側 ŵ は i=n-1 の右
    face_in=np.concatenate([[g],uh]); face_out=np.concatenate([uh,[w]])
    lhs=F*np.sum(u*(face_in-face_out)); rhs=0.5*F*g**2-0.5*F*w**2
    pred=-0.5*F*(g-u[0])**2+F*(np.dot(d,np.matmul(K,d))+0.5*np.dot(c,d)**2)
    # 補題の式は「(I) の左辺 − 右辺」ではなく、c≠0 のとき ŵ = ũ_{n-1}+cᵀδ を出る側にしての値：左辺−右辺 の符号と形を比べる
    # 実際の式：−½(g−ũ0)² + ½(ŵ−ũ_{n−1})² + δᵀKδ（証明の最後の式）。ここで ½(ŵ−ũ_{n−1})² = ½(cᵀδ)²
    mx=max(mx,abs((lhs-rhs)-pred))
print("(1) 補題 167-1 の式の差（乱数 2000 組）の最大 %.2e"%mx)
# ---- (2) 命題 167-2：反射対称な周期の面の値 → K_per は歪対称の巡回行列、小行列も歪対称 ⇒ δᵀKδ = 0、c=0 で (I) は等号つき
Np=64; a=np.array([0.55,-0.1,0.04,-0.01]); a=a/ (2*a.sum())  # Σ 2 a_m = 1
def face_val_matrix(Np):
    S=np.zeros((Np,Np))   # 面 j（セル j と j+1 の間）の値 = Σ_m a_m (u_{j-m}+u_{j+1+m})
    for j in range(Np):
        for m,am in enumerate(a):
            S[j,(j-m)%Np]+=am; S[j,(j+1+m)%Np]+=am
    return S
S=face_val_matrix(Np)
# δ_j = u_{j+1} − u_j（周期）。û − μ = K δ となる K を求める：D = 差分、û−μ を δ の線形で
Dm=np.zeros((Np,Np))
for j in range(Np): Dm[j,(j+1)%Np]+=1; Dm[j,j]-=1
Mu=np.zeros((Np,Np))
for j in range(Np): Mu[j,j]+=.5; Mu[j,(j+1)%Np]+=.5
R=S-Mu   # 定数に対して 0：R = K D となる K（D は階数 Np−1）。最小ノルムの解
K=np.matmul(R,np.linalg.pinv(Dm))
print("(2) K の歪対称の度合い |K+Kᵀ| 最大 %.2e"%np.abs(K+K.T).max())
n=10; Ksub=K[:n-1,:n-1]
print("    小行列の |K+Kᵀ| 最大 %.2e"%np.abs(Ksub+Ksub.T).max())
# 構成：内部の値を切り口の外へ端の値のまま定数で延ばす → 内部の面の値は延ばした線の上の周期の式
u=rng.normal(size=n); ext=np.concatenate([np.full(Np//2-n//2,u[0]),u,np.full(Np-n-(Np//2-n//2),u[-1])])
uh_full=np.matmul(S,ext); off=Np//2-n//2
uh=uh_full[off:off+n-1]
g=rng.normal(); F=1.0
face_in=np.concatenate([[g],uh]); face_out=np.concatenate([uh,[u[-1]]])
lhs=F*np.sum(u*(face_in-face_out)); rhs=.5*F*g**2-.5*F*u[-1]**2
print("    構成の (I)：左辺−右辺 = %.10f ，−½F(g−ũ0)² = %.10f"%(lhs-rhs,-.5*F*(g-u[0])**2))
# ---- (3)(4) 補題 167-3 / 定理 167-4 の代数：M = K+Kᵀ+ccᵀ ≤ 0 ，1ᵀM1 = 0 ⇒ M1 = 0
M=-np.eye(6)+0.0; v=rng.normal(size=6); M=-np.matmul(v.reshape(-1,1),v.reshape(1,-1))   # 半負定値（階数 1）
one=np.ones(6)
w=np.linalg.eigvalsh(M); print("(3) 半負定値の例で 1ᵀM1 = 0 になるのは 1⊥v の時：",)
v=v-np.dot(v,one)/6*one; M=-np.outer(v,v); print("    1ᵀM1 = %.1e ，|M1| = %.1e"%(one@M@one if False else np.dot(one,np.matmul(M,one)),np.abs(np.matmul(M,one)).max()))
# ---- (5) K5：4 次の中心の式 (−u_{j−1}+7u_j+7u_{j+1}−u_{j+2})/12 、端の面を 2 点の平均に：K 対称部分の最大固有値
for n in (8,16,40):
    nf=n-1; K=np.zeros((nf,nf))
    for j in range(1,nf-1): K[j,j-1]=1/12; K[j,j+1]=-1/12
    sym=(K+K.T)/2; print("(5) n=%d：K の対称部分の最大固有値 %.6f（1/24 = %.6f）"%(n,np.linalg.eigvalsh(sym).max(),1/24))
# ---- (6) 補題 112-2 の型：流束が線に沿って変わる時、K が歪対称でも対称部分 (FK−KF)/2 は 0 でない
K=np.zeros((nf,nf)); 
for j in range(nf):
    for m in (1,2,3):
        if j-m>=0: K[j,j-m]+=0.1/m
        if j+m<nf: K[j,j+m]-=0.1/m
print("(6) K 歪対称：|K+Kᵀ| = %.1e"%np.abs(K+K.T).max())
Fd=np.diag(1+0.5*rng.uniform(size=nf))
sym=(np.matmul(Fd,K)+np.matmul(Fd,K).T)/2
ev=np.linalg.eigvalsh(sym); print("    F 一様でない：δᵀFKδ の対称部分の固有値の幅 [%.4f, %.4f]（符号不定）"%(ev.min(),ev.max()))
Fu=np.eye(nf)*1.3; sym=(np.matmul(Fu,K)+np.matmul(Fu,K).T)/2; print("    F 一様：対称部分の最大 %.1e"%np.abs(sym).max())
