# B 7676709180：拘束つきで、2 段目（MAG2）の 1 ステップが、流束の形（x の運動量：u の 2 組。圧力の寄与を含めて）に書けるか。
# 自由な未知数＝u の 2 組（Re u, Im u：64 個）、v は拘束で決まる（v＝−D_v⁻¹ D_u u）。ĝ=S y（y=Zᵀu_full）、MAG2 の E で ĝ を進める。u 空間の写像 P_u（64×64、m1u1=P_u u0）。
# 運動量 1_bᵀ(m1u1−m0u0)（b＝Re u・Im u の各組）が 0 ⇔ 流束の形（圧力は x の運動量を保存：Σ_i (Gp)_i=0）。局所の補正 P'_u=P_u−Σ_b w_b δ_bᵀ（w∝|δ_b|）、v は拘束で更新（拘束は厳密）。
import numpy as np, math, sys
import scipy.linalg as sla
import s39_constrained as S39
Z=S39.Z; N=S39.N; DD=S39.DD
Du=DD[:,:2*N]; Dv=DD[:,2*N:]
Fm=np.vstack([np.eye(2*N),-np.linalg.solve(Dv,Du)])           # u_full = Fm u_free（拘束を満たす）
def step(R,t0,t1,stage=2):
    j=int(math.floor(0.5*(t0+t1)))
    E=sla.expm(S39.omega(R,j,t0,t1,stage))
    S0=R.Sat(t0,j); S1=R.Sat(t1,j); ma,dm,_,_=R.piece(j); m0=ma+dm*(t0-j); m1=ma+dm*(t1-j)
    return E,S0,S1,m0,m1
def map_u(R,t0,t1,stage=2):
    E,S0,S1,m0,m1=step(R,t0,t1,stage)
    Y0=np.matmul(Z.T,Fm)                                        # y0 = Zᵀ u_full（64×64）
    Y1=np.linalg.solve(S1,np.matmul(E,np.matmul(S0,Y0)))        # y1
    U1=np.matmul(Z,Y1)[:2*N,:]                                  # u1（u の 2 組）
    P_u=m1[:2*N,None]*U1                                         # m1 u1
    return P_u,m0[:2*N],m1[:2*N],E,S0,S1
def apply_fix(P_u,m0u):
    d=np.zeros((2,2*N)); 
    for b in (0,1):
        d[b]=P_u[b*N:(b+1)*N,:].sum(axis=0); d[b][b*N:(b+1)*N]-=m0u[b*N:(b+1)*N]
    Pp=P_u.copy()
    for b in (0,1):
        w=np.abs(d[b])[:N]+np.abs(d[b])[N:]; 
        wv=np.zeros(N); wv[:]=np.abs(P_u[b*N:(b+1)*N,:]-np.diag(np.zeros(N))[:, :1]).sum(axis=1)*0   # 使わない
        # w＝質量の変わる列（δ の台）に合わせた重み（セルごとに δ の列 j の和）
        wcell=np.abs(d[b,:N])+np.abs(d[b,N:]); wcell=wcell/wcell.sum()
        Pp[b*N:(b+1)*N,:]-=np.outer(wcell,d[b])
    return Pp,d
if __name__=="__main__":
    rho=float(sys.argv[1]); ic=sys.argv[2]; a=0.0; Cs=[1/4,1/16,1/64]
    R=S39.Sys(rho); gh0,n0=S39.init_state(R,rho,ic,a); gr=S39.reference(R,gh0,a)
    g_,m0_=S39.G.init_g(ic,rho); x0=g_/np.sqrt(m0_); u0f=x0[:2*N]
    # 1 ステップ（C=1/4、段 1）：欠けの大きさ・局所性
    P_u,m0u,m1u,E,S0,S1=map_u(R,0.25,0.5); d0=P_u.sum(axis=0)
    dd=np.zeros((2,2*N))
    for b in (0,1):
        dd[b]=P_u[b*N:(b+1)*N,:].sum(axis=0); dd[b][b*N:(b+1)*N]-=m0u[b*N:(b+1)*N]
    print("rho %.0e C=1/4 段 1：‖P_u‖max %.3e、運動量の欠け |δ|max %.3e（相対 %.1e）"%(rho,np.abs(P_u).max(),np.abs(dd).max(),np.abs(dd).max()/np.abs(P_u).max()),flush=True)
    dist=lambda i,j: min((i-j)%N,(j-i)%N)
    dec=[max(abs(P_u[i,j])/max(abs(P_u[i,i]),1e-300) for i in range(2*N) for j in range(2*N) if (i//N==j//N) and dist(i%N,j%N)==r) for r in range(0,9)]
    dec2=[max(abs(P_u[i,j])/max(abs(P_u[i,i]),1e-300) for i in range(2*N) for j in range(2*N) if (i//N!=j//N) and dist(i%N,j%N)==r) for r in range(0,9)]
    print("  P_u の非対角の減衰（同じ組・距離 0..8）：",["%.1e"%x for x in dec])
    print("  P_u の組をまたぐ項の減衰（Re↔Im）：",["%.1e"%x for x in dec2])
    cols=[int(j%N) for j in np.argsort(-np.abs(dd).max(axis=0))[:6]]
    print("  δ の大きい列の位置（セル番号）：",cols)
    for fix in (False,True):
        out=[]
        for C in Cs:
            K=int(round(1/C)); u=u0f.copy(); 
            for k in range(K):
                t0,t1=a+k*C,a+(k+1)*C
                P_u,m0u,m1u,E,S0,S1=map_u(R,t0,t1)
                if fix: P_u,_=apply_fix(P_u,m0u)
                u=np.matmul(P_u,u)/m1u
            ufull=np.matmul(Fm,u); ma,dm,_,_=R.piece(0); mend=ma+dm*1.0
            yend=np.matmul(Z.T,ufull); ghe=np.matmul(R.Sat(1.0,0),yend)
            mom=[abs((mend[b*N:(b+1)*N]*ufull[b*N:(b+1)*N]).sum()-(R.piece(0)[0][b*N:(b+1)*N]*u0f[b*N:(b+1)*N]).sum())/np.abs(R.piece(0)[0][b*N:(b+1)*N]*u0f[b*N:(b+1)*N]).sum() for b in (0,1)]
            out.append((np.linalg.norm(ghe-gr)/np.linalg.norm(gh0),max(mom),abs(np.linalg.norm(ghe)/np.linalg.norm(gh0)-1),np.abs(np.matmul(DD,ufull)).max()))
        o=[math.log(out[i][0]/out[i+1][0])/math.log(Cs[i]/Cs[i+1]) for i in range(2)]
        print("rho %.0e %s 局所の補正 %s：誤差 %s 次数 %s | 運動量のずれ %s | Σmu² の変化 %s | 拘束の残差 %s"%(rho,ic,"あり" if fix else "なし",["%.2e"%x[0] for x in out],["%.2f"%x for x in o],["%.1e"%x[1] for x in out],["%.1e"%x[2] for x in out],["%.1e"%x[3] for x in out]),flush=True)
