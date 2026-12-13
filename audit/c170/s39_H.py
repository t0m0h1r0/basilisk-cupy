# D の順 181.4：運動量を戻す直交の補正 H（D の文書の式を C が実装：M_H=Q_bQ_aᵀ+(I−Q_bQ_bᵀ)(I−Q_aQ_aᵀ)、H=M_H(M_HᵀM_H)^{-1/2}）。MAG2 と MAG2H の、運動量 c_b=1_bᵀMu（u の 2 組）のずれ・誤差・Σmu² を比べる。
import numpy as np, math, sys
import scipy.linalg as sla
import s39_constrained as S39
Z=S39.Z; N=S39.N
def vb(R,t):
    j=int(math.floor(t+1e-12)); ma,dm,_,_=R.piece(j); m=ma+dm*(t-j)
    Q,sq,_,_=R.S(t,j); Si=np.matmul(Q/sq[None,:],Q.T)
    cols=[]
    for b in (0,1):
        one=np.zeros(4*N); one[b*N:(b+1)*N]=1.0
        cols.append(np.matmul(Si,np.matmul(Z.T,m*one)))
    return np.array(cols).T            # 64×2
def step_map(R,a,C,k,stage):
    U=np.eye(Z.shape[1])
    for (x,y) in S39.kinks_between(a+k*C,a+(k+1)*C):
        j=int(math.floor(0.5*(x+y))); U=np.matmul(sla.expm(S39.omega(R,j,x,y,stage)),U)
    return U
def H_of(R,U,t0,t1):
    V0,V1=vb(R,t0),vb(R,t1); A=np.matmul(U,V0); B=V1
    Qa,Ra=np.linalg.qr(A); Qb=np.matmul(B,np.linalg.inv(Ra)); n=U.shape[0]; I=np.eye(n)
    MH=np.matmul(Qb,Qa.T)+np.matmul(I-np.matmul(Qb,Qb.T),I-np.matmul(Qa,Qa.T))
    Uu,s,Vt=np.linalg.svd(MH); return np.matmul(Uu,Vt)
def run(R,gh0,a,C,useH):
    g=gh0.copy(); K=int(round(1/C))
    for k in range(K):
        U=step_map(R,a,C,k,2)
        if useH: U=np.matmul(H_of(R,U,a+k*C,a+(k+1)*C),U)
        g=np.matmul(U,g)
    return g
if __name__=="__main__":
    rho=float(sys.argv[1]); ic=sys.argv[2]; a=0.0
    R=S39.Sys(rho); gh0,n0=S39.init_state(R,rho,ic,a); gr=S39.reference(R,gh0,a)
    V0=vb(R,a); V1=vb(R,a+1.0); nb=np.linalg.norm(V0,axis=0)
    print("参照の流れの運動量のずれ ÷|v_b|‖ĝ0‖：",["%.1e"%(abs(np.dot(V1[:,b],gr)-np.dot(V0[:,b],gh0))/(nb[b]*n0)) for b in (0,1)])
    for C in (1/4,1/16,1/64):
        out=[]
        for useH in (False,True):
            g=run(R,gh0,a,C,useH)
            drift=[abs(np.dot(V1[:,b],g)-np.dot(V0[:,b],gh0))/(nb[b]*n0) for b in (0,1)]
            out.append((np.linalg.norm(g-gr)/n0,max(drift),abs(np.linalg.norm(g)/np.linalg.norm(gh0)-1)))
        print("rho %.0e %s C=1/%d：MAG2 誤差 %.3e ずれ %.1e 規範 %.1e | MAG2H 誤差 %.3e ずれ %.1e 規範 %.1e | 誤差比 %.3f"%(rho,ic,round(1/C),out[0][0],out[0][1],out[0][2],out[1][0],out[1][1],out[1][2],out[1][0]/out[0][0]),flush=True)
