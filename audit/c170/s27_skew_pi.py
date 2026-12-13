# 歪対称（平均の面の値）の形に、Pπ と同じ「局所の閉じた解」を作った版（C の試み。D の文に無い物：C が導いた）。
# (m u)' = ½F_in c_up − ½F_out c_dn + ½ṁ u − π（c_up・c_dn は隣の渡す値の時間平均を小区間で凍結）→ d(√m u)/dt = S/√m（m は小区間で線形）
#   v = W u_j + Xs (½F_in c_up − ½F_out c_dn − π)、W = 平均 √(m0/m) = 2(√r−1)/(r−1)、Xs = 2(1−W)/Δm（Δm→0 で 1/(2 m0)）
#   m1 u* = m0 u_j + ½Δm v + ½F_in c_up − ½F_out c_dn − π、続けて質量 m1 の内積で射影。
import numpy as np, math
import s14_own_band_model as M, s16_graded as G
import s24_ppi as P
N=M.N; Z=M.Z; nz=Z.shape[1]; n4=4*N; SH=P.SH
def skew_step(u0,rho,bps,wt='flux'):
    q=len(bps)-1
    ms=[G.mass4(rho,t) for t in bps]; Fo=[P.fluxes(rho,bps[j],bps[j+1]) for j in range(q)]
    Fi=[np.matmul(SH,f) for f in Fo]
    W=[];Xs=[];dm=[]
    for j in range(q):
        r=ms[j+1]/ms[j]; d=r-1.0; big=np.abs(d)>1e-8
        Wj=np.ones_like(r); Wj[big]=2*(np.sqrt(r[big])-1)/d[big]
        Dm=ms[j+1]-ms[j]; Xj=np.where(big,2*(1-Wj)/np.where(big,Dm,1.0),0.5/ms[j])
        W.append(Wj); Xs.append(Xj); dm.append(Dm)
    sfi=sum(Fi); sfo=sum(Fo)
    Tup=[np.matmul(np.diag(Fi[k]/np.where(sfi>0,sfi,1.0)),SH) for k in range(q)]
    Tdn=[np.matmul(np.diag(Fo[k]/np.where(sfo>0,sfo,1.0)),SH.T) for k in range(q)]
    I=np.eye(n4); A=[I]; B=[[np.zeros((n4,n4)) for _ in range(q)]]; Pj=[]
    for j in range(q):
        m2=ms[j+1]; Pj.append(np.matmul(Z,np.linalg.solve(np.matmul(Z.T*m2[None,:],Z),Z.T*m2[None,:])))
    for j in range(q):
        pre=Pj[j]/ms[j+1][None,:]
        Aj=np.matmul(pre*ms[j][None,:],A[j]); Bj=[np.matmul(pre*ms[j][None,:],B[j][k]) for k in range(q)]
        for k in range(q): Bj[k]=Bj[k]+np.matmul(pre*(0.5*Fi[j])[None,:],Tup[k])-np.matmul(pre*(0.5*Fo[j])[None,:],Tdn[k])
        Bj[j]=Bj[j]+pre*(0.5*dm[j])[None,:]
        A.append(Aj); B.append(Bj)
    nu=q*nz; Mx=np.zeros((nu,nu)); rhs=np.zeros(nu)
    for j in range(q):
        Zx=Z.T/Xs[j][None,:]; row=slice(j*nz,(j+1)*nz)
        for k in range(q):
            # Zᵀ[ Xs^{-1}(Z y_j − W u_j) − (½Fi c_up − ½Fo c_dn) ]=0
            src=np.matmul(Z.T*(0.5*Fi[j])[None,:],np.matmul(Tup[k],Z))-np.matmul(Z.T*(0.5*Fo[j])[None,:],np.matmul(Tdn[k],Z))
            blk=-src-np.matmul(Zx*W[j][None,:],np.matmul(B[j][k],Z))
            if k==j: blk=blk+np.matmul(Zx,Z)
            Mx[row,k*nz:(k+1)*nz]=blk
        rhs[row]=np.matmul(Zx*W[j][None,:],np.matmul(A[j],u0))
    y=np.linalg.solve(Mx,rhs); vs=[np.matmul(Z,y[k*nz:(k+1)*nz]) for k in range(q)]
    return np.matmul(A[q],u0)+sum(np.matmul(B[q][k],vs[k]) for k in range(q))
def run_skew(rho,ic,C,mk,a=0.0):
    g,m0=G.init_g(ic,rho); u=g/np.sqrt(m0)
    assert np.abs(np.matmul(M.DD,u)).max()<1e-9
    K=int(round(1/C)); n=0
    for k in range(K):
        bps=mk(a+k*C,a+(k+1)*C); u=skew_step(u,rho,bps); n+=len(bps)-1
    return u*np.sqrt(G.mass4(rho,a+1.0)), n/K
