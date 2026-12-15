# A 7746731671：σ̂ の分母（縮めた質量の行和）の 0 の横切りと、直しの案の確かめ（拘束の部分空間の行列で）
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    from s127_p2_numeric import assemble, condense, U
def setup(N,theta_heavy_L,rr,delta):
    h=1.0/N; X1=(N//4)*h-theta_heavy_L*h   # 先の要素 [X1, 節点]：長さ L=theta*h（重い相）
    X2=0.5+0.3*h
    pts=np.sort(np.concatenate([np.arange(N)*h,[X1,X2]]))
    vel=np.array([U if (abs(p-X1)<1e-14 or abs(p-X2)<1e-14) else 0.0 for p in pts]); M=len(pts)
    rho=np.ones(M); i1=int(np.argmin(abs(pts-X1))); i2=int(np.argmin(abs(pts-X2))); rho[i1:i2]=rr
    K,R,Kd=assemble(pts,vel,rho)
    tiny=[i1] if theta_heavy_L<=delta else []
    Kc,Rc,Kdc,T=condense(K,R,Kd,pts,vel,tiny)
    return Kc,Rc+Kdc,Rc,h
def sig(Kc,A,h,mode):
    kl=Kc.sum(1); dg=np.diag(Kc)
    if mode=="現行": D=np.where(kl>0,kl,np.abs(dg))
    elif mode=="max(行和,対角)": D=np.maximum(kl,dg)
    elif mode=="対角": D=dg
    return 3*(np.abs(A).sum(1)/D).max()*h

mn=1e9; mx=0
for rr in (1,10,1000):
    for N in (32,64):
        for th in np.geomspace(1e-6,0.5,25):
            Kc,A,R,h=setup(N,th,rr,1.0/N**2)
            d=1/np.sqrt(np.diag(Kc)); B=d[:,None]*A*d[None,:]
            sg=2.2*np.sqrt(np.abs(B).sum(1).max()*np.abs(B).sum(0).max())*h
            lam=np.abs(np.linalg.eigvals(np.linalg.solve(Kc,R))).max()*h
            mn=min(mn,sg/lam); mx=max(mx,sg/lam)
print("新しい σ̂=2.2·√(max 行和|B|·max 列和|B|)（B=D^{-1/2}AD^{-1/2}・D=縮めた質量の対角）／ρ(K⁻¹R)：最小 %.2f・最大 %.1f（r=1・10・1000・N=32・64・L/h=1e-6〜0.5）"%(mn,mx))
# L/h を 0 の横切り付近で
Kc,A,R,h=setup(32,4.99e-4,1000,1.0/32**2); d=1/np.sqrt(np.diag(Kc)); B=d[:,None]*A*d[None,:]
print("N=32・r=1000・L/h=4.99e-4（旧の分母が 0 を横切る所）：新しい σ̂h=%.3g・ρh=%.3g"%(2.2*np.sqrt(np.abs(B).sum(1).max()*np.abs(B).sum(0).max())*h,np.abs(np.linalg.eigvals(np.linalg.solve(Kc,R))).max()*h))
