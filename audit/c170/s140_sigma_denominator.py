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
print("N=32・r=1000（重い相が先の要素に拘束）：L/h を 0 の横切り（1/2001=5.0e-4）の前後に走査。σ̂h と実際のスペクトル半径 ρ(K⁻¹R)h")
N=32; delta=1.0/N**2
for rr in (1000,):
    for th in (3e-4,4.5e-4,4.96e-4,4.99e-4,5.0e-4,5.05e-4,5.28e-4,7e-4,9e-4):
        Kc,A,R,h=setup(N,th,rr,delta)
        lam=np.abs(np.linalg.eigvals(np.linalg.solve(Kc,R))).max()*h
        print("  L/h=%.2e  行和の最小=%+.2e 対角の最小=%.2e｜ρh=%.1f｜σ̂h 現行=%.3g max(行和,対角)=%.3g 対角=%.3g"%(th,(Kc.sum(1)).min(),np.diag(Kc).min(),lam,sig(Kc,A,h,"現行"),sig(Kc,A,h,"max(行和,対角)"),sig(Kc,A,h,"対角")))
print("\n案 max(行和,対角) と 案 対角 が、実際のスペクトル半径の上限になるか（σ̂/ρ の最小）と、過大さ（最大）：N=32〜256・r=1・10・1000・L/h を 1e-6〜0.5 の 40 点")
for mode in ("max(行和,対角)","対角"):
    for rr in (1,10,1000):
        lo=1e9; hi=0
        for N in (32,64,128,256):
            dl=1.0/N**2
            for th in np.geomspace(1e-6,0.5,40):
                Kc,A,R,h=setup(N,th,rr,dl)
                lam=np.abs(np.linalg.eigvals(np.linalg.solve(Kc,R))).max()*h
                s=sig(Kc,A,h,mode); lo=min(lo,s/lam); hi=max(hi,s/lam)
        print("  %s r=%d：σ̂/ρ の最小 %.2f・最大 %.1f"%(mode,rr,lo,hi))
