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

print("拘束を L/h の所に常に付けた時の、縮めた質量の Jacobi 尺度の最小の固有値 λ_min（N=32・64）")
for rr in (1,10,1000):
    row=[]
    for th in (1e-6,1e-3,1e-2,0.03,0.1,0.2,0.3,0.5,0.7,0.9,0.999):
        lam=min(np.linalg.eigvalsh((lambda d:(d[:,None]*setup(N,th,rr,2.0)[0]*d[None,:]))(1/np.sqrt(np.diag(setup(N,th,rr,2.0)[0]))))[0] for N in (32,64))
        row.append("%g:%.3f"%(th,lam))
    print(" r=%d："%rr," ".join(row))
print("射影の組（拘束は L≤δh=h³ だけ・それより長い要素は拘束なし）の λ_min：")
for rr in (1,10,1000):
    row=[]
    for N in (32,64,128):
        d=1.0/N**2   # δ=h² （L=δh）
        vals=[]
        for th in np.geomspace(1e-9,0.999,40):
            Kc=setup(N,th,rr,d)[0]; dd=1/np.sqrt(np.diag(Kc)); vals.append(np.linalg.eigvalsh(dd[:,None]*Kc*dd[None,:])[0])
        row.append("N=%d:%.4f"%(N,min(vals)))
    print(" r=%d："%rr," ".join(row))
