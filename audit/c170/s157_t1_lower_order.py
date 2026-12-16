# T1：除去の必要条件の確認：行の厳密さの次数（P5→P4→P3…）を下げると、A(θ) の σ_min(θ→0) は有界になるか（最小ノルムの行の族・N=16）
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
def row_family_q(xm,x0,xp,which,h,q):
    xs=np.array([xm,x0,xp]); Mx=[]
    for k in range(q+1):
        row=[]
        for p in range(3): row.append((xs[p]-x0)**k)
        for p in range(3): row.append(h*(k*(xs[p]-x0)**(k-1) if k>=1 else 0.0))
        for p in range(3): row.append(h*h*(k*(k-1)*(xs[p]-x0)**(k-2) if k>=2 else 0.0))
        Mx.append(row)
    Mx=np.array(Mx); norm=np.zeros(9); norm[4 if which==1 else 7]=1
    Aeq=np.vstack([Mx,norm]); beq=np.zeros(q+2); beq[-1]=1
    return np.linalg.lstsq(Aeq,beq,rcond=None)[0]
def sigma_min(N,theta,q):
    h=1.0/N; k=N//4; xs=list(np.arange(N)*h); xs.insert(k+1,k*h+theta*h); xs=np.array(xs); M=len(xs)
    A=np.zeros((2*M,2*M))
    for j in range(M):
        xm,x0,xp=xs[(j-1)%M],xs[j],xs[(j+1)%M]
        if j==0: xm-=1.0
        if j==M-1: xp+=1.0
        for which in (1,2):
            c=row_family_q(xm,x0,xp,which,h,q); r=2*j+(which-1)
            for p,jj in enumerate(((j-1)%M,j,(j+1)%M)):
                A[r,2*jj]+=c[3+p]; A[r,2*jj+1]+=c[6+p]
    s=np.linalg.svd(A,compute_uv=False); return s[-1],s[-2],s[0]
print("行の厳密さの次数 q（多項式 ≤q に厳密）と、θ=1e-2・1e-4・1e-6 の σ_min・σ_2（最小ノルムの行）：")
for q in (5,4,3,2):
    r=[sigma_min(16,t,q) for t in (1e-2,1e-4,1e-6)]
    print("  q=%d：σ_min=%s／σ_2=%s／σ_max=%.2f"%(q," ".join("%.1e"%v[0] for v in r)," ".join("%.1e"%v[1] for v in r),r[0][2]))

def Zq(N,theta,q):
    h=1.0/N; k=N//4; xs=list(np.arange(N)*h); xs.insert(k+1,k*h+theta*h); xs=np.array(xs); M=len(xs)
    A=np.zeros((2*M,2*M)); B=np.zeros((2*M,M))
    for j in range(M):
        xm,x0,xp=xs[(j-1)%M],xs[j],xs[(j+1)%M]
        if j==0: xm-=1.0
        if j==M-1: xp+=1.0
        for which in (1,2):
            c=row_family_q(xm,x0,xp,which,h,q); r=2*j+(which-1)
            for p,jj in enumerate(((j-1)%M,j,(j+1)%M)):
                B[r,jj]+=c[p]; A[r,2*jj]+=c[3+p]; A[r,2*jj+1]+=c[6+p]
    return -np.linalg.solve(A,B),xs
print("q=4 の行（P4 に厳密）：‖Z(θ)‖ と、滑らかな場の z¹ の誤差（θ=1e-4・N=16・32・64）：")
f=lambda x:np.sin(2*np.pi*x)+0.5*np.cos(4*np.pi*x+0.3); df=lambda x:2*np.pi*np.cos(2*np.pi*x)-2*np.pi*np.sin(4*np.pi*x+0.3)
for q in (5,4):
    row=[]
    for N in (16,32,64):
        Z,xs=Zq(N,1e-4,q); z=np.dot(Z,f(xs)); h=1.0/N
        row.append("N=%d:‖Z‖=%.1e err=%.1e"%(N,np.abs(Z).max(),np.abs(z[0::2]-h*df(xs)).max()))
    errs=[float(s.split('err=')[1]) for s in row]
    print("  q=%d：%s｜誤差の次数（16→32→64）%.2f・%.2f"%(q," | ".join(row),np.log2(errs[0]/errs[1]),np.log2(errs[1]/errs[2])))

# 局所の次数の引き下げ：一様な点はライブラリの行（6 次）・挿入点とその両隣の 3 点だけ、P_q に厳密な行（最小ノルム）
def Zmix(N,theta,q):
    h=1.0/N; k=N//4; xs=list(np.arange(N)*h); xs.insert(k+1,k*h+theta*h); xs=np.array(xs); M=len(xs)
    A=np.zeros((2*M,2*M)); B=np.zeros((2*M,M))
    near={k,k+1,k+2}
    for j in range(M):
        jm,jp=(j-1)%M,(j+1)%M
        if j in near:
            xm,x0,xp=xs[jm],xs[j],xs[jp]
            if j==0: xm-=1.0
            if j==M-1: xp+=1.0
            for which in (1,2):
                c=row_family_q(xm,x0,xp,which,h,q); r=2*j+(which-1)
                for p,jj in enumerate((jm,j,jp)):
                    B[r,jj]+=c[p]; A[r,2*jj]+=c[3+p]; A[r,2*jj+1]+=c[6+p]
        else:   # ライブラリの行（z¹=h u′, z²=h² u″）：Σ 係数×(u,z¹,z²)=0 の形
            r1=2*j; r2=2*j+1
            A[r1,2*j]+=1; A[r1,2*jm]+=7/16; A[r1,2*jp]+=7/16; A[r1,2*jm+1]+=1/16; A[r1,2*jp+1]-=1/16; B[r1,jp]-=15/16; B[r1,jm]+=15/16
            A[r2,2*j+1]+=1; A[r2,2*jm+1]+=-1/8; A[r2,2*jp+1]+=-1/8; A[r2,2*jm]+=-9/8; A[r2,2*jp]-=-9/8; B[r2,jm]-=3; B[r2,jp]-=3; B[r2,j]+=6
    return -np.linalg.solve(A,B),xs,A
print("局所の引き下げ（挿入点とその両隣の 3 点だけ P_q）：θ=1e-4：σ_min(A)・‖Z‖・滑らかな場の z¹ の誤差の次数（N=16・32・64）")
for q in (5,4):
    row=[];errs=[]
    for N in (16,32,64):
        Z,xs,A=Zmix(N,1e-4,q); z=np.dot(Z,f(xs)); h=1.0/N; e=np.abs(z[0::2]-h*df(xs)).max(); errs.append(e)
        row.append("N=%d:σ_min=%.1e ‖Z‖=%.1e err=%.1e"%(N,np.linalg.svd(A,compute_uv=False)[-1],np.abs(Z).max(),e))
    print("  q=%d：%s｜誤差の次数 %.2f・%.2f"%(q," | ".join(row),np.log2(errs[0]/errs[1]),np.log2(errs[1]/errs[2])))
print("局所の引き下げ q=4：σ_min・‖Z‖ の θ 依存（N=32）：")
for th in (1e-1,1e-2,1e-4,1e-6,1-1e-6):
    Z,xs,A=Zmix(32,th,4); print("  θ=%g：σ_min=%.2e ‖Z‖=%.2e"%(th,np.linalg.svd(A,compute_uv=False)[-1],np.abs(Z).max()))
