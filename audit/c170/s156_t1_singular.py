# T1：A(θ) の特異値の次数・左右の特異ベクトル・多項式の再現の空間との関係（最小ノルムの行の族・N=16・θ→0 と θ→1）
import numpy as np, sys, io, contextlib
sys.path.insert(0,'.')
with contextlib.redirect_stdout(io.StringIO()):
    import s152_nonuniform_rows as S
def build(N,theta,kcell):
    h=1.0/N; xs=list(np.arange(N)*h); xs.insert(kcell+1,kcell*h+theta*h); xs=np.array(xs); M=len(xs)
    A=np.zeros((2*M,2*M)); B=np.zeros((2*M,M))
    for j in range(M):
        xm,x0,xp=xs[(j-1)%M],xs[j],xs[(j+1)%M]
        if j==0: xm-=1.0
        if j==M-1: xp+=1.0
        for which in (1,2):
            c0,null=S.row_family(xm,x0,xp,which,h); r=2*j+(which-1)
            for p,jj in enumerate(((j-1)%M,j,(j+1)%M)):
                B[r,jj]+=c0[p]; A[r,2*jj]+=c0[3+p]; A[r,2*jj+1]+=c0[6+p]
    return A,B,xs
N=16; k=N//4
print("最小の 4 つの特異値（N=16・最小ノルムの行）と θ の冪：")
for th in (1e-1,1e-2,1e-3,1e-4,1e-5):
    A,B,xs=build(N,th,k); s=np.linalg.svd(A,compute_uv=False)
    print("  θ=%g：σ=%s"%(th,"  ".join("%.2e"%v for v in s[-4:][::-1])))
# 冪の同定：σ_min の log-log の傾き
ths=np.array([1e-2,1e-3,1e-4,1e-5]); sm=np.array([np.linalg.svd(build(N,t,k)[0],compute_uv=False)[-1] for t in ths]); s2=np.array([np.linalg.svd(build(N,t,k)[0],compute_uv=False)[-2] for t in ths]); s3=np.array([np.linalg.svd(build(N,t,k)[0],compute_uv=False)[-3] for t in ths])
print("次数（log10 の傾き）：σ_min ∝ θ^%.2f・σ_2 ∝ θ^%.2f・σ_3 ∝ θ^%.2f"%tuple(np.polyfit(np.log10(ths),np.log10(v),1)[0] for v in (sm,s2,s3)))
# θ→1（挿入点が次の節点の直前）：σ_min と、1−θ
for eps in (1e-2,1e-4):
    A,B,xs=build(N,1-eps,k); s=np.linalg.svd(A,compute_uv=False); print("  θ=1−%g：σ_min=%.2e σ_2=%.2e"%(eps,s[-1],s[-2]))
# 左右の特異ベクトル
th=1e-4; A,B,xs=build(N,th,k); U_,s,Vt=np.linalg.svd(A); M=len(xs)
w=U_[:,-1]; v=Vt[-1]
idx=lambda vec:[(round(float(xs[i//2]),4),'z¹' if i%2==0 else 'z²',round(float(vec[i]),3)) for i in np.argsort(-np.abs(vec))[:6]]
print("左の特異ベクトル w（行の組み合わせ：行＝(点,r¹/r²)）の主な成分：",[(round(float(xs[i//2]),4),'r¹' if i%2==0 else 'r²',round(float(w[i]),3)) for i in np.argsort(-np.abs(w))[:6]])
print("右の特異ベクトル v（z の方向）の主な成分：",idx(v))
# 多項式の再現の空間との関係：u が次数 ≤5 の多項式（周期でないので局所）：wᵀBu と、一般の u のとき
rng=np.random.default_rng(0)
def polysamp(deg):
    c=rng.standard_normal(deg+1); return np.polyval(c,xs-xs[k])
wB_poly=[abs(np.dot(w,np.dot(B,polysamp(d))))/np.linalg.norm(np.dot(B.T,w)) for d in (0,1,2,3,4,5)]
wB_rand=[abs(np.dot(w,np.dot(B,rng.standard_normal(M))))/np.linalg.norm(np.dot(B.T,w))/np.sqrt(M) for _ in range(6)]
print("|wᵀB u|（ノルムで正規化）：多項式 deg0〜5：",["%.1e"%v for v in wB_poly]," ／ 一般の u：",["%.1e"%v for v in wB_rand])
# 厳密な z（多項式 u）が v の方向に持つ成分
zex=lambda d:np.concatenate([[ (1.0/N)*d*(x-xs[k])**(d-1) if d>=1 else 0.0, (1.0/N)**2*d*(d-1)*(x-xs[k])**(d-2) if d>=2 else 0.0] for x in xs])
print("厳密な z（u=(x−x_k)^d）の v 方向の成分 |vᵀz|/‖z‖：",["%.1e"%(abs(np.dot(v,zex(d)))/np.linalg.norm(zex(d))) for d in (1,2,3,4,5)])
