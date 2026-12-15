"""P-β（#640 B 7727102815・D の問いの固定 2e40c35）：自前の解き方。方式の名：CCD（内部の 2 行はライブラリ）・周期・一様・単相・定速の輸送 u̇=−z¹。
D の「拘束の行に乗数を掛けて足す」形（局所の多項式の恒等式）ではなく、**周期の全体の状態を乱数で多数 取り、各状態・各節点で、ė_{i+½} + G_{i+1} − G_i = 0 を、未知の係数（密度 21・流束 325）の 1 次の連立として積み上げ、数値の階数（SVD：特異値の隙間）で核を出す**（K-β0 の「局所 ⇔ 全体の状態」を使う）。
設定は D の固定した問いのとおり：密度＝節点 i・i+1 の (u,z¹,z²) の 2 次形式（6 変数）、流束＝節点 i−2…i+2 の Y=(u,z¹,z²,w¹,w²)（w は場 z¹ の CCD のジェット：ż=−w）の 2 次形式（25 変数）。h=a=1。"""
import numpy as np, itertools, sys
rng=np.random.default_rng(1)
def ccd(N):
    A=np.zeros((2*N,2*N)); B=np.zeros((2*N,N))
    for i in range(N):
        ip,im=(i+1)%N,(i-1)%N
        A[i,i]+=1; A[i,im]+=7/16; A[i,ip]+=7/16; A[i,N+ip]+=-1/16; A[i,N+im]+=1/16; B[i,ip]+=15/16; B[i,im]+=-15/16
        A[N+i,N+i]+=1; A[N+i,N+im]+=-1/8; A[N+i,N+ip]+=-1/8; A[N+i,ip]+=9/8; A[N+i,im]+=-9/8; B[N+i,ip]+=3; B[N+i,i]+=-6; B[N+i,im]+=3
    return np.linalg.solve(A,B)          # (z¹;z²) = T u
def state(N,T,u):
    z=np.dot(T,u); z1,z2=z[:N],z[N:]; wz=np.dot(T,z1); w1,w2=wz[:N],wz[N:]
    return u,z1,z2,w1,w2
def Yvec(st,i,N): return np.array([st[0][i%N],st[1][i%N],st[2][i%N],st[3][i%N],st[4][i%N]])
# 密度の基底：節点 i・i+1 の (u,z¹,z²)：6 変数の対称 2 次形式の係数 (a≤b)
pairs6=[(a,b) for a in range(6) for b in range(a,6)]
def e_vec(st,i,N):   # 密度の 21 個の単項式の値と、その時間微分（u̇=−z¹・ż¹=−w¹・ż²=−w²）
    y0,y1=Yvec(st,i,N),Yvec(st,i+1,N); v=np.concatenate([y0[:3],y1[:3]]); dv=-np.concatenate([[y0[1],y0[3],y0[4]],[y1[1],y1[3],y1[4]]])
    # d/dt(v_a v_b) = dv_a v_b + v_a dv_b
    return np.array([dv[a]*v[b]+v[a]*dv[b] for a,b in pairs6])
pairs25=[(a,b) for a in range(25) for b in range(a,25)]
def g_vec(st,i,N):   # 流束 G_i：節点 i−2…i+2 の Y（25 変数）の単項式の値
    y=np.concatenate([Yvec(st,i+k,N) for k in range(-2,3)]); return np.array([y[a]*y[b] for a,b in pairs25])
def build(N,S):
    T=ccd(N); rows=[]
    for s in range(S):
        u=rng.normal(size=N); st=state(N,T,u)
        for i in range(N):
            rows.append(np.concatenate([e_vec(st,i,N),g_vec(st,i+1,N)-g_vec(st,i,N)]))
    return np.array(rows),T
if __name__=='__main__':
    N=16; S=int(sys.argv[1]) if len(sys.argv)>1 else 30
    M,T=build(N,S); print("連立：行 %d・列 %d（密度 21 + 流束 325）"%M.shape,flush=True)
    sv=np.linalg.svd(M,compute_uv=False); print("特異値の最小の側：",np.array2string(sv[-20:],precision=2))
    np.save('/tmp/pbeta_sv.npy',sv)

def analyse(S=40,N=16):
    M,T=build(N,S)
    U,sv,Vt=np.linalg.svd(M,full_matrices=True)
    tol=1e-9*sv[0]; r=int((sv>tol).sum()); print("特異値：最大 %.2e・階数（>1e-9×最大）%d・次の特異値 %.2e／階数の最後 %.2e → 核の次元 %d"%(sv[0],r,sv[r] if r<len(sv) else 0,sv[r-1],M.shape[1]-r))
    null=Vt[r:].T                      # 列 = 核の基底（346 次元）
    E=null[:21]                        # 密度の座標への射影
    s2=np.linalg.svd(E,compute_uv=False); de=int((s2>1e-8).sum()); print("密度の空間 𝒮_e の次元 =",de,"（射影の特異値：",np.array2string(s2[:de+2],precision=2),"）")
    # 密度の基底（列の張る空間）
    Ue=np.linalg.svd(E,full_matrices=False)[0][:,:de]    # 21 × de
    return Ue,T,N
def sum_symbol(Ue,N=32,nth=17):
    """各密度の総和 Σ_i e_{i+½} の記号 m(θ)（対称な巡回の行列 M_e の固有値）を、密度の基底ごとに"""
    T=ccd(N); out=[]
    for c in Ue.T:
        # 総和の 2 次形式 uᵀM u を、単位ベクトルの対で作る（e は単項式の係数 c：Σ_i Σ_ab c_ab v_a v_b。時間微分でなく e 自身）
        def E(u):
            st=state(N,T,u); tot=0.0
            for i in range(N):
                y0,y1=Yvec(st,i,N),Yvec(st,i+1,N); v=np.concatenate([y0[:3],y1[:3]])
                tot+=sum(c[k]*v[a]*v[b] for k,(a,b) in enumerate(pairs6))
            return tot
        M=np.zeros((N,N))
        for j in range(N):
            ej=np.zeros(N); ej[j]=1; M[j,j]=E(ej)
        for j in range(N):
            for k in range(j+1,N):
                ejk=np.zeros(N); ejk[j]=1; ejk[k]=1; M[j,k]=M[k,j]=(E(ejk)-M[j,j]-M[k,k])/2
        out.append(M)
    return out
if __name__=='__main__' and len(sys.argv)>2 and sys.argv[2]=='full':
    Ue,T,N=analyse(40,16)
    Ms=sum_symbol(Ue,16)
    th=2*np.pi*np.arange(16)/16
    sym=np.array([[sum(M[0,k]*np.cos(t*k) for k in range(16)) for t in th] for M in Ms])   # 密度ごとの m(θ_k)
    s3=np.linalg.svd(sym,compute_uv=False); print("総和の記号 m(θ) の張る空間の次元（N=16 の 16 点）：",int((s3>1e-8).sum()),"｜特異値",np.array2string(s3[:9],precision=2))
