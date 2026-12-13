# B 7676579517 の (2)：CCD から導いた面の値を、R2 の最小の模型（1 次元の周期の環・N=32・帯の並進・拘束なし・流束の形）に入れた時の、生成子の積分 ‖∫A dt‖ の、密度比への依り方（表 1 つ）。
# 面の値：セルの値 u の、ライブラリの CCD（basilisk_cupy.discretization.ccd.ccd_matrices：周期・セルの線上の (f',f'')）と、5 次のエルミートの中点（重み (1/2, 5/32, 1/64)：ライブラリの reconstruction.HERMITE）。
#   û_{i+½} = ½(u_i+u_{i+1}) + (5/32) h (u'_i − u'_{i+1}) + (1/64) h² (u''_i + u''_{i+1})  → 面の値の行列 W（N×N、非局所：指数的な減衰）
# 流束の形 (M u)'=T u、T[i,:]=Fout[i−1] W[i−1,:] − Fout[i] W[i,:]、g=√m u の生成子 A=M^{-1/2} skew(T−½Ṁ) M^{-1/2}（歪対称の分け：s36 と同じ）。比べる：2 点の平均・4 点（9/16,−1/16）・CCD の面の値。
import sys, numpy as np, math
sys.path.insert(0,sys.argv[1] if len(sys.argv)>1 else ".")
from basilisk_cupy.discretization.ccd import ccd_matrices
import s14_own_band_model as MM
import s35_magnus as S35
N=MM.N; h=1.0/N; GX,GW=np.polynomial.legendre.leggauss(8)
D1,D2,*_=ccd_matrices(N,h,"periodic","periodic")
W_CCD=np.zeros((N,N))
for i in range(N):
    j=(i+1)%N
    W_CCD[i,:]+=D1[i]*(5/32)*h; W_CCD[i,:]-=D1[j]*(5/32)*h; W_CCD[i,:]+=D2[i]*(1/64)*h*h; W_CCD[i,:]+=D2[j]*(1/64)*h*h
    W_CCD[i,i]+=0.5; W_CCD[i,j]+=0.5
W_2=np.zeros((N,N)); W_4=np.zeros((N,N))
for i in range(N):
    W_2[i,i]=0.5; W_2[i,(i+1)%N]=0.5
    for off,w in ((-1,-1/16),(0,9/16),(1,9/16),(2,-1/16)): W_4[i,(i+off)%N]+=w
def gen(R,t,j,W):
    ma,dm,Fo=R.rates(j); m=ma+dm*(t-j); Fi=np.roll(Fo,1); mdot=Fi-Fo
    T=np.zeros((N,N))
    for i in range(N): T[i,:]=Fi[i]*W[(i-1)%N,:]-Fo[i]*W[i,:]
    Kf=T-0.5*np.diag(mdot); K=0.5*(Kf-Kf.T); s=1/np.sqrt(m)
    return (s[:,None]*K)*s[None,:], np.abs(0.5*(Kf+Kf.T)).max()
def integral(R,j,W,eps0=1e-9):
    P=S35.panels(j,float(j),float(j+1),eps0); Om=np.zeros((N,N)); asym=0.0
    for a,b in zip(P[:-1],P[1:]):
        hh=b-a; ts=a+0.5*hh*(GX+1); ws=0.5*hh*GW
        for t,w in zip(ts,ws):
            A,sy=gen(R,t,j,W); Om+=w*A; asym=max(asym,sy)
    return Om,asym
if __name__=="__main__":
    # 道具の行：W の行の和＝1（定数を再現）、CCD の面の値の精度（滑らかな関数 sin(2πx) で 6 次に近い誤差）
    print("TOOL W_CCD の行の和の最大の外れ %.1e"%np.abs(W_CCD.sum(axis=1)-1).max())
    x=(np.arange(N)+0.5)*h; u=np.sin(2*math.pi*x); xf=(np.arange(N)+1.0)*h
    for n2 in (16,32,64):
        hh=1.0/n2; D1_,D2_,*_=ccd_matrices(n2,hh,"periodic","periodic"); xx=(np.arange(n2)+0.5)*hh; uu=np.sin(2*math.pi*xx)
        Wm=np.zeros((n2,n2))
        for i in range(n2):
            jj=(i+1)%n2; Wm[i,:]+=D1_[i]*(5/32)*hh-D1_[jj]*(5/32)*hh+D2_[i]*(1/64)*hh*hh+D2_[jj]*(1/64)*hh*hh; Wm[i,i]+=0.5; Wm[i,jj]+=0.5
        err=np.abs(np.matmul(Wm,uu)-np.sin(2*math.pi*(np.arange(n2)+1.0)*hh)).max()
        print("TOOL CCD の面の値の誤差（sin 2πx、N=%d）%.2e"%(n2,err))
    print("密度比 | 2 点：‖∫A‖max・2 ノルム | 4 点：‖∫A‖max・2 ノルム | CCD の面の値：‖∫A‖max・2 ノルム | CCD の非歪対称部の最大")
    for rho in (1e2,1e3,1e4,1e5,1e6):
        R=S35.Ring(rho); out=[]
        for W in (W_2,W_4,W_CCD):
            Om,asym=integral(R,0,W); out.append((np.abs(Om).max(),np.linalg.norm(Om,2),asym))
        print("%.0e | %.3f・%.3f | %.3f・%.3f | %.3f・%.3f | %.2e"%(rho,out[0][0],out[0][1],out[1][0],out[1][1],out[2][0],out[2][1],out[2][2]),flush=True)
