# D の順 179 の命題（面の値の台が界面をまたぐと、生成子に 1/√ε の成分が残る）の最小の数：1 セル進む間の ∫A dt の大きさを、2 点の平均と幅の広い対称の面の値（4 点：9/16・−1/16）で、密度比を上げて比べる。
# 流束の形 (M u)'=T u（T[i,k]=Fin_i·w(面 i−½)[k]−Fout_i·w(面 i+½)[k]）、g=√m u の生成子 A=M^{-1/2}·skew(T−½Ṁ)·M^{-1/2}（歪対称の分け：C の読み。2 点の平均は T−½Ṁ が元から歪対称）。
import numpy as np, math
import s14_own_band_model as MM
import s35_magnus as S35
N=MM.N; GX,GW=np.polynomial.legendre.leggauss(8)
def gen(R,t,j,wts):
    ma,dm,Fo=R.rates(j); m=ma+dm*(t-j); Fi=np.roll(Fo,1); md=-(Fi-Fo)*(-1)   # ṁ_i = Fi - Fo
    mdot=Fi-Fo
    T=np.zeros((N,N)); idx=np.arange(N)
    for off,w in wts.items():          # 面 i+½ の値 û = Σ_off w[off] u_{i+off}（off=-1,0,1,2 for 4 点）
        # 出る面 i+½：T[i,i+off] -= Fo[i] w ；入る面 i-½：û_{i-½}=Σ w[off] u_{i-1+off}：T[i,i-1+off] += Fi[i] w
        T[idx,(idx+off)%N]-=Fo*w
        T[idx,(idx-1+off)%N]+=Fi*w
    Kfull=T-0.5*np.diag(mdot)
    K=0.5*(Kfull-Kfull.T)
    s=1/np.sqrt(m)
    return (s[:,None]*K)*s[None,:], 0.5*np.abs(Kfull+Kfull.T).max()
def integral(R,j,wts,eps0=1e-9):
    P=S35.panels(j,float(j),float(j+1),eps0); Om=np.zeros((N,N)); asym=0.0
    for a,b in zip(P[:-1],P[1:]):
        h=b-a; ts=a+0.5*h*(GX+1); ws=0.5*h*GW
        for t,w in zip(ts,ws):
            A,sy=gen(R,t,j,wts); Om+=w*A; asym=max(asym,sy)
    return Om,asym
W2={0:0.5,1:0.5}; W4={-1:-1/16,0:9/16,1:9/16,2:-1/16}
print("密度比 | 2 点：‖∫A‖max・‖∫A‖2 | 4 点（9/16,−1/16）：‖∫A‖max・‖∫A‖2 | 4 点の歪対称でない分の最大")
for rho in (1e2,1e3,1e4,1e5,1e6):
    R=S35.Ring(rho); out=[]
    for W in (W2,W4):
        Om,asym=integral(R,0,W)
        out.append((np.abs(Om).max(),np.linalg.norm(Om,2),asym))
    print("%.0e | %.3f・%.3f | %.3f・%.3f | %.2e"%(rho,out[0][0],out[0][1],out[1][0],out[1][1],out[1][2]))
