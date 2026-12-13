# C の拘束なし模型（s35）で、事象で始まる 1 区間 [0,C] の、窓の塊と残りの分け L₂GL₁ の誤差（分けない exp(Ω₁) との差）の C への冪：分ける時刻 ts＝時間の中点／窓の生成子の重みの半分点
import numpy as np, math, sys
import scipy.linalg as sla
import s35_magnus as S35
N=S35.N
rho=float(sys.argv[1]); R=S35.Ring(rho)
ma,dm,_=R.rates(0); chg=np.abs(dm)>1e-12*np.abs(ma).max()
def mask_for(w):
    idx=set()
    for i in np.where(chg)[0]:
        for d in range(-w,w+1): idx.add((i+d)%N)
    m=np.zeros((N,N))
    for i in idx:
        for j in idx: m[i,j]=1.0
    return m
def weight(t,mask): return np.linalg.norm(mask*R.A(t,0))
def ts_half(C,mask):
    ts=np.linspace(0,C,4001)[1:]; wv=np.array([weight(t,mask) for t in ts]); cum=np.cumsum(wv); 
    return ts[np.searchsorted(cum,0.5*cum[-1])]
print("rho %.0e 事象で始まる区間 [0,C]：L₂GL₁ と exp(Ω₁) の差（2 ノルム）"%rho)
for w in (0,1,2):
    mk=mask_for(w)
    for mode in ("中点","重みの半分"):
        e=[]; Cs=[1/8,1/16,1/32,1/64]
        for C in Cs:
            ts=C/2 if mode=="中点" else ts_half(C,mk)
            Om_all=S35.omega(R,0,0.0,C,1); Om1=S35.omega(R,0,0.0,ts,1); Om2=S35.omega(R,0,ts,C,1)
            P=np.matmul(sla.expm(mk*Om2),np.matmul(sla.expm((1-mk)*Om_all),sla.expm(mk*Om1)))
            e.append(np.linalg.norm(P-sla.expm(Om_all),2))
        sl=[math.log(e[i]/e[i+1])/math.log(2) for i in range(3)]
        print("  窓の幅 ±%d・分ける時刻＝%s：差 %s、C への冪 %s"%(w,mode,["%.2e"%x for x in e],["%.2f"%x for x in sl]))
print("BCH の 1 次の交換子 ½‖[Ω_L2−Ω_L1, Ω_G]‖（中点で分ける）と、実測の差の比較：")
for w in (1,2):
    mk=mask_for(w); pr=[]; ac=[]; Cs=[1/8,1/16,1/32,1/64]
    for C in Cs:
        Om_all=S35.omega(R,0,0.0,C,1); Om1=S35.omega(R,0,0.0,C/2,1); Om2=S35.omega(R,0,C/2,C,1)
        X1=mk*Om1; X3=mk*Om2; Y=(1-mk)*Om_all
        pr.append(0.5*np.linalg.norm(np.matmul(X3-X1,Y)-np.matmul(Y,X3-X1),2))
        P=np.matmul(sla.expm(X3),np.matmul(sla.expm(Y),sla.expm(X1))); ac.append(np.linalg.norm(P-sla.expm(Om_all),2))
    sp=[math.log(pr[i]/pr[i+1])/math.log(2) for i in range(3)]
    print("  窓 ±%d：予測 %s（C への冪 %s）／実測 %s"%(w,["%.2e"%x for x in pr],["%.2f"%x for x in sp],["%.2e"%x for x in ac]))
