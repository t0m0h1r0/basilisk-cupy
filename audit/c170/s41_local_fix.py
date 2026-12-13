# 局所の保存を回復する局所の補正 P'=P−wδᵀ（w∝|δ|）を入れた MAG2：次数・運動量・Σ m u² への影響（拘束なし・2 点の平均）。参照＝Radau（s35）。
import numpy as np, math, sys
import s35_magnus as S35, s41_flux_form_core as FF
N=S35.N
rho=float(sys.argv[1]); ic=sys.argv[2]; a=0.0; Cs=[1/4,1/16,1/64]
psi=S35.init_u(ic); R0=S35.Ring(rho); m0a=R0.m0(a); g0=np.sqrt(m0a)*psi; n0=np.linalg.norm(g0)
gr=S35.reference(rho,g0,a)
for fix in (False,True):
    out=[]
    for C in Cs:
        u=psi.copy(); K=int(round(1/C)); dmax=0.0
        for k in range(K):
            P,ma,mb=FF.step_P(rho,a,C,k)
            d=P.sum(axis=0)-ma; dmax=max(dmax,np.abs(d).max()/np.abs(P).max())
            if fix and np.abs(d).sum()>0:
                w=np.abs(d)/np.abs(d).sum(); P=P-np.outer(w,d)
            u=np.matmul(P,u)/mb
        mend=R0.m0(a+1.0); g=np.sqrt(mend)*u
        mom=abs((mend*u).sum()-(m0a*psi).sum())/np.abs(m0a*psi).sum()
        out.append((np.linalg.norm(g-gr)/n0,mom,abs(np.linalg.norm(g)/n0-1),dmax))
    o=[math.log(out[i][0]/out[i+1][0])/math.log(Cs[i]/Cs[i+1]) for i in range(2)]
    print("rho %.0e %s 局所の補正 %s：誤差 %s 次数 %s | 運動量のずれ %s | Σmu² の変化 %s | 欠け δ/‖P‖ %s"%(rho,ic,"あり" if fix else "なし",["%.2e"%x[0] for x in out],["%.2f"%x for x in o],["%.1e"%x[1] for x in out],["%.1e"%x[2] for x in out],["%.1e"%x[3] for x in out]),flush=True)
