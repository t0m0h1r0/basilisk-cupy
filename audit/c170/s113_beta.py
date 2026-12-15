"""H-13 段 A（B 7729681149）：D の主張 (1)〜(4) の自前の確かめ。(N1)・(N2′) の「切られた部分の値の取り方」β を、N1 と N2′ で別々に平均／中心にして、(a) の解の上での値（N1+N2′）と、階数の語を測る。自前の組み立て（s109）。"""
import numpy as np, sympy as sp, sys
import s109_palpha_rank as Q
R=sp.Rational
H=Q.HVAL
def functionals(rl,rr,th,n1avg,n2avg,nsol=5):
    Q.NIAVG=n1avg; Q.PIAVG=n2avg
    n,A,b=Q.build(rl,rr,th,'P11',1,True,True,True,0)
    An=np.array(A.tolist(),dtype=float); bn=np.array(b.tolist(),dtype=float).ravel()
    A0,b0=An[:-4],bn[:-4]; a4,b4=An[-4:],bn[-4:]       # 行：N1(l)・N1(r)・N2′(l)・N2′(r)
    x0=np.linalg.lstsq(A0,b0,rcond=None)[0]; U,S,Vt=np.linalg.svd(A0); rk=int((S>1e-9).sum()); N0=Vt[rk:].T
    rng=np.random.default_rng(0); vals=[]
    for t in range(nsol):
        x=x0+np.dot(N0,rng.normal(0,1.0,N0.shape[1])); vals.append(np.dot(a4,x)-b4)
    vals=np.array(vals); return vals     # (nsol, 4)
if __name__=='__main__':
    th=R(1,4); rl,rr=1,10
    thl,thr=th,1-th; ED=[float(thl**2*(thl/3-H[thl])),float(thr**2*(thr/3-H[thr]))]
    print("D の E（左の相の側・右の相の側）= %.6f・%.6f"%tuple(ED))
    for n1a in (True,False):
        for n2a in (True,False):
            v=functionals(rl,rr,th,n1a,n2a)
            s=0.5*v[:,0]+v[:,2]; t=0.5*v[:,1]+v[:,3]   # N1 は v=s²（g=s²/2 の 2 倍）なので ½ を掛けて、同じ g=s²/2 の N1+N2′ にする
            print("N1=%s・N2′=%s：N1+N2′（左・右）= %.6f・%.6f｜解ごとのばらつき %.1e・%.1e｜N1[v=s²] 単独（左）%.4f±%.1e・N2′ 単独（左）%.4f±%.1e"%("平均" if n1a else "中心","平均" if n2a else "中心",s.mean(),t.mean(),s.std(),t.std(),v[:,0].mean(),v[:,0].std(),v[:,2].mean(),v[:,2].std()),flush=True)
    # 階数の語：(N1,N2′) の取り方 4 通り（X=0・X つき）
    for n1a in (True,False):
        for n2a in (True,False):
            Q.NIAVG=n1a; Q.PIAVG=n2a; out=[]
            for mode in ('P11','P12'):
                nn,ne,ra,rab=Q.verdict(1,1,R(1,2),mode,1,True,True,True,0); out.append("%s：%s(%d/%d)"%(mode,"在る" if ra==rab else "無い",ra,rab))
            print("階数（ρ=(1,1)・θ_ℓ=½）N1=%s・N2′=%s｜"%("平均" if n1a else "中心","平均" if n2a else "中心")+"｜".join(out),flush=True)
