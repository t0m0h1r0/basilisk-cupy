"""P-α：(a)＋(N1)＋(N2′) の階数（X=0・X つき）：N2′ の「加速度の場 π の切られた部分の値」の取り方（平均／中心の値）の 2 通りを、全配置で。"""
import sys
import s109_palpha_rank as Q, sympy as sp
R=sp.Rational
Q.PIAVG=(sys.argv[1]=='avg')
cfg=[('I',R(1,4)),('I',R(3,4)),('J',R(1,2)),('J',R(1,4))]
for typ,th in cfg:
    for rho_B in (1,10,1000):
        rl,rr=((1,rho_B) if typ=='I' else (rho_B,1)); out=[]
        for mode in ('P11','P12'):
            n,ne,ra,rab=Q.verdict(rl,rr,th,mode,1,True,True,True,0); out.append("%s+N1+N2′：%s(%d/%d)"%(mode,"在る" if ra==rab else "無い",ra,rab))
        print("[%s] 界面%s θ_ℓ=%s ρ_ℓ=%s ρ_r=%s｜"%(sys.argv[1],typ,th,rl,rr)+"｜".join(out),flush=True)
