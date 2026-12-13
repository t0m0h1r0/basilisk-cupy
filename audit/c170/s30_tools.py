import numpy as np, math, sys
import s30_integral_force as S
R=0.2
ok={}
# K1：面積の和＝πR²（厳密な面積の式の確かめ）、ふつうの位置と、円が格子線に接する位置
for n in (16,32):
    for (cx,cy) in ((0.5,0.5),(0.5+0.37/n,0.5+0.11/n),(0.3+0.5/n,0.7123)):
        f=S.fractions(n,cx,cy,R); ok["K1 n%d %.3f"%(n,cx)]=abs(f.sum()/n**2-math.pi*R*R)<1e-13 and f.min()>=-1e-14 and f.max()<=1+1e-14
# K2：力の総和＝0（閉じた曲線）、x・y とも
for n in (16,32):
    Fu,Fv=S.integral_force(n,0.5+0.21/n,0.5+0.07/n,R); V=1.0/n**2
    ok["K2 n%d"%n]=abs(Fu.sum()*V)<1e-13 and abs(Fv.sum()*V)<1e-13
    # K2b：u の力の総和（x 成分）と v の力の総和（y 成分）の向きの確かめ：Σ x_c Fx は −γ L に近づく（ビリアル）
    h=1.0/n; xs=np.arange(n)*h; ys=(np.arange(n)+0.5)*h
    vir=(np.tile((xs-0.5-0.21/n)[:,None],(1,n))*Fu).sum()*V+(np.tile(((np.arange(n)*h)-0.5-0.07/n)[None,:],(n,1))*Fv).sum()*V
    ok["K2b n%d (Σ x·F=%.4f, −L=%.4f)"%(n,vir,-2*math.pi*R)]=abs(vir+2*math.pi*R)<0.05*2*math.pi*R
# K3：CSF + 厳密な曲率の a_⊥ が丸め（試作の記録どおり）
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr, surface as Sf
for ratio in (1.0,1e3):
    n=32; g=Grid3(n,True,True,rho=(1.0,1.0/ratio)); cx,cy=0.5+0.21/n,0.5+0.07/n
    f=S.fractions(n,cx,cy,R); Fu,Fv=Sf.tension_force(g,f,1.0,"exact",kappa=1.0/R)
    a=Gr.residual_acceleration(g,f,Fu,Fv); ok["K3 ratio %g (a_perp=%.2e)"%(ratio,a)]=a<1e-8
for k,v in ok.items(): print("TOOL",k,v)
print("TOOLS",all(ok.values()))
