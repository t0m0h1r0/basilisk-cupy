import numpy as np, math, s31_integral_h as H, s30_integral_force as S
R=0.2
for corr in ("curv","exact","none"):
    for n in (32,64):
        h=1.0/n; cx,cy=0.5+0.21*h+1e-9,0.5+0.07*h+1e-9
        Fu,Fv=H.forces(n,cx,cy,R,corr); V=h*h
        xs=np.arange(n)*h; ys=np.arange(n)*h
        vir=((xs[:,None]-cx)*Fu).sum()*V+((ys[None,:]-cy)*Fv).sum()*V
        print("corr %-5s n%d 力の総和 (%.1e,%.1e) ビリアル Σ x·F = %.4f（−L=%.4f）"%(corr,n,Fu.sum()*V,Fv.sum()*V,vir,-2*math.pi*R))
