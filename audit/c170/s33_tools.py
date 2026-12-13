import numpy as np, math, s31_integral_h as H, s33_exact_geometry as E
R=0.2; n=32; h=1/n; cx,cy=0.5+0.21*h+1e-9,0.5+0.07*h+1e-9
Fu,Fv=E.exact_forces(n,cx,cy,R); V=h*h
xs=np.arange(n)*h
vir=((xs[:,None]-cx)*Fu).sum()*V+((xs[None,:]-cy)*Fv).sum()*V
Fu2,Fv2=H.forces(n,cx,cy,R,"exact")
print("TOOL 力の総和 (%.1e,%.1e)"%(Fu.sum()*V,Fv.sum()*V),abs(Fu.sum()*V)<1e-13 and abs(Fv.sum()*V)<1e-13)
print("TOOL ビリアル Σx·F=%.4f（−L=%.4f）"%(vir,-2*math.pi*R),abs(vir+2*math.pi*R)<0.05*2*math.pi*R)
print("TOOL 近い幾何版との差の最大 |F_exact−F_approx|=%.3e（F の尺度 %.1f）"%(max(abs(Fu-Fu2).max(),abs(Fv-Fv2).max()),abs(Fu).max()))
print("TOOL x↔y 対称 max|Fu−Fv.T|=%.1e"%abs(Fu-Fv.T).max())
