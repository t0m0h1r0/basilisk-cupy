import numpy as np, math, s30_integral_force as S30, s33_exact_geometry as E33, s38_volfrac_geometry as G38
R=0.2; ok=True
for n in (32,64):
    h=1.0/n; cx,cy=0.5+0.21*h+1e-9,0.5+0.07*h+1e-9
    f=S30.fractions(n,cx,cy,R)
    G=G38.Geometry(f,'circle')
    # T1：当てはめた円が真の円と一致（界面セルの全て）
    err=0.0
    for (i,j),m in G.model.items():
        _,orient,b,(lx,ly,lR)=m; xc,yc=(i+0.5)*h,(j+0.5)*h
        gx,gy=(xc+lx*h,yc+ly*h) if orient=='col' else (xc+ly*h,yc+lx*h)
        err=max(err,abs(gx-cx),abs(gy-cy),abs(lR*h-R))
    print("TOOL n%d 界面セル %d、当てはめ失敗 %d、円の中心・半径の誤差の最大 %.2e"%(n,len(G.model),len(G.fail),err))
    Fu,Fv=G38.forces(G); Fu0,Fv0=E33.exact_forces(n,cx,cy,R); V=h*h
    print("TOOL n%d 力の総和 (%.1e,%.1e)  厳密な幾何（s33）との差の最大 %.2e（F の尺度 %.0f）"%(n,Fu.sum()*V,Fv.sum()*V,max(abs(Fu-Fu0).max(),abs(Fv-Fv0).max()),abs(Fu0).max()))
