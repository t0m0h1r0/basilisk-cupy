# Basilisk の integral.h（http://basilisk.fr/src/integral.h：取得したコードの逐語の部分）の、静止の円（厳密な距離関数 d=r−R）での再実装。
# C が integral.h のコードの読みから組んだ（Basilisk は流していない）。力：av.x = (Sxx[]−Sxx[−1] + Sxy[0,1]−Sxy[])/Δ、av.y = (Syy[]−Syy[0,−1] + Syx[1]−Syx[])/Δ（単位体積あたり）。
# 'corr'：'curv'＝式のとおり（ki=distance_curvature）、'exact'＝ki を 1/R に、'none'＝曲率の補正項（−sign(d) ki (½−xi)）を落とす。
import numpy as np, math
def dist(n,cx,cy,R):
    h=1.0/n; x=(np.arange(n)+0.5)*h
    X,Y=np.meshgrid(x,x,indexing="ij"); return np.hypot(X-cx,Y-cy)-R
def sh(a,i,j): return np.roll(np.roll(a,-i,0),-j,1)        # a[i0+i, j0+j]
def dist_curv(d,h):
    dx=(sh(d,1,0)-sh(d,-1,0))/2; dy=(sh(d,0,1)-sh(d,0,-1))/2
    dxx=sh(d,1,0)-2*d+sh(d,-1,0); dyy=sh(d,0,1)-2*d+sh(d,0,-1)
    dxy=(sh(d,1,1)-sh(d,-1,1)-sh(d,1,-1)+sh(d,-1,-1))/4
    dn=np.sqrt(dx*dx+dy*dy)+1e-30
    return (dx*dx*dyy-2*dx*dy*dxy+dy*dy*dxx)/dn**3/h
def forces(n,cx,cy,R,corr="curv",sigma=1.0):
    h=1.0/n; d=dist(n,cx,cy,R); ki_c=dist_curv(d,h)
    ki=ki_c if corr=="curv" else np.full_like(d,1.0/R)
    Sxx=np.zeros_like(d); Syy=np.zeros_like(d)
    # foreach_dimension の 2 回：1 回目（x の隣）→ S.y.y、2 回目（y の隣）→ S.x.x
    for i in (-1,1):
        dn_=sh(d,i,0); m=d*(d+dn_)<0
        xi=np.where(m,d/(d-dn_+1e-300),0.0)
        nx=((sh(d,1,0)-sh(d,-1,0))/2+xi*i*(sh(d,-1,0)-2*d+sh(d,1,0)))/h
        term=sigma*(np.abs(nx)/h-(np.sign(d)*ki*(0.5-xi) if corr!="none" else 0.0))
        Syy+=np.where(m,term,0.0)
        dn_=sh(d,0,i); m=d*(d+dn_)<0
        xi=np.where(m,d/(d-dn_+1e-300),0.0)
        ny=((sh(d,0,1)-sh(d,0,-1))/2+xi*i*(sh(d,0,-1)-2*d+sh(d,0,1)))/h
        term=sigma*(np.abs(ny)/h-(np.sign(d)*ki*(0.5-xi) if corr!="none" else 0.0))
        Sxx+=np.where(m,term,0.0)
    # 頂点（セル (i,j) の左下）：S.x.y と S.y.x
    d00=d; d0m=sh(d,0,-1); dm0=sh(d,-1,0); dmm=sh(d,-1,-1)
    c1=(d00+d0m)*(dm0+dmm)>0
    xi=np.where(c1,0.0,(dm0+dmm)/(dm0+dmm-d00-d0m+1e-300))
    ny=(xi*(d00-dm0+dmm-d0m)+dm0-dmm)/h
    Sxy=np.where(c1,0.0,-sigma*np.sign(d00+d0m)*ny/h)
    c2=(d00+dm0)*(d0m+dmm)>0
    xi2=np.where(c2,0.0,(d0m+dmm)/(d0m+dmm-d00-dm0+1e-300))
    nx2=(xi2*(d00-d0m+dmm-dm0)+d0m-dmm)/h
    Syx=np.where(c2,0.0,-sigma*np.sign(d00+dm0)*nx2/h)
    Fu=(Sxx-sh(Sxx,-1,0)+sh(Sxy,0,1)-Sxy)/h          # av.x[]：面 i（セル i の左の面）
    Fv=(Syy-sh(Syy,0,-1)+sh(Syx,1,0)-Syx)/h
    return Fu,Fv
