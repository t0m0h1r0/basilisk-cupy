# B 7674610914：integral.h / Abu-Al-Saud らの Algorithm 1・2 の式のまま、接線・交点（ξ）・曲率を**厳密な円**から与えた版。
# Sxx（セル中心）：縦の隣への線分の、中心から半分の所までの交点（t∈(0,½]）で σ(|n_y|/Δ − sign(d_c) κ (½−t))。Syy は横の隣。
# Sxy（頂点）：頂点の高さの、左右のセル中心の間の横線分の交点ごとに −σ sign(n_x) n_y/Δ。Syx は縦線分で −σ sign(n_y) n_x/Δ。
import numpy as np, math
def exact_forces(n,cx,cy,R,sigma=1.0):
    h=1.0/n; xc=(np.arange(n)+0.5)*h
    Sxx=np.zeros((n,n)); Syy=np.zeros((n,n)); Sxy=np.zeros((n,n)); Syx=np.zeros((n,n)); kap=1.0/R
    def cross_vert(x0,y_a,y_b):      # 線分 x=x0, y∈[y_a,y_b]（y_a<y_b とは限らない）と円の交点：(y, n) のリスト
        d2=R*R-(x0-cx)**2
        if d2<0: return []
        out=[]
        for s in (1,-1):
            y=cy+s*math.sqrt(d2); lo,hi=min(y_a,y_b),max(y_a,y_b)
            if lo<=y<=hi: out.append((y,((x0-cx)/R,(y-cy)/R)))
        return out
    def cross_horiz(y0,x_a,x_b):
        d2=R*R-(y0-cy)**2
        if d2<0: return []
        out=[]
        for s in (1,-1):
            x=cx+s*math.sqrt(d2); lo,hi=min(x_a,x_b),max(x_a,x_b)
            if lo<=x<=hi: out.append((x,((x-cx)/R,(y0-cy)/R)))
        return out
    for i in range(n):
        for j in range(n):
            x0,y0=xc[i],xc[j]; dc=math.hypot(x0-cx,y0-cy)-R
            for k in (-1,1):
                # σxx：縦の隣（y±）への線分の最初の半分
                for (y,nv) in cross_vert(x0,y0,y0+k*h):
                    t=(y-y0)/(k*h)
                    if 0.0<t<=0.5: Sxx[i,j]+=sigma*(abs(nv[1])/h-np.sign(dc)*kap*(0.5-t))
                # σyy：横の隣（x±）への線分の最初の半分
                for (x,nv) in cross_horiz(y0,x0,x0+k*h):
                    t=(x-x0)/(k*h)
                    if 0.0<t<=0.5: Syy[i,j]+=sigma*(abs(nv[0])/h-np.sign(dc)*kap*(0.5-t))
            # 頂点（セル (i,j) の左下：x=i h, y=j h）：Sxy は左右のセル中心 x_{i-1}, x_i の間の横線分、Syx は下上のセル中心 y_{j-1}, y_j の間の縦線分
            xv,yv=i*h,j*h
            for (x,nv) in cross_horiz(yv,xc[i-1]-(1.0 if i==0 else 0.0),xc[i]):
                Sxy[i,j]+=-sigma*np.sign(nv[0])*nv[1]/h
            for (y,nv) in cross_vert(xv,xc[j-1]-(1.0 if j==0 else 0.0),xc[j]):
                Syx[i,j]+=-sigma*np.sign(nv[1])*nv[0]/h
    sh=lambda a,i,j: np.roll(np.roll(a,-i,0),-j,1)
    Fu=(Sxx-sh(Sxx,-1,0)+sh(Sxy,0,1)-Sxy)/h
    Fv=(Syy-sh(Syy,0,-1)+sh(Syx,1,0)-Syx)/h
    return Fu,Fv
