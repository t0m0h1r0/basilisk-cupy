# B 7674893520：厳密な体積率だけから作った幾何で、積分型（補正つき）の a_⊥ を 1 本ずつ。
# (あ) 在る側 mode='circle'：体積率→列（または行）の高さ→3 列の高さを厳密に再現する円弧（D の 180.2 節の定義から C が実装）→交点・接線・曲率
# (い) 無い側 mode='hf'（接線＝高さの差分を正規化）／'hflin'（接線＝(1,h′)：高さの 1 次式のまま）：位置＝列の高さ、曲率＝高さの 2 階差分
# 応力の組み方は原著の Algorithm 1・2（s33 と同じ式）。厳密な円の体積率（s30）が入力。
import numpy as np, math
TWO_PI=2*math.pi
def F(u,R): return 0.5*(u*np.sqrt(R*R-u*u)+R*R*np.arcsin(u/R))
def colmodel(cx,cy,R,b,k):
    a,c=k-0.5-cx,k+0.5-cx
    if abs(a)>=R or abs(c)>=R: return np.nan
    return cy+b*(F(c,R)-F(a,R))
def fit_circle(Y,b,x0):
    x=np.array(x0,float)
    for it in range(80):
        r=np.array([colmodel(x[0],x[1],x[2],b,k)-Y[k+1] for k in (-1,0,1)])
        if not np.all(np.isfinite(r)): return None
        if np.max(np.abs(r))<1e-13: return x
        J=np.zeros((3,3))
        for q in range(3):
            xx=x.copy(); d=1e-7*max(1.0,abs(x[q])); xx[q]+=d
            rq=np.array([colmodel(xx[0],xx[1],xx[2],b,k)-Y[k+1] for k in (-1,0,1)]); J[:,q]=(rq-r)/d
        try: dx=np.linalg.solve(J,-r)
        except np.linalg.LinAlgError: return None
        x=x+np.clip(dx,-1.0,1.0); x[2]=max(x[2],1.0)
    return None
def heights(f,i,j,orient,W=3):
    n=f.shape[0]; Ys=[]; bb=None
    for k in (-1,0,1):
        cells=[f[(i+k)%n,(j+d)%n] for d in range(-W,W+1)] if orient=='col' else [f[(i+d)%n,(j+k)%n] for d in range(-W,W+1)]
        lo,hi=cells[0],cells[-1]
        if lo>0.5 and hi<0.5: b=+1
        elif lo<0.5 and hi>0.5: b=-1
        else: return None
        if bb is None: bb=b
        elif bb!=b: return None
        tot=sum(cells); Ys.append((-W-0.5+tot) if b==+1 else (W+0.5-tot))
    return bb,Ys
class Geometry:
    def __init__(s,f,mode):
        s.f=f; s.n=f.shape[0]; s.mode=mode; s.model={}; s.fail=[]
        n=s.n
        for i in range(n):
            for j in range(n):
                if 1e-12<f[i,j]<1-1e-12:
                    m=s._build(i,j)
                    if m is None: s.fail.append((i,j))
                    else: s.model[(i,j)]=m
    def _build(s,i,j):
        hc=heights(s.f,i,j,'col'); hr=heights(s.f,i,j,'row')
        sc=abs(hc[1][2]-hc[1][0])/2 if hc else 9.0; sr=abs(hr[1][2]-hr[1][0])/2 if hr else 9.0
        orient='col' if sc<=sr else 'row'; hh=hc if orient=='col' else hr
        if hh is None: return None
        b,Y=hh; d1=(Y[2]-Y[0])/2; d2=Y[2]-2*Y[1]+Y[0]
        if s.mode in ('hf','hflin'): return ('hf',orient,b,Y[1],d1,-b*d2/(1+d1*d1)**1.5)
        kap=abs(d2)/(1+d1*d1)**1.5; R=max(1.0/kap if kap>1e-9 else 50.0,2.0); nrm=math.sqrt(1+d1*d1)
        sol=fit_circle(Y,b,[b*d1*R/nrm,Y[1]-b*R/nrm,R])
        return None if sol is None else ('circle',orient,b,tuple(sol))
    # ---- 交点：セル (i,j) の模型で、全体の座標の線分（axis='x'：横線 y=y0・x∈[a,c]、'y'：縦線 x=x0・y∈[a,c]、単位＝セル幅、セル中心が原点）との交点
    def cross(s,key,axis,const,a,c):
        m=s.model.get(key)
        if m is None: return []
        kind,orient=m[0],m[1]
        # 局所座標（列：そのまま、行：x↔y 入れ替え）
        if orient=='row': axis_l='y' if axis=='x' else 'x'
        else: axis_l=axis
        out=[]
        if kind=='circle':
            cx,cy,R=m[3]
            if axis_l=='x':          # 局所の横線 y=const
                d2=R*R-(const-cy)**2
                if d2>=0:
                    for sg in (1,-1):
                        x=cx+sg*math.sqrt(d2)
                        if min(a,c)<=x<=max(a,c): out.append((x,(x-cx)/R,(const-cy)/R))
            else:                    # 局所の縦線 x=const
                d2=R*R-(const-cx)**2
                if d2>=0:
                    for sg in (1,-1):
                        y=cy+sg*math.sqrt(d2)
                        if min(a,c)<=y<=max(a,c): out.append((y,(const-cx)/R,(y-cy)/R))
            kap=1.0/R; res=[]
            for (p,nxl,nyl) in out: res.append((p,nxl,nyl,kap))
            out=res
        else:
            _,_,b,Y1,d1,kap=m
            nrm=math.sqrt(1+d1*d1); lin=(s.mode=='hflin')
            # 界面の線：y=Y1+d1 x（局所）、外向き法線（相 1 の外へ）：b=+1 なら上向き
            nx,ny=((-d1,1.0) if b==+1 else (d1,-1.0))
            if not lin: nx,ny=nx/nrm,ny/nrm
            res=[]
            if axis_l=='x':
                if abs(d1)>1e-12:
                    x=(const-Y1)/d1
                    if min(a,c)<=x<=max(a,c): res.append((x,nx,ny,kap))
            else:
                y=Y1+d1*const
                if min(a,c)<=y<=max(a,c): res.append((y,nx,ny,kap))
            out=res
        # 局所→全体の法線の成分・交点の座標
        fin=[]
        for (p,nxl,nyl,kap) in out:
            if orient=='row': fin.append((p,nyl,nxl,kap))       # 法線の x↔y
            else: fin.append((p,nxl,nyl,kap))
        return fin
    def inside_phase1(s,key):
        m=s.model.get(key)
        if m is None: return None
        if m[0]=='circle':
            cx,cy,R=m[3]; return cx*cx+cy*cy<R*R
        _,_,b,Y1,d1,_=m; return (0<Y1) if b==+1 else (0>Y1)
def stresses(G,sigma=1.0):
    n=G.n; Sxx=np.zeros((n,n)); Syy=np.zeros((n,n)); Sxy=np.zeros((n,n)); Syx=np.zeros((n,n)); h=1.0/n
    h_=1.0/n
    for (i,j),m in G.model.items():
        ins=G.inside_phase1((i,j)); sgn=-1.0 if ins else 1.0
        for k in (-1,1):
            # Sxx：縦の隣（y±）への線分の最初の半分。局所の「全体の」座標でセル中心が原点
            for (p,nxg,nyg,kap) in G.cross((i,j),'y',0.0,0.0,0.5*k):   # x=0 の縦線、y∈[0,k/2]
                t=abs(p)/1.0                                              # セル中心から隣の中心までの割合 ξ（単位 1）
                if 0.0<t<=0.5: Sxx[i,j]+=sigma*(abs(nyg)/h_-sgn*(kap/h_)*(0.5-t))
            for (p,nxg,nyg,kap) in G.cross((i,j),'x',0.0,0.0,0.5*k):
                t=abs(p)
                if 0.0<t<=0.5: Syy[i,j]+=sigma*(abs(nxg)/h_-sgn*(kap/h_)*(0.5-t))
    # 頂点 V=(i h, j h)（セル (i,j) の左下）：Sxy は V を通る横線の [−½,+½]、Syx は縦線。交点は、それを含むセルの模型から 1 つだけ取る
    cands=lambda i,j:[(((i-1)%n,j%n),(-0.5,0.5)),((i%n,j%n),(0.5,0.5)),(((i-1)%n,(j-1)%n),(-0.5,-0.5)),((i%n,(j-1)%n),(0.5,-0.5))]
    for i in range(n):
        for j in range(n):
            done_xy=done_yx=False
            for key,(cxo,cyo) in cands(i,j):
                if key not in G.model: continue
                # セル key の座標（中心が原点）で、V は (−cxo,−cyo)
                if not done_xy:
                    cr=[(p,nxg,nyg,kap) for (p,nxg,nyg,kap) in G.cross(key,'x',-cyo,-cxo-0.5,-cxo+0.5) if -0.5<=p<=0.5]
                    if cr:
                        for (p,nxg,nyg,kap) in cr: Sxy[i,j]+=-sigma*np.sign(nxg)*nyg/h_
                        done_xy=True
                if not done_yx:
                    cr=[(p,nxg,nyg,kap) for (p,nxg,nyg,kap) in G.cross(key,'y',-cxo,-cyo-0.5,-cyo+0.5) if -0.5<=p<=0.5]
                    if cr:
                        for (p,nxg,nyg,kap) in cr: Syx[i,j]+=-sigma*np.sign(nyg)*nxg/h_
                        done_yx=True
    return Sxx,Syy,Sxy,Syx
def forces(G,sigma=1.0):
    Sxx,Syy,Sxy,Syx=stresses(G,sigma); n=G.n; h=1.0/n
    sh=lambda a,i,j: np.roll(np.roll(a,-i,0),-j,1)
    return (Sxx-sh(Sxx,-1,0)+sh(Sxy,0,1)-Sxy)/h,(Syy-sh(Syy,0,-1)+sh(Syx,1,0)-Syx)/h
