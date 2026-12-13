# G4 その 124：いちばん小さい模型（B 7673283662）。厳密な 2 次元の円を、試作と同じ MAC の定義（Grid3：面の質量＝両隣のセルの平均・発散・質量の内積の射影）の上に置き、
# 積分型の力（速度の制御体積の中の界面の弧の両端の接線の差：γ(t_B−t_A)）を作る。a_⊥＝質量の内積の射影の後に残る加速度の最大（gravity.residual_acceleration と同じ定義）。
# 円の面積・接線・弧は厳密（再構築の誤差を入れない）。使う道具：試作の Grid3・gravity.residual_acceleration・surface.tension_force（CSF の相手）。
import numpy as np, math, sys
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr, surface as Sf
TWO_PI=2*math.pi
def arcs_in_box(cx,cy,R,x0,x1,y0,y1):
    """円（中心 c・半径 R）の、箱 [x0,x1]×[y0,y1] の内側の弧（ccw の角度の対）。"""
    th=[]
    for X in (x0,x1):
        c=(X-cx)/R
        if abs(c)<=1.0:
            a=math.acos(c)
            for t in (a,-a):
                y=cy+R*math.sin(t)
                if y0<=y<=y1: th.append(t%TWO_PI)
    for Y in (y0,y1):
        s=(Y-cy)/R
        if abs(s)<=1.0:
            a=math.asin(s)
            for t in (a,math.pi-a):
                x=cx+R*math.cos(t)
                if x0<=x<=x1: th.append(t%TWO_PI)
    th=sorted(set(th))
    inside=lambda t: x0<=cx+R*math.cos(t)<=x1 and y0<=cy+R*math.sin(t)<=y1
    if not th:
        return [(0.0,TWO_PI)] if inside(0.0) else []
    out=[]
    for k in range(len(th)):
        a=th[k]; b=th[(k+1)%len(th)]
        if b<=a: b+=TWO_PI
        if inside(0.5*(a+b)): out.append((a,b))
    return out
def seg_in_disk(P,Q,cx,cy,R):
    dx,dy=Q[0]-P[0],Q[1]-P[1]; fx,fy=P[0]-cx,P[1]-cy
    a=dx*dx+dy*dy; b=2*(fx*dx+fy*dy); c=fx*fx+fy*fy-R*R
    D=b*b-4*a*c
    if D<=0: return None
    s=math.sqrt(D); t1=(-b-s)/(2*a); t2=(-b+s)/(2*a)
    lo,hi=max(0.0,t1),min(1.0,t2)
    if hi<=lo: return None
    return (P[0]+lo*dx,P[1]+lo*dy),(P[0]+hi*dx,P[1]+hi*dy)
def disk_box_area(cx,cy,R,x0,x1,y0,y1):
    """円板∩箱の厳密な面積（境界を ccw にたどるグリーンの式）。"""
    A=0.0
    for a,b in arcs_in_box(cx,cy,R,x0,x1,y0,y1):
        A+=0.5*(cx*R*(math.sin(b)-math.sin(a))-cy*R*(math.cos(b)-math.cos(a))+R*R*(b-a))
    for P,Q in (((x0,y0),(x1,y0)),((x1,y0),(x1,y1)),((x1,y1),(x0,y1)),((x0,y1),(x0,y0))):
        s=seg_in_disk(P,Q,cx,cy,R)
        if s: A+=0.5*(s[0][0]*s[1][1]-s[0][1]*s[1][0])
    return A
def tangent(t): return (-math.sin(t),math.cos(t))
def arc_force(cx,cy,R,x0,x1,y0,y1,gamma=1.0):
    Fx=Fy=0.0
    for a,b in arcs_in_box(cx,cy,R,x0,x1,y0,y1):
        if b-a>=TWO_PI-1e-14: continue                      # 円全体：力は 0
        ta,tb=tangent(a),tangent(b); Fx+=gamma*(tb[0]-ta[0]); Fy+=gamma*(tb[1]-ta[1])
    return Fx,Fy
def fractions(n,cx,cy,R):
    h=1.0/n; f=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            x0,y0=i*h,j*h
            # 円の周期の像は 1 つだけ要る（R<0.5・中心が箱の内側）
            f[i,j]=disk_box_area(cx,cy,R,x0,x0+h,y0,y0+h)/(h*h)
    return f
def integral_force(n,cx,cy,R,gamma=1.0):
    h=1.0/n; V=h*h; Fu=np.zeros((n,n)); Fv=np.zeros((n,n))
    for i in range(n):
        for j in range(n):
            Fu[i,j]=arc_force(cx,cy,R,(i-0.5)*h,(i+0.5)*h,j*h,(j+1)*h,gamma)[0]/V      # u の制御体積：面 i（x=i h）を中心
            Fv[i,j]=arc_force(cx,cy,R,i*h,(i+1)*h,(j-0.5)*h,(j+0.5)*h,gamma)[1]/V      # v の制御体積：面 j（y=j h）を中心
    return Fu,Fv
