# C-2：一般の基底（3 次エルミートの区分多項式・自由度は値と傾き・独立）で、(a)(b)(c) の恒等式と節点の通過の「名前の付け替え」を記号で確かめる（次数に依らない形の確かめ）
import sympy as sp
x,X,rA,rB,U=sp.symbols('x X rA rB U',real=True)
def herm(a,b,x):
    h=b-a;t=(x-a)/h
    return [2*t**3-3*t**2+1, h*(t**3-2*t**2+t), -2*t**3+3*t**2, h*(t**3-t**2)]   # u_a,d_a,u_b,d_b に対する基底
def build(pts,rhos):
    n=2*len(pts); phi=[[None]*0 for _ in range(n)]
    pieces=[]  # (a,b,rho,{dof index: expr})
    for i,(a,b) in enumerate(zip(pts[:-1],pts[1:])):
        h=herm(a,b,x); pieces.append((a,b,rhos[i],{2*i:h[0],2*i+1:h[1],2*i+2:h[2],2*i+3:h[3]}))
    return pieces,n
def mats(pieces,n,Xs):
    M=sp.zeros(n,n);C=sp.zeros(n,n);N=sp.zeros(n,n)
    for a,b,r,f in pieces:
        for k,fk in f.items():
            for j,fj in f.items():
                M[k,j]+=sp.integrate(r*fk*fj,(x,a,b))
                C[k,j]+=sp.integrate(r*fk*sp.diff(fj,x),(x,a,b))
                N[k,j]+=sp.integrate(r*fk*sp.diff(fj,X),(x,a,b))
    return M,C,N
# 位置 -1,0,X,1,2。X に依る区間の端も X の関数：N の積分は端点の動きの項を落とさない（基底は区間の端で連続・節点で値と傾きが一致する C¹：端の項は 0）
bp,n=build([-1,0,X,1,2],[rA,rA,rB,rB]); Mb,Cb,Nb=mats(bp,n,X)
ap,_=build([-1,X,0,1,2],[rA,rB,rB,rB]); Ma,Ca,Na=mats(ap,n,X)
# 注意：Hermite は区間ごとに基底が X に依る（区間の長さ）。端の項は基底が節点で値 0 or 1 なので 0。
# (a)(b)(c)  — 前の側で確かめる
ids=lambda M:sp.simplify(M)
Xv=sp.Rational(3,10)
sub={X:Xv}
# C+C^T = 端の項：ρφφ の差 
def phi_at(pieces,pt,side):
    v=sp.zeros(n,1)
    for a,b,r,f in pieces:
        if (side=='R' and sp.simplify(a-pt)==0) or (side=='L' and sp.simplify(b-pt)==0):
            for k,fk in f.items(): v[k]+=fk.subs(x,pt)
    return v
vL=phi_at(bp,-1,'R'); vR=phi_at(bp,2,'L'); vX=phi_at(bp,X,'R')
lhs=(Cb+Cb.T)
rhs=rB*vR*vR.T-rA*vL*vL.T+(rA-rB)*vX*vX.T
print("(a) C+Cᵀ−境界項 =",sp.simplify(lhs-rhs)==sp.zeros(n,n))
dM=sp.diff(Mb,X); rhs2=Nb+Nb.T+(rA-rB)*vX*vX.T
print("(b) dM/dX−(N+Nᵀ+(ρ_A−ρ_B)φφ(X)) =",sp.simplify(dM-rhs2)==sp.zeros(n,n))
# (c) エネルギー：Ė = −U uᵀCu − Ẋ uᵀNu ... を使う代わりに、率の式を直接：uᵀ M u̇ = −U uᵀ(C+N)u（Ẋ=U）・Ė=uᵀMu̇+½U uᵀ dM/dX u
us=sp.Matrix(sp.symbols('w0:%d'%n))
Edot=(-U*(us.T*(Cb+Nb)*us)+sp.Rational(1,2)*U*(us.T*dM*us))[0]
bnd=-sp.Rational(1,2)*U*((rB*(vR.T*us)[0]**2)-(rA*(vL.T*us)[0]**2))
print("(c) Ė＝境界項だけ =",sp.simplify(Edot-bnd)==0)
# 通過：前 X→0+・後 X→0−（位置 index の対応：前 (u1,d1,u2,d2,τ,dτ,u3,d3,u4,d4)・後 (u1,d1,τ,dτ,u2,d2,u3,d3,u4,d4)）
lim=lambda Mx,s:Mx.applyfunc(lambda e:sp.limit(sp.simplify(e),X,0,s))
Mb0=lim(Mb,'+');Ma0=lim(Ma,'-')
print("通過 M 前−後 =",sp.simplify(Mb0-Ma0)==sp.zeros(n,n))
Cb0=lim(Cb,'+');Ca0=lim(Ca,'-');Nb0=lim(Nb,'+');Na0=lim(Na,'-')
print("通過 C 前−後 ≠0 の要素数 =",sum(1 for e in (Cb0-Ca0) if sp.simplify(e)!=0),"／N 前−後 ≠0 の要素数 =",sum(1 for e in (Nb0-Na0) if sp.simplify(e)!=0))
print("通過 (C+N) の行・列の和の零空間：一定の場 (u=1,d=0) →",sp.simplify((Cb+Nb)*sp.Matrix([1,0]*5)).T.applyfunc(lambda e:sp.simplify(e)))
