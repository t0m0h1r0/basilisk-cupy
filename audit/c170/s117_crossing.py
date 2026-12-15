"""段階 1（#640 B 7733549021）：界面の節点の通過（自前の H-15 の定式化のまま：区分線形・共有の界面の値 τ・M=∫ρφφ・ガレルキン・Ẋ=U）。**方式の名：2 次の比較の模型：CCD ではない**。
通過の前（X → 0⁺：界面が節点 x=0 の右）と後（X → 0⁻：左）で、自由度の並び・M・C・N・輸送の作用素 M⁻¹(C+N) を記号で比べる。前の並び (u1,u2,τ,u3,u4)・後の並び (u1,τ,u2,u3,u4)（空間の順）。"""
import sympy as sp
X,rA,rB=sp.symbols('X rho_A rho_B',real=True); x=sp.symbols('x',real=True)
def build(pts,dens):
    n=len(pts); M=sp.zeros(n,n); C=sp.zeros(n,n); N=sp.zeros(n,n)
    for k in range(n-1):
        a,b=pts[k],pts[k+1]; r=dens[k]
        for j in (k,k+1):
            for i in (k,k+1):
                fj=(b-x)/(b-a) if j==k else (x-a)/(b-a); fi=(b-x)/(b-a) if i==k else (x-a)/(b-a)
                M[j,i]+=sp.integrate(r*fj*fi,(x,a,b)); C[j,i]+=sp.integrate(r*fj*sp.diff(fi,x),(x,a,b)); N[j,i]+=sp.integrate(r*fj*sp.diff(fi,X),(x,a,b))
    return sp.simplify(M),sp.simplify(C),sp.simplify(N)
before=build([sp.Integer(-1),sp.Integer(0),X,sp.Integer(1),sp.Integer(2)],[rA,rA,rB,rB])      # X ∈ (0,1)：区間 [−1,0] A・[0,X] A・[X,1] B・[1,2] B
after =build([sp.Integer(-1),X,sp.Integer(0),sp.Integer(1),sp.Integer(2)],[rA,rB,rB,rB])      # X ∈ (−1,0)：[−1,X] A・[X,0] B・[0,1] B・[1,2] B
lim=lambda Mx,s: Mx.applyfunc(lambda e: sp.limit(e,X,0,s))
for name,i in (('M',0),('C',1),('N',2)):
    b0=lim(before[i],'+'); a0=lim(after[i],'-'); print("%s：通過の前の極限 − 後の極限（同じ並びの添字）="%name, sp.simplify(b0-a0).tolist())
Mb=lim(before[0],'+'); Cb=lim(before[1],'+'); Nb=lim(before[2],'+'); Ma=lim(after[0],'-'); Ca=lim(after[1],'-'); Na=lim(after[2],'-')
print("N の極限（前）=",Nb.tolist()); print("N の極限（後）=",Na.tolist())
Ab=sp.simplify(Mb.inv()*(Cb+Nb)); Aa=sp.simplify(Ma.inv()*(Ca+Na))
print("輸送の作用素 M⁻¹(C+N) の前後の差 =",sp.simplify(Ab-Aa).tolist())
print("一定の場 (C+N)·1 前・後 =",sp.simplify((Cb+Nb)*sp.ones(5,1)).T.tolist(),sp.simplify((Ca+Na)*sp.ones(5,1)).T.tolist())

# 滑らかな場の精度：通過の前（X=+ε）・後（X=−ε）の輸送の作用素に、厳密な場の自由度の値を入れ、厳密な自由度の変化率（節点：−U u′・界面の値：0〔界面と共に動く〕）との差（打ち切り）
import numpy as np
def trunc(Xv,ra,rb,f,df,side):
    pts=[-1.0,0.0,Xv,1.0,2.0] if side=='前' else [-1.0,Xv,0.0,1.0,2.0]
    sub={X:Xv,rA:ra,rB:rb}
    Mx,Cx,Nx=(before if side=='前' else after)
    A=np.array((Mx.inv()*(Cx+Nx)).subs(sub).tolist(),dtype=float)
    u=np.array([f(p) for p in pts]); exact=np.array([-df(p) for p in pts])
    # 界面の値の自由度：前＝index2・後＝index1：厳密な変化率 0
    exact[2 if side=='前' else 1]=0.0
    pred=-np.dot(A,u)    # M u̇ = −U(C+N)u
    return pred-exact
for (ra,rb) in ((1.0,10.0),(10.0,1.0),(1.0,1.0)):
    for name,f,df in (('2 次 x²/2',lambda t:t*t/2,lambda t:t),('3 次 x³/6',lambda t:t**3/6,lambda t:t*t/2)):
        for eps in (1e-3,):
            e1=trunc(eps,ra,rb,f,df,'前'); e2=trunc(-eps,ra,rb,f,df,'後')
            print("ρ=(%g,%g) %s：打ち切り（前 X=+ε）= %s／（後 X=−ε）= %s"%(ra,rb,name,np.round(e1,4).tolist(),np.round(e2,4).tolist()))
