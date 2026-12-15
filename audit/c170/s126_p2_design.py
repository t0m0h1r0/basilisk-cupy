# 2b-1：次数 2 の比較の模型（C0 区分 2 次ラグランジュ・点の値＋要素の中点の値・要素ごとにアフィンな動く写像・ガレルキン）の数学的な設計の確かめ。構成は比較の模型：CCD ではない。
import sympy as sp, numpy as np, itertools
xi=sp.symbols('xi'); L,rho,U,va,vb=sp.symbols('L rho U v_a v_b',positive=True)
phi=[(1-xi)*(1-2*xi), 4*xi*(1-xi), xi*(2*xi-1)]     # 点 a・中点・点 b
v_of=lambda x: va*(1-x)+vb*x                         # アフィン写像の網目の速さ
c=U-v_of(xi)
Ke=sp.Matrix(3,3,lambda i,j: rho*L*sp.integrate(phi[i]*phi[j],(xi,0,1)))
Re=sp.Matrix(3,3,lambda i,j:-rho*sp.integrate(phi[i]*c*sp.diff(phi[j],xi),(xi,0,1)))   # ∫ρφ_k(−(U−v)u′)dx：dx=L dξ・u′=(1/L)d/dξ で L が消える
Kd=sp.Matrix(3,3,lambda i,j: rho*(vb-va)*sp.integrate(phi[i]*phi[j],(xi,0,1)))
print("K_e =",sp.simplify(Ke/(rho*L)).tolist(),"（×ρL）")
print("固有値（×ρL）:",[sp.nsimplify(e,rational=False) for e in (Ke/(rho*L)).eigenvals()])
print("要素ごとの R+Rᵀ+K̇ − (端の項) =",sp.simplify(Re+Re.T+Kd))   # 端の項だけ残る：ρ[(U−v)φφᵀ]_0^1 の符号つき
bd=sp.Matrix(3,3,lambda i,j: -rho*(c.subs(xi,1)*phi[i].subs(xi,1)*phi[j].subs(xi,1)-c.subs(xi,0)*phi[i].subs(xi,0)*phi[j].subs(xi,0)))
print("  端の項との差：",sp.simplify(Re+Re.T+Kd-bd))
# 点 a・b のどちらかが界面（v=U：c=0）・どちらかが節点（v=0：c=U）の要素での、中点の自由度の式：L→0 の先頭 ∫φ_m c u′ dξ = 0
w=sp.symbols('w_a m w_b')
for name,(vA,vB) in {"節点が左・界面が右(c=U(1−ξ)→c_a=U,c_b=0)":(0,U),"界面が左・節点が右(c_a=0,c_b=U)":(U,0)}.items():
    cc=sp.simplify(U-(vA*(1-xi)+vB*xi)); u=w[0]*phi[0]+w[1]*phi[1]+w[2]*phi[2]
    eq=sp.integrate(phi[1]*cc*sp.diff(u,xi),(xi,0,1))
    sol=sp.solve(eq,w[1])[0]
    print(name,"  m* =",sp.simplify(sol))
    # 凝縮した端の自由度への寄与（m=m* を R_e に入れる）：端の 2 行 2 列（ρ(w_b−w_a) の形か）
    Rc=sp.Matrix(3,3,lambda i,j:-rho*sp.integrate(phi[i]*cc*sp.diff(phi[j],xi),(xi,0,1)))
    # 中点を m* に置いた時の端の行：R_e[端,:]·(w_a,m*,w_b)
    for k,nm in ((0,'a'),(2,'b')):
        row=sum(Rc[k,j]*[w[0],sol,w[2]][j] for j in range(3))
        print("   端",nm,"の行（中点を m* に）：",sp.simplify(row))
