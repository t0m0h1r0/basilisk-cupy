"""S-γ3 の自前の 1 点（#640、D 7717619642）：切られていないセルの行の和 ＝ 端の持ち上げた流束の差、と、点の値の流束との食い違いの大きさ。
方式の名：CCD の内部の 1 行目（ライブラリの r¹_i）。1 次元・周期・一様。D の T₆ の定義は開いていない：1 行目 r¹ を自前で「面の流束の差」に書く（δ5-1 と同じ係数合わせ）。
1 行目 r¹_i = z¹_i + 7/16(z¹_{i−1}+z¹_{i+1}) + 1/16(z²_{i−1}−z²_{i+1}) − 15/16(u_{i+1}−u_{i−1})。
面の流束 Û_{i+½} = a(u_i+u_{i+1}) + b(z¹_i − z¹_{i+1}) + c(z²_i + z²_{i+1}) として、z¹_i·κ' − (Û_{i+½} − Û_{i−½}) ∝ r¹_i を係数合わせ。"""
import sympy as sp
a,b,c,k=sp.symbols('a b c k')
u=sp.symbols('um up u0'); z1=sp.symbols('z1m z1p z10'); z2=sp.symbols('z2m z2p z20')
um,up,u0=u; z1m,z1p,z10=z1; z2m,z2p,z20=z2
r1=z10+sp.Rational(7,16)*(z1m+z1p)+sp.Rational(1,16)*(z2m-z2p)-sp.Rational(15,16)*(up-um)
Uh=lambda ua,ub,za,zb,wa,wb: a*(ua+ub)+b*(za-zb)+c*(wa+wb)
diff=Uh(u0,up,z10,z1p,z20,z2p)-Uh(um,u0,z1m,z10,z2m,z20)
# 求める：k*r1 = z10(…) − diff の形（行の和＝流束の差）。v 変数は z¹ の項を h·u′ に当てる：行 = z¹_i − (流束の差)/…。試す：κ·r1 − (z10 − diff)·κ2 ?
expr=sp.expand(k*r1-(z10-diff)); sol=sp.solve(sp.Poly(expr,um,up,u0,z1m,z1p,z10,z2m,z2p,z20).coeffs(),[a,b,c,k],dict=True); print("係数合わせ：",sol)
# Taylor：Û_{i+½} を x_{i+½}(=0) まわりで展開（節点 x_i=−h/2, x_{i+1}=+h/2）。u(y)=Σ a_k y^k/k!、z¹=h u′、z²=h²u″。
h=sp.symbols('h'); y=sp.symbols('y'); A=sp.symbols('A0:10')
U=lambda t: sum(A[j]*t**j/sp.factorial(j) for j in range(10))
d1=lambda t: h*sp.diff(U(y),y).subs(y,t); d2=lambda t: h**2*sp.diff(U(y),y,2).subs(y,t)
s=sol[0]; Uface=s[a]*(U(-h/2)+U(h/2))+s[b]*(d1(-h/2)-d1(h/2))+s[c]*(d2(-h/2)+d2(h/2))
print("Û_{i+½} − u(面の中点) ＝",sp.collect(sp.expand(Uface-U(0)),h))
mid=(U(-h/2)+U(h/2))/2
print("Û_{i+½} − (u_i+u_{i+1})/2 ＝",sp.collect(sp.expand(Uface-mid),h))
print("u(中点) − (u_i+u_{i+1})/2 ＝",sp.collect(sp.expand(U(0)-mid),h))
