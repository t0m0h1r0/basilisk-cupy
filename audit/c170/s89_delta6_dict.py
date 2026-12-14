"""S-δ6 の辞書の自前の確かめ（#640、A 7716597413）：セルの平均・持ち上げた流束・節点の微分の関係を、局所のテイラー展開（sympy・有理数）で。f(x+y)=Σ a_k y^k/k!。
方式の名：方式でなく、1 次元の滑らかな関数の展開（CCD の持ち上げた変数 z=(hu′,h²u″) の定義の基）。"""
import sympy as sp
y,h=sp.symbols('y h'); a=sp.symbols('a0:10')
F=sum(a[k]*y**k/sp.factorial(k) for k in range(10))           # f(x+y)
avg=sp.integrate(F,(y,-h/2,h/2))/h
print("セルの平均 − f(x) ＝",sp.collect(sp.expand(avg-F.subs(y,0)),h))
g=lambda t: F.subs(y,t)-h**2/24*sp.diff(F,y,2).subs(y,t)
d=sp.expand(g(h/2)-g(-h/2)); print("持ち上げた流束 g=f−(h²/24)f″ の面の差 − h f′ ＝",sp.collect(sp.expand(d-h*a[1]),h))
d0=sp.expand(F.subs(y,h/2)-F.subs(y,-h/2)); print("真の面の値の差 − h f′ ＝",sp.collect(sp.expand(d0-h*a[1]),h))
print("セルの平均の f′：avg(f′) − f′ ＝",sp.collect(sp.expand(sp.integrate(sp.diff(F,y),(y,-h/2,h/2))/h-a[1]),h))
