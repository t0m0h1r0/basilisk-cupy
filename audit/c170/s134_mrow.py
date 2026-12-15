import sympy as sp
xi=sp.symbols('xi'); U,rho,L=sp.symbols('U rho L',positive=True)
phi=[(1-xi)*(1-2*xi),4*xi*(1-xi),xi*(2*xi-1)]
for name,cc in (("先の要素（界面が左・節点が右：c=Uξ）",U*xi),("後ろの要素（節点が左・界面が右：c=U(1−ξ)）",U*(1-xi))):
    row=[sp.simplify(-rho*sp.integrate(phi[1]*cc*sp.diff(phi[j],xi),(xi,0,1))/(rho*U)) for j in range(3)]
    Kmm=sp.Rational(8,15)*rho*L
    print(name,"中点の行 R_m·/(ρU) =",row,"  δṁ = (R_mm/K_mm) δm =",sp.simplify(row[1]*rho*U/Kmm),"δm")
