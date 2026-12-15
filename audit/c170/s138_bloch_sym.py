import sympy as sp
xi,kap,lam,U=sp.symbols('xi kappa lambda U')
phi=[(1-xi)*(1-2*xi),4*xi*(1-xi),xi*(2*xi-1)]
Ke=sp.Matrix(3,3,lambda i,j: sp.integrate(phi[i]*phi[j],(xi,0,1)))       # ×h
Re=sp.Matrix(3,3,lambda i,j:-sp.integrate(phi[i]*sp.diff(phi[j],xi),(xi,0,1)))  # ×U
z=sp.exp(sp.I*kap)
# Bloch の 2×2：自由度 (w_j, m_j)。要素 j：(w_j, m_j, w_{j+1}=z w_j)・要素 j−1：(w_{j−1}=w_j/z, m_{j−1}=m_j/z, w_j)
def bloch(E):
    B=sp.zeros(2,2)
    # 行 w_j：要素 j の行 0 と、要素 j−1 の行 2
    B[0,0]=E[0,0]+E[0,2]*z+E[2,2]+E[2,0]/z
    B[0,1]=E[0,1]+E[2,1]/z
    # 行 m_j：要素 j の行 1
    B[1,0]=E[1,0]+E[1,2]*z
    B[1,1]=E[1,1]
    return B
KB=bloch(Ke); RB=bloch(Re)
# K ẇ = R w（h と U の因子：λ を 1/h 単位に。λ_h=λ h/U）
det=sp.simplify((RB-lam*KB).det())
sol=sp.solve(det,lam)
print("固有値（λh/U）：")
for s in sol:
    ser=sp.series(sp.simplify(s),kap,0,6)
    print("  ",sp.simplify(ser))

# 初期値（補間：点 e^{iκj}・中点 e^{iκ(j+1/2)}）の、2 つの枝への分解：偽の枝の振幅 a_s と点の成分 v_s[0]
sol_s=[s for s in sol if sp.simplify(sp.series(s,kap,0,2).removeO().subs(kap,1))!=-sp.I][0]
sol_p=[s for s in sol if s is not sol_s][0]
def evec(l):
    M=(RB-l*KB); v=sp.Matrix([-M[0,1],M[0,0]])    # M v = 0 の 1 つの解（行 0 から）
    return v
vp,vs=evec(sol_p),evec(sol_s)
s0=sp.Matrix([1,sp.exp(sp.I*kap/2)])
a=sp.symbols('a_p a_s')
sl=sp.solve(list(a[0]*vp+a[1]*vs-s0),a,dict=True)[0]
w_s=sp.simplify(sl[a[1]]*vs[0])
print("偽の枝の点の成分の振幅 a_s v_s[0] の展開：",sp.series(w_s,kap,0,4))
w_p=sp.simplify(sl[a[0]]*vp[0])
print("物理の枝の点の成分 a_p v_p[0] の展開：",sp.series(w_p,kap,0,4))

# B 7745871818：初期値の中点を m = u(中点)·(1+ε κ²) に替えた時の、偽の枝の振幅（κ² の係数が 0 になる ε と、残り）
eps=sp.symbols('epsilon')
s1=sp.Matrix([1,sp.exp(sp.I*kap/2)*(1+eps*kap**2)])
sl1=sp.solve(list(a[0]*vp+a[1]*vs-s1),a,dict=True)[0]
ws1=sp.simplify(sl1[a[1]]*vs[0])
ser=sp.series(ws1,kap,0,6).removeO()
print("偽の枝の点の成分（ε つき）の展開：",sp.expand(ser))
c2=sp.expand(ser).coeff(kap,2); e_sol=sp.solve(c2,eps)
print("κ² の係数を 0 にする ε =",e_sol)
ser2=sp.series(ws1.subs(eps,e_sol[0]),kap,0,6)
print("そのときの偽の枝の振幅の展開：",ser2)
wp1=sp.simplify(sl1[a[0]]*vp[0]); print("物理の枝の点の成分（その ε）：",sp.series(wp1.subs(eps,e_sol[0]),kap,0,6))
