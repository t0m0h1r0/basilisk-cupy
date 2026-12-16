# R2 (a)(b)：ライブラリの CCD の内部の連立（r¹・r²）の Bloch：z=Z(κ)u・修正波数・det A(ζ) の根（減衰）・唯一の枝
import sympy as sp
kap=sp.symbols('kappa',real=True); z1,z2,u=sp.symbols('z1 z2 u')
E=sp.exp(sp.I*kap)
# r¹: z¹_i + 7/16(z¹_{i+1}+z¹_{i−1}) + 1/16(z²_{i−1}−z²_{i+1}) − 15/16(u_{i+1}−u_{i−1}) = 0
r1=z1*(1+sp.Rational(7,16)*(E+1/E)) + z2*sp.Rational(1,16)*(1/E-E) - sp.Rational(15,16)*u*(E-1/E)
# r²: z²_i − 1/8(z²_{i+1}+z²_{i−1}) + 9/8(z¹_{i+1}−z¹_{i−1}) − 3(u_{i+1}−2u_i+u_{i−1}) = 0
r2=z2*(1-sp.Rational(1,8)*(E+1/E)) + z1*sp.Rational(9,8)*(E-1/E) - 3*u*(E-2+1/E)
sol=sp.solve([r1,r2],[z1,z2],dict=True)[0]
Z1=sp.simplify(sol[z1].subs(u,1)); Z2=sp.simplify(sol[z2].subs(u,1))
kmod=sp.simplify(sp.re(sp.expand_complex(Z1/sp.I)))
print("z¹/u = i·κ_mod(κ)：κ_mod の級数：",sp.series(sp.simplify(Z1/sp.I),kap,0,9))
print("z²/u = −κ₂(κ)：κ₂ の級数：",sp.series(sp.simplify(-Z2),kap,0,9))
# 連立の行列 A(κ)（z¹,z² の係数）と det
A=sp.Matrix([[sp.diff(r1,z1),sp.diff(r1,z2)],[sp.diff(r2,z1),sp.diff(r2,z2)]])
detA=sp.simplify(A.det())
print("det A(κ)=",sp.simplify(sp.expand_complex(detA)))
zeta=sp.symbols('zeta')
Az=A.subs(sp.exp(sp.I*kap),zeta).subs(sp.exp(-sp.I*kap),1/zeta)
Az=sp.Matrix(2,2,lambda i,j:sp.simplify(A[i,j].rewrite(sp.exp).subs(sp.exp(sp.I*kap),zeta)))
dz=sp.simplify(sp.together(Az.det()))
num=sp.numer(sp.together(dz))
print("det A(ζ) の分子：",sp.factor(num))
rts=sp.Poly(num,zeta).nroots()
print("根 ζ（|ζ| の昇順）：",sorted([(abs(complex(r)),complex(r)) for r in rts]))
# 実軸上の κ∈[−π,π] での det A の最小値（正則性）
import numpy as np
f=sp.lambdify(kap,sp.expand_complex(detA),'numpy'); ks=np.linspace(-np.pi,np.pi,2001); d=np.array([abs(f(k)) for k in ks])
print("κ∈[−π,π] で |det A| の最小 =%.4f・最大 %.4f"%(d.min(),d.max()))
