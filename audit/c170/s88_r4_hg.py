"""R4 の一部（#640：相ごとの計量の端の 2×2 の塊 H_g(θ)）の自前の確かめ。D の閉じた式は、微分の式と整合の条件から自前で積分した後に突き合わせる。
入力（D の設計 ε.6 節の命題 ε-5 の「文」だけ）：∂H/∂θ = h(t tᵀ − d dᵀ/12)、t=(−θ,1+θ)、d=(−1,1)；節点が入る時の整合 H(1) = Eᵀ(h ⊕ H(0))E、e=(−1,2)（E の行：節点の値の外挿）；θ=0 の κ=1/8 で H(0)=h·diag(9/8,3/8)。h=1。
方式の名：CCD の端（相ごとの計量の端の塊：1 つの相・動く端・1 次元）。この台本は計量の 2×2 の塊だけ：γ・sym(C+½Ṁ)・W の残り（環 64 の基の行列＋補題 190-2 の構成）は、作っていない。"""
import sympy as sp
th,s,k=sp.symbols('theta s kappa')
t=sp.Matrix([-th,1+th]); d=sp.Matrix([-1,1])
dH=(t*t.T-d*d.T/12)
H0=sp.Matrix([[sp.Rational(9,8),0],[0,sp.Rational(3,8)]])
H=H0+dH.applyfunc(lambda e: sp.integrate(e.subs(th,s),(s,0,th)))
H=sp.simplify(H); print("自前で積分した H(θ)（H(0)=diag(9/8,3/8)）："); sp.pprint(H)
# 整合 H(1) = Eᵀ(h ⊕ H(0))E：塊の変数は (u_{N−1}, u_N)、トレース τ = −θu_{N−1} + (1+θ)u_N（t）。θ=1 で τ = 2u_N − u_{N−1} ＝ 新しい節点 u_{N+1}。
# 新しい塊は (u_N, u_{N+1}) の上の H(0)、手前の節点 u_{N−1} は内部の単位の計量 h。E：(u_{N−1},u_N) → (u_{N−1},u_N,u_{N+1}) ＝ 行 [1,0],[0,1],[−1,2]（D の e=(−1,2)）。
E=sp.Matrix([[1,0],[0,1],[-1,2]]); Hnew=sp.zeros(3,3); Hnew[0,0]=1; Hnew[1:,1:]=H0
HH=sp.simplify(E.T*Hnew*E); print("Eᵀ(h⊕H(0))E =",HH.tolist(),"｜H(1) =",H.subs(th,1).tolist(),"｜一致：",sp.simplify(HH-H.subs(th,1))==sp.zeros(2,2))
# 固有値の下限：θ ∈ [0,1] での最小の固有値（数値）
import numpy as np
f=sp.lambdify(th,H,'numpy'); ev=[np.linalg.eigvalsh(np.array(f(x),dtype=float)) for x in np.linspace(0,1,201)]
ev=np.array(ev); print("θ∈[0,1]：最小の固有値の最小 %.4f（θ=%.3f）・最大の固有値の最大 %.4f｜H(θ)-D の式との比較は台本の外"%(ev[:,0].min(),np.linspace(0,1,201)[ev[:,0].argmin()],ev[:,1].max()))
# D の閉じた式（κ=1/8）との差
kap=sp.Rational(1,8)
HD=sp.Matrix([[1+kap+th**3/3-th/12, sp.Rational(1,8)-kap-th**2/2-th**3/3+th/12],[0,sp.Rational(1,4)+kap+sp.Rational(11,12)*th+th**2+th**3/3]]); HD[1,0]=HD[0,1]
print("D の閉じた式（ε.6）との差（成分）：",sp.simplify(H-HD).tolist())
