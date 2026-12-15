"""CCD の読みでの Q3′（#640：D 7722035132）の自前の確かめの一部：内部の随伴の多項式の解。方式の名：CCD（ライブラリの内部の 2 行 r¹・r²、1 次元・無限の格子）。
読み：平均 avg_i = u_i + z²_i/24（z²=h²u″）。拘束 r¹_i=0・r²_i=0。ラグランジュ乗数 μ¹・μ²：Σ_i p_i avg_i + Σ_i(μ¹_i r¹_i + μ²_i r²_i) の z¹・z² についての停留条件を、p が 1 次（p_i=a+b x_i）の時に、μ も 1 次の多項式として解く。h=1。D の主張：μ=(−p′/15, −p/18)（符号・規格は D のもの）。"""
import sympy as sp
a,b,x=sp.symbols('a b x'); al1,be1,al2,be2=sp.symbols('al1 be1 al2 be2')
mu1=lambda t: al1+be1*t; mu2=lambda t: al2+be2*t; p=lambda t: a+b*t
# r¹_i = z¹_i + 7/16(z¹_{i−1}+z¹_{i+1}) + 1/16(z²_{i−1}−z²_{i+1}) − 15/16(u_{i+1}−u_{i−1})
# r²_i = z²_i − 1/8(z²_{i−1}+z²_{i+1}) + 9/8(z¹_{i+1}−z¹_{i−1}) − 3(u_{i+1}−2u_i+u_{i−1})
# 変数 k（節点）についての係数：z¹_k は r¹_k(1)・r¹_{k±1}(7/16)・r²_{k−1}(−9/8:i=k−1 で z¹_{i+1}=+9/8 → 係数 +9/8)・r²_{k+1}(−9/8)
k=x
Ez1=mu1(k)+sp.Rational(7,16)*(mu1(k-1)+mu1(k+1))+sp.Rational(9,8)*(mu2(k-1)-mu2(k+1))
# z²_k：r²_k(1)・r²_{k±1}(−1/8)・r¹_{k+1}(+1/16：i=k+1 で z²_{i−1})・r¹_{k−1}(−1/16：i=k−1 で −z²_{i+1}) ＋ 読みの p_k/24
Ez2=sp.Rational(1,24)*p(k)+mu2(k)-sp.Rational(1,8)*(mu2(k-1)+mu2(k+1))+sp.Rational(1,16)*(mu1(k+1)-mu1(k-1))
eqs=sp.Poly(sp.expand(Ez1),x).all_coeffs()+sp.Poly(sp.expand(Ez2),x).all_coeffs()
sol=sp.solve(eqs,[al1,be1,al2,be2],dict=True); print("μ の多項式の解：",sol)
s=sol[0]; print("  μ¹ = %s,  μ² = %s"%(sp.simplify(mu1(x).subs(s)),sp.simplify(mu2(x).subs(s))))
print("  p=a+bx：μ¹ ∝ −p′/15 ＝ %s、μ² ∝ −p/18 ＝ %s（D の形と、比を比べる：μ¹/(−b/15)・μ²/(−p/18)）"%(sp.simplify(-b/15),sp.simplify(-p(x)/18)))
print("  比：μ¹ ÷(−b/15) =",sp.simplify(mu1(x).subs(s)/(-b/15)),"｜μ² ÷(−p/18) =",sp.simplify(mu2(x).subs(s)/(-p(x)/18)))
# u の係数（W̃ᵀp の値）：u_k は p_k(avg) ・r¹_{k+1}(−15/16)・r¹_{k−1}(+15/16)・r²_{k±1}(−3)・r²_k(+6)
Wp=p(k)+sp.Rational(15,16)*(mu1(k-1)-mu1(k+1))-3*(mu2(k+1)+mu2(k-1))+6*mu2(k)
print("  W̃ᵀp（内部）＝",sp.simplify(Wp.subs(s)),"（1 次の p で、p そのものに一致するか：W̃ᵀp−p ＝",sp.simplify(Wp.subs(s)-p(k)),"）")
