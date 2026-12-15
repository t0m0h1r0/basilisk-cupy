"""段階 1（D 7721642457）の式の自前の確かめ（#640：B 7721664694 の 5 節）。方式の名：式の恒等式（sympy・記号）：(1) 端の形の和、(3) 3×3 の塊の逆行列。CCD の連立は通さない。"""
import sympy as sp
# (1) 左の相 ℓ（界面が右端）と右の相 r（界面が左端）：端の形 (h²/24)(p∂v − v∂p)：ℓ は +、r は −（グリーンの端の項の符号）
rl,rr,p,G,vl,vr,dvl,dvr,h=sp.symbols('rho_l rho_r p G v_l v_r dv_l dv_r h')
# 界面の条件：p 連続、(∂p)_α/ρ_α = G（共通）
S=(p*dvl - vl*(rl*G)) - (p*dvr - vr*(rr*G))            # ℓ の右端 − r の左端（端の形の和 / (h²/24)）
gl,gr=p/rl,p/rr; dgl=G; dgr=G                          # g=p/ρ：値と傾き（∂g = ∂p/ρ = G）
Y=lambda ra,a,da,rb,b,db: ra*a*db-rb*b*da              # 𝔜(a_ℓ;b_r)=ρ_ℓ a_ℓ ∂b_r − ρ_r b_r ∂a_ℓ
Ysum=Y(rl,gl,dgl,rr,vr,dvr)+Y(rl,vl,dvl,rr,gr,dgr)
print("(1) S + 𝔜(g_ℓ;v_r) + 𝔜(v_ℓ;g_r) =",sp.simplify(S+Ysum),"（0 なら S = −(𝔜+𝔜)：D の式は、[[·]] を r−ℓ と読めば成り立つ）")
# (2) 一次のモーメント：X(a_ℓ,b_r) = −(h²/24)𝔜(a_ℓ;b_r)：a=s_ℓ（値 0・傾き 1）、b=1_r（値 1・傾き 0）、a=1_ℓ、b=s_r
x_l=-sp.Rational(1,24)*Y(rl,0,1,rr,1,0); x_r=-sp.Rational(1,24)*Y(rl,1,0,rr,0,1)
print("(2) x_ℓ=",sp.simplify(x_l)," x_r=",sp.simplify(x_r)," x_ℓ/ρ_r − x_r/ρ_ℓ =",sp.simplify(x_l/rr-x_r/rl))
# 相ごとの塊の 1 次のモーメント（端ごとに ±1/24）：m1_ℓ=1/24−x_ℓ/ρ_r、m1_r=−1/24−x_r/ρ_ℓ
print("    m1_ℓ=",sp.simplify(sp.Rational(1,24)-x_l/rr),"  m1_r=",sp.simplify(-sp.Rational(1,24)-x_r/rl),"（D：0）")
# (3) 3×3 の塊：(u_A, λ, u_B)
rA,rB,aA,aB,bA,bB,gA,gB=sp.symbols('rho_A rho_B alpha_A alpha_B beta_A beta_B gamma_A gamma_B')
K=sp.Matrix([[rA*aA,rA*bA,0],[rA*bA,rA*gA+rB*gB,rB*bB],[0,rB*bB,rB*aB]])
DA=aA*gA-bA**2; DB=aB*gB-bB**2
inv13=sp.simplify(K.inv()[0,2]); claim=bA*bB/(rA*aB*DA+rB*aA*DB)
print("(3) (K⁻¹)_13 − β_Aβ_B/(ρ_Aα_BΔ_A+ρ_Bα_AΔ_B) =",sp.simplify(inv13-claim))
# 密度比の極限：ρ_A→0
print("    ρ_A→0：",sp.simplify(sp.limit(inv13,rA,0)),"（D：β_Aβ_B/(ρ_Bα_AΔ_B)）")
# 対照：節点どうしを直に結ぶ成分 ε√(ρ_Aρ_B) を足す
e=sp.symbols('epsilon'); K2=K.copy(); K2[0,2]=K2[2,0]=e*sp.sqrt(rA*rB)
i2=sp.simplify(K2.inv()[0,2]); print("    対照：(K2⁻¹)_13（ρ_A→0 の主要項）=",sp.simplify(sp.limit(i2*sp.sqrt(rA),rA,0)),"/√ρ_A …（1/√(ρ_Aρ_B) の型）")
