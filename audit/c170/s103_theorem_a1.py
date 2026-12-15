"""D の定理 あ-1（ccd-two-phase#640 7723805092）の自前の確かめ：(2) (A) が要る 1 次のモーメント ∫ρs+(ρ_A−ρ_B)/8。(1)(4) は (T) の内部の流束の定数 c から。方式の名：式の恒等式（sympy）：積分の形の発散の随伴の重み（密度つき）。CCD の連立は通さない。"""
import sympy as sp
th,rA,rB,K=sp.symbols('theta rho_A rho_B K',positive=True)
def delta(Kn):
    # 重み：A の端の節点 ρ_A(1+θ)/2・内部 ρ_A・界面の値 [ρ_Aθ+ρ_B(1−θ)]/2・B の端の節点 ρ_B(2−θ)/2・内部 ρ_B（位置 s は界面から）
    S=0; M0=0
    for j in range(Kn):
        sA=-th-j; wA=rA*(1+th)/2 if j==0 else rA; S+=sA*wA; M0+=wA
        sB=(1-th)+j; wB=rB*(2-th)/2 if j==0 else rB; S+=sB*wB; M0+=wB
    wt=(rA*th+rB*(1-th))/2; M0+=wt          # 界面の値は s=0：1 次のモーメントに効かない
    # 窓：[−θ−(Kn−1)−½, (1−θ)+(Kn−1)+½]：界面（s=0）で ρ が替わる
    lo=-th-(Kn-1)-sp.Rational(1,2); hi=(1-th)+(Kn-1)+sp.Rational(1,2)
    I1=rA*(0-lo**2)/2+rB*(hi**2-0)/2; I0=rA*(0-lo)+rB*(hi-0)
    return sp.simplify(S-I1),sp.simplify(M0-I0)
for Kn in (3,6):
    d1,d0=delta(Kn); print("K=%d：0 次のモーメントの差 = %s｜1 次のモーメントの差（Σ s_i w_i − ∫ρ s）= %s"%(Kn,sp.factor(d0),sp.factor(d1)))
print("D の (A) の値：(ρ_A−ρ_B)/8 =",sp.simplify((rA-rB)/8))

# (1) (T) の相ごとの等式（各相の H は、自分の相の輸送の等式を満たす：行の和 ρ_α(½+θ_α/2+1/(12θ_α), θ_α/2−1/(12θ_α))〔S-α3c：D 7717010538 の θ=½ 5 点の行の和で確認〕）を、界面で繋いだ時の行の和の 1 次のモーメント
def delta_T(Kn):
    th2=1-th     # B の側の端の節点から界面の値までの距離は θ'=1−θ（鏡）
    S=0; M0=0
    for j in range(Kn):
        sA=-th-j; wA=rA*(sp.Rational(1,2)+th/2+1/(12*th)) if j==0 else rA; S+=sA*wA; M0+=wA
        sB=(1-th)+j; wB=rB*(sp.Rational(1,2)+th2/2+1/(12*th2)) if j==0 else rB; S+=sB*wB; M0+=wB
    wt=rA*(th/2-1/(12*th))+rB*(th2/2-1/(12*th2)); M0+=wt
    lo=-th-(Kn-1)-sp.Rational(1,2); hi=(1-th)+(Kn-1)+sp.Rational(1,2)
    I1=rA*(0-lo**2)/2+rB*(hi**2-0)/2; I0=rA*(0-lo)+rB*(hi-0)
    return sp.simplify(S-I1),sp.simplify(M0-I0)
for Kn in (3,6):
    d1,d0=delta_T(Kn); print("(T) の行の和：K=%d：0 次の差 = %s｜1 次の差 = %s"%(Kn,sp.factor(d0),sp.factor(d1)))
# (4) 2 次の比較の模型：相ごとの行の和は ((1+θ)/2, θ/2)（(A) と同じ）→ 差 0
print("(4) 2 次の比較の模型の行の和 = (A) の重み：(A) の差 (ρ_A−ρ_B)/8 は、同じ式の重みなので、(T) と (A) が同じ → 差 0（(T) の側も同じ重みなので、(T)−(A) = 0）")
