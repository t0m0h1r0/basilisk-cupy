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

# R5 の候補（切られた部分の圧力の代表の点をずらす）：(A) の 1 次のモーメントが (T) と同じになる最小のずらし
d_A,d_B,r_A,r_B=sp.symbols('delta_A delta_B r_A r_B')
def deltaA_shift(Kn,dA,dB):
    S=0
    for j in range(Kn):
        sA=-th-j
        wA=rA*(-th/2+dA+th+sp.Rational(1,2)) if j==0 else rA          # 端の節点：セル n−1 の代表（−θ−½）から切られた部分の代表（−θ/2+δ_A）まで
        S+=sA*wA
        sB=(1-th)+j
        wB=rB*((1-th)/2+sp.Rational(1,2)-dB) if j==0 else rB   # B の端の節点：切られた部分の代表（(1−θ)/2+δ_B）から次のセルの代表（(1−θ)+½）まで
        S+=sB*wB
    return S
# 単純化：窓と 0 次は変えない（代表の点を動かしても 0 次の合計は同じ：下で確かめる）
lo=lambda Kn:-th-(Kn-1)-sp.Rational(1,2); hi=lambda Kn:(1-th)+(Kn-1)+sp.Rational(1,2)
Kn=4
S0=deltaA_shift(Kn,0,0)
I1=rA*(0-lo(Kn)**2)/2+rB*(hi(Kn)**2-0)/2
base=sp.simplify(S0-I1); print("代表をずらさない時：1 次の差 =",sp.factor(base)," ← 先の (A) の差 (ρ_A−ρ_B)/8 に一致するはず")
dd=sp.symbols('delta')
sh=sp.simplify(deltaA_shift(Kn,dd,dd)-I1); print("両側の代表を同じ量 δ だけ右へずらした時の 1 次の差 =",sp.factor(sh))
sol=sp.solve(sp.Eq(sh,(rA-rB)/24),dd); print("(T) の (ρ_A−ρ_B)/24 に合わせる δ =",[sp.simplify(s) for s in sol])

# V2：行ごとに (T) の相ごとの行の和に合わせる代表のずれ（D-1 の読み）：δ_A=1/(12θ)、δ_B=−1/(12θ')（θ'=1−θ）
thp=1-th
mA_T=rA*(sp.Rational(1,2)+th/2+1/(12*th)); mB_T=rB*(sp.Rational(1,2)+thp/2+1/(12*thp)); mtau_T=rA*(th/2-1/(12*th))+rB*(thp/2-1/(12*thp))
dA=1/(12*th); dB=-1/(12*thp)
wA=rA*(th/2+sp.Rational(1,2)+dA); wB=rB*((1-th)/2+sp.Rational(1,2)-dB); wtau=rA*(0-(-th/2+dA))+rB*(((1-th)/2+dB)-0)
print("V2：行ごとの一致（代表を δ_A=1/(12θ)・δ_B=−1/(12(1−θ)) ずらすと (A) の重みが (T) の行の和に）：端の節点 A",sp.simplify(wA-mA_T),"・端の節点 B",sp.simplify(wB-mB_T),"・界面の値",sp.simplify(wtau-mtau_T))
print("  この時の 1 次のモーメントのずれ（−θρ_Aδ_A −(1−θ)ρ_Bδ_B）=",sp.simplify(-th*rA*dA-(1-th)*rB*dB)," ← −(ρ_A−ρ_B)/12 が要る量")
